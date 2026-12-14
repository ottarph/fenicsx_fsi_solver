# Copyright (C) 2026 Ottar Hellan
#
# SPDX-License-Identifier: MIT

"""The full Jacobian of the velocity-pressure Newton system with the mesh motion as unknowns, assembled, for
research on block-filtered and partitioned solves of the Newton system.

The Newton system of the solvers is in (v, p): u_s and the interface values of u_f follow from v node by node,
and u_f inside the fluid from the mesh motion, solved after every Newton update. Its exact Jacobian is
J_0 + theta dt C E K (``xfsi_solver.research.exact_jacobian``), with E the extension of the interface values by
the mesh motion, which makes it dense. Here E is not formed: the unknowns w of the mesh motion away from the
boundary (all of z and the interior u_f for the mixed biharmonic mesh motion; the interior u_f for the harmonic
one) are kept as unknowns of a larger linear system,

    [ J_0 + C_i S    C_w  ] [dx]   [F]
    [ A_wU S         A_ww ] [dw] = [0],

with S = theta dt K the map from v to the interface values of u_f (``fluid_ale_derivative``), C_i S the interface
ALE terms, C_w the derivative of the residual with respect to w, A_ww the mesh motion matrix in w and A_wU S its
dependence on v through the interface values. The mesh motion's own residual is zero, since the solver solves it
exactly after every update. Eliminating dw gives the exact Jacobian, so this system solved exactly gives the
exact Newton step.

The system is assembled after every assembly of the Jacobian, in the groups v_s (v on the nodes of the solid
cells, with the interface), w, v_f (the other v) and p, block by block, with the blocks in ``drop`` left out, and
solved for every Newton update by its own KSP (:class:`FullJacobian`), with MUMPS LU or a fieldsplit by groups
in a given order, each block by MUMPS LU. The mesh motion matrix is assembled once, on the reference
configuration, so the block of w alone never changes: in a fieldsplit where w is a split of its own, its
factorization is computed once and reused (``lag``). Only the (v, p) part of the solution is the Newton update:
w is still set by the mesh motion, from the new interface values. The multiplicative fieldsplit in the order v_s, w,
(v_f, p) is a partitioned iteration in the manner of a Neumann-Dirichlet scheme: the solid with the current
traction of the fluid, the mesh motion with the new interface, and the fluid with the new interface velocity on
the moved mesh.
"""

import numpy as np
from petsc4py import PETSc

GROUPS = ("v_s", "w", "v_f", "p")
LU_OPTIONS = {"ksp_type": "preonly", "pc_type": "lu", "pc_factor_mat_solver_type": "mumps", "mat_mumps_cntl_1": 1e-4}


def solid_velocity_mask(newton) -> np.ndarray:
    """Whether each owned dof of v (unrolled, in the order of the owned v rows of the Newton system) lies on a
    node of a solid cell, the interface included."""
    import dolfinx

    domain, V = newton.domain, newton.fields.V
    bs = V.dofmap.index_map_bs
    num_owned_nodes = V.dofmap.index_map.size_local
    solid_nodes = dolfinx.fem.locate_dofs_topological(
        V, domain.mesh.topology.dim, domain.cell_tags.find(domain.solid_tag)
    )
    solid_nodes = solid_nodes[solid_nodes < num_owned_nodes]
    in_solid = np.zeros(bs * num_owned_nodes, dtype=bool)
    in_solid[(bs * solid_nodes[:, None] + np.arange(bs)).ravel()] = True
    return in_solid


def _is(indices, comm) -> PETSc.IS:
    return PETSc.IS().createGeneral(np.asarray(indices, dtype=PETSc.IntType), comm=comm)


class FullJacobian:
    """The full Jacobian of ``newton`` (a ``xfsi_solver.fsi.newton.FSINewtonSolver`` built without interface ALE
    terms, whose Jacobian is J_0) with the mesh motion unknowns, assembled in the groups ``GROUPS`` after every
    assembly of the Jacobian, and the KSP that solves it for each Newton update, as the preconditioner of the
    Newton KSP, which must be preonly. ``fluid_ale`` is the dict of ``attach_fluid_ale_derivative``, attached
    before.

    - ``pc``: "lu" (MUMPS LU of the whole system), or "multiplicative" or "additive", a fieldsplit into
      ``splits``, each a tuple of groups, in that order, each split by MUMPS LU.
    - ``drop``: the blocks (row group, column group) to leave out, never a diagonal one.
    - ``interface_ale``, ``mesh_ale``: whether to include C_i S and C_w, the derivative of the residual through
      the interface values and through the interior mesh motion.
    - ``lag``: the splits of a fieldsplit, by name (their groups joined by "_", as "v_f_p"), factorized only at
      the first assembly and reused after that. With None, the split ("w",), if there is one: its block is the
      constant mesh motion matrix, so this changes nothing but the cost. Other splits lagged give a
      preconditioner from an older Jacobian.
    """

    def __init__(
        self,
        newton,
        fluid_ale: dict,
        *,
        pc: str = "lu",
        splits: tuple = (("v_s",), ("w",), ("v_f", "p")),
        drop=(),
        interface_ale: bool = True,
        mesh_ale: bool = True,
        lag=None,
        options_prefix: str = "full_jacobian_",
    ):
        if newton.kind is not None or newton.interface_ale_terms is not None:
            raise ValueError("the full Jacobian needs a monolithic J_0: no interface ALE, no fieldsplit options")
        if newton.options.gamma_reassemble is not None:
            raise ValueError("the full Jacobian needs gamma_reassemble=None")
        drop = {tuple(block) for block in drop}
        for row, col in drop:
            if row not in GROUPS or col not in GROUPS or row == col:
                raise ValueError(f"cannot drop the block ({row}, {col})")
        if pc not in ("lu", "multiplicative", "additive"):
            raise ValueError(f"unknown pc {pc!r}")
        if pc != "lu" and sorted(g for split in splits for g in split) != sorted(GROUPS):
            raise ValueError(f"the splits {splits} must hold every group of {GROUPS} once")
        names = ["_".join(split) for split in splits] if pc != "lu" else []
        if lag is None:
            lag = ("w",) if "w" in names else ()
        for name in lag:
            if name not in names:
                raise ValueError(f"cannot lag {name!r}: the splits are {names}")
        self.lag = tuple(lag)
        self.newton, self.data = newton, fluid_ale["data"]
        self.pc_kind, self.splits, self.drop = pc, splits, drop
        self.interface_ale, self.mesh_ale = interface_ale, mesh_ale
        J = newton.problem.A
        comm = self.comm = J.getComm()
        mpi_comm = comm.tompi4py()

        # The groups of the Newton system, in its global numbering
        first, end = J.getOwnershipRange()
        num_v = newton.num_v
        in_solid = solid_velocity_mask(newton)
        self.vp_local = {
            "v_s": np.flatnonzero(in_solid),
            "v_f": np.flatnonzero(~in_solid),
            "p": np.arange(num_v, end - first),
        }
        self.vp_is = {g: _is(first + local, comm) for g, local in self.vp_local.items()}

        # The mesh motion: its matrix A without boundary conditions, in its unknowns (z, u_f) or u_f, and w,
        # its unknowns off the boundary of the fluid, in the numbering of A.
        displacements = newton.displacements
        mesh_motion = displacements.mesh_motion
        A = mesh_motion._A
        A_first = A.getOwnershipRange()[0]
        blocks = mesh_motion._problem.b.getAttr("_blocks")
        offsets = blocks[0] if blocks is not None else (0, A.getLocalSize()[0])
        U_f = newton.fields.U_f
        bs = U_f.dofmap.index_map_bs
        num_u = bs * U_f.dofmap.index_map.size_local
        u_offset = offsets[-2]  # u_f is the last unknown of the mesh motion
        boundary = (bs * displacements.u_f_bc_dofs[:, None] + np.arange(bs)).ravel()
        interior = np.ones(num_u, dtype=bool)
        interior[boundary[boundary < num_u]] = False
        other = np.arange(offsets[0], u_offset)  # z, if any: it has no boundary conditions
        w_local = np.concatenate([other, u_offset + np.flatnonzero(interior)])
        w_is = _is(A_first + w_local, comm)
        u_is = _is(A_first + u_offset + np.arange(num_u), comm)  # the columns of u_f, in the numbering of U_f
        self.A_ww = A.createSubMatrix(w_is, w_is)
        A_wU = A.createSubMatrix(w_is, u_is)
        self.M_wv = A_wU.matMult(self.data["S"])  # A_wU S, the mesh motion's dependence on v
        A_wU.destroy()
        num_w = w_local.size
        w_first = mpi_comm.exscan(num_w) or 0
        self.w_all = _is(w_first + np.arange(num_w), comm)
        # The selection of the interior columns of u_f into w, for C_w = C P
        U_first = bs * U_f.dofmap.index_map.local_range[0]
        P = PETSc.Mat().createAIJ(((num_u, PETSc.DETERMINE), (num_w, PETSc.DETERMINE)), nnz=(1, 0), comm=comm)
        rows = U_first + np.flatnonzero(interior)
        cols = w_first + other.size + np.arange(rows.size)
        for row, col in zip(rows, cols, strict=True):
            P.setValue(row, col, 1.0)
        P.assemble()
        self.P = P
        for obj in (w_is, u_is):
            obj.destroy()

        self.matrix = None
        self.ksp = PETSc.KSP().create(comm)
        self.ksp.setOptionsPrefix(options_prefix)
        self._options_prefix = options_prefix
        self._rhs = self._solution = None
        newton._add_jacobian_hook(lambda snes, assembled: self.assemble())
        newton._on_destroy(self.destroy)
        outer = newton.solver.getKSP()
        outer.setType("preonly")
        outer.getPC().setType("python")
        outer.getPC().setPythonContext(self)

    def blocks(self) -> dict:
        """The blocks of the full Jacobian at the current state, by (row group, column group), None where
        dropped or zero."""
        J, data = self.newton.problem.A, self.data
        J_vp = J.copy()
        if self.interface_ale:
            J_vp.axpy(1.0, data["CS"], structure=PETSc.Mat.Structure.DIFFERENT_NONZERO_PATTERN)
        C_w = data["C"].matMult(self.P) if self.mesh_ale else None
        result = {}
        for row in GROUPS:
            for col in GROUPS:
                if (row, col) in self.drop:
                    result[row, col] = None
                elif row == "w" and col == "w":
                    result[row, col] = self.A_ww.copy()
                elif row == "w":
                    result[row, col] = self.M_wv.createSubMatrix(self.w_all, self.vp_is[col])
                elif col == "w":
                    result[row, col] = None if C_w is None else C_w.createSubMatrix(self.vp_is[row], self.w_all)
                else:
                    result[row, col] = J_vp.createSubMatrix(self.vp_is[row], self.vp_is[col])
        J_vp.destroy()
        if C_w is not None:
            C_w.destroy()
        return result

    def assemble(self) -> None:
        blocks = self.blocks()
        nest = PETSc.Mat().createNest([[blocks[r, c] for c in GROUPS] for r in GROUPS], comm=self.comm)
        if self.matrix is None:
            self.matrix = nest.convert("aij")
            self._set_up(nest)
        else:
            # The same sparsity at every assembly: into the same matrix, so that the factorizations keep their
            # symbolic analysis
            nest.convert("aij", out=self.matrix)
        self.ksp.setOperators(self.matrix)
        for block in blocks.values():
            if block is not None:
                block.destroy()
        nest.destroy()

    def _set_up(self, nest) -> None:
        """The index sets of the groups in the numbering of the full Jacobian, and its KSP."""
        # The nest numbers the owned rows of each rank group by group, in the order of GROUPS
        first = nest.getOwnershipRange()[0]
        sizes = {g: (self.M_wv.getLocalSize()[0] if g == "w" else self.vp_local[g].size) for g in GROUPS}
        starts = np.cumsum([0] + [sizes[g] for g in GROUPS])
        self.full_local = {g: starts[k] + np.arange(sizes[g]) for k, g in enumerate(GROUPS)}
        self.full_is = {g: _is(first + self.full_local[g], self.comm) for g in GROUPS}
        self._rhs = PETSc.Vec().createMPI((nest.getLocalSize()[0], PETSc.DETERMINE), comm=self.comm)
        self._solution = self._rhs.duplicate()
        opts = PETSc.Options()
        prefix = self._options_prefix
        ksp = self.ksp
        ksp.setType("preonly")
        if self.pc_kind == "lu":
            for key, value in LU_OPTIONS.items():
                opts[f"{prefix}{key}"] = value
            ksp.setFromOptions()
        else:
            names = ["_".join(split) for split in self.splits]
            for name in names:
                for key, value in LU_OPTIONS.items():
                    opts[f"{prefix}fieldsplit_{name}_{key}"] = value
                # PCFieldSplit refills the split's submatrix at every assembly, which would refactorize it
                opts[f"{prefix}fieldsplit_{name}_ksp_reuse_preconditioner"] = name in self.lag
            pc = ksp.getPC()
            pc.setType("fieldsplit")
            pc.setFieldSplitType(
                PETSc.PC.CompositeType.MULTIPLICATIVE
                if self.pc_kind == "multiplicative"
                else PETSc.PC.CompositeType.ADDITIVE
            )
            index_sets = []
            for name, split in zip(names, self.splits, strict=True):
                indices = np.sort(np.concatenate([self.full_is[g].getIndices() for g in split]))
                index_sets.append((name, _is(indices, self.comm)))
            pc.setFieldSplitIS(*index_sets)

    # The Python context of the Newton KSP's preconditioner

    def setUp(self, pc) -> None:
        pass

    def apply(self, pc, x: PETSc.Vec, y: PETSc.Vec) -> None:
        """y = the (v, p) part of the solution of the full system with right-hand side (x, 0)."""
        rhs = self._rhs.getArray()
        rhs[:] = 0.0
        x_array = x.getArray(readonly=True)
        for g in ("v_s", "v_f", "p"):
            rhs[self.full_local[g]] = x_array[self.vp_local[g]]
        self.ksp.solve(self._rhs, self._solution)
        reason = self.ksp.getConvergedReason()
        if reason < 0:
            raise RuntimeError(f"the solve with the full Jacobian failed: {reason}")
        solution = self._solution.getArray(readonly=True)
        y_array = y.getArray()
        for g in ("v_s", "v_f", "p"):
            y_array[self.vp_local[g]] = solution[self.full_local[g]]

    def destroy(self, pc=None) -> None:
        """Destroy the matrices and the KSP; PETSc also calls this, with the PC, when it destroys the Newton
        KSP's preconditioner."""
        if getattr(self, "_destroyed", False):
            return
        self._destroyed = True
        for obj in (self.matrix, self.A_ww, self.M_wv, self.P, self.ksp, self._rhs, self._solution, self.w_all):
            if obj is not None:
                obj.destroy()
        for index_set in (*self.vp_is.values(), *getattr(self, "full_is", {}).values()):
            index_set.destroy()


def attach_full_jacobian(newton, fluid_ale: dict, **kwargs) -> FullJacobian:
    """Make ``newton`` solve each Newton update with the assembled full Jacobian (:class:`FullJacobian`, with
    ``kwargs``)."""
    return FullJacobian(newton, fluid_ale, **kwargs)
