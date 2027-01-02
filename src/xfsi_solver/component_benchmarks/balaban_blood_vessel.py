# Copyright (C) 2027 Ottar Hellan
#
# SPDX-License-Identifier: MIT

"""The "2D Blood Vessel" problem of G. Balaban, "A Newton's Method Finite Element Algorithm for Fluid-Structure
Interaction", master's thesis, University of Oslo, 2012 (Table 5.3, eq. 5.4), with a choice of Jacobians.

A pressure pulse travels along the walls of a fluid channel, 6 x 0.8, between two solid walls, 0.1 thick, clamped
at both ends. The residual is the thesis's time-discrete residual, eq. 3.18: the unknowns are the velocity U_F,
the pressure P_F and the displacement D_F of the fluid, the displacement D_S and the velocity U_S of the solid,
and piecewise constant Lagrange multipliers L_U and L_D on the interface for U_F = U_S and D_F = D_S. The midpoint
rule is used in time, except for D_F in the fluid equations and for the pressure, which are at the new time. The
mesh equation is dD_F/dt - div(Sigma_D(D_F)) = 0, with a linear elastic stress Sigma_D.

Where the thesis's text leaves the problem open, the choices are those of its published code (CBC.Solve,
https://launchpad.net/cbc.solve, revision 923, demo/swing/bloodvessel2d and cbc/swing/fsinewton):

- the amplitude of the pulse is C = 0.05, and it is C cos(0.1 pi (x - 0.25 t)) for -0.2 <= x - 0.25 t < 0.2;
- it is a Dirichlet condition on P_F on the interface, whose mass equations are then not imposed;
- the mesh has 60 x 10 squares with both diagonals ("crossed"), with the 1271 vertices of the thesis's Table 6.4,
  and not one diagonal as in Table 5.3;
- D_S, U_S and D_F are piecewise linear, and the ends of the fluid mesh are free, where Table 5.3 has D_F = 0
  (``mesh_ends``).

All Jacobians are for the same residual. They differ in the ALE blocks, the derivatives of the fluid equations
with respect to D_F in the rows of the momentum equation (v_F), of the mass equation (q_F) and of the traction of
the fluid on the solid (c_S), see ``JACOBIANS``.
"""

import argparse
import json
from dataclasses import dataclass, field
from pathlib import Path
from timeit import default_timer as timer

import dolfinx
import dolfinx.fem.petsc
import numpy as np
import scifem
import ufl
from mpi4py import MPI
from petsc4py import PETSc

from xfsi_solver.fsi.domain import FSIDomain
from xfsi_solver.fsi.materials import Solid
from xfsi_solver.fsi.models import cofactor, determinant
from xfsi_solver.tools.quadrature import fix_quadrature_degree

LENGTH, HEIGHT, WALL = 6.0, 1.0, 0.1
MARKERS = {"solid": 1, "fluid": 2, "interface": 11, "fluid_end": 21, "solid_end": 22}
NAMES = ("U_F", "P_F", "L_U", "D_S", "U_S", "D_F", "L_D")

#: What each Jacobian has in the ALE blocks.
JACOBIANS = {
    "full": "all of them: the exact Jacobian",
    "interface_ale": "the columns of the interface nodes of D_F, in the rows of v_F, q_F and c_S",
    "j0": "nothing",
    "columns": "the columns of the interface nodes of D_F in the rows of v_F and q_F, and all of the rows of c_S",
    "rows_columns": "as 'columns', but in the rows of v_F and q_F only those of the interface nodes",
    "no_vq": "nothing in the rows of v_F and q_F, and all of the rows of c_S",
    "facet": "in the rows of v_F and q_F, the integrand of the cell integral over the fluid integrated over the "
    "interface facets instead, and all of the rows of c_S: 'simplify_jacobian' of the thesis's code",
    "facet_scaled": "as 'facet', but with the area of the cell over the length of the facet as a weight, so that it "
    "is a one-sided quadrature of the cell integral over the cells at the interface",
}


@dataclass(frozen=True)
class Parameters:
    """The parameters of the problem. ``mesh_ends`` is "free" or "fixed" (D_F = 0), ``pressure_load`` "dirichlet"
    (the thesis's condition P_F = p* on the interface) or "traction" (the fluid pressure is free on the interface,
    where the mass equation then holds, p* is an additional pressure on the walls, and the normal stress is zero
    but for the viscous part at the ends). ``pulse_time``, if given, is the time at which the pulse is evaluated in
    every step, for a load that does not depend on dt."""

    dt: float = 0.5
    rho_s: float = 4.0
    rho_f: float = 1.0
    mu_f: float = 0.002
    mu_s: float = 5.0
    lambda_s: float = 2.0
    mu_d: float = 100.0
    lambda_d: float = 100.0
    amplitude: float = 0.05
    displacement_degree: int = 1
    diagonal: str = "crossed"
    refinement: int = 1
    mesh_ends: str = "free"
    pressure_load: str = "dirichlet"
    pulse_time: float | None = None
    atol: float = 1e-6
    max_it: int = 100


def pulse(x: np.ndarray, t: float, amplitude: float) -> np.ndarray:
    """The pressure pulse p* of eq. 5.4 at the coordinates ``x`` along the vessel."""
    s = x - 0.25 * t
    return np.where((s >= -0.2) & (s < 0.2), amplitude * np.cos(0.1 * np.pi * s), 0.0)


def create_domain(diagonal: str = "crossed", refinement: int = 1, comm: MPI.Comm = MPI.COMM_SELF) -> FSIDomain:
    """The vessel, on a mesh of 60 x 10 squares, each split by its diagonals, with the tags ``MARKERS``."""
    mesh = dolfinx.mesh.create_rectangle(
        comm,
        [[0.0, 0.0], [LENGTH, HEIGHT]],
        [60 * refinement, 10 * refinement],
        diagonal=getattr(dolfinx.mesh.DiagonalType, diagonal),
    )
    tol = 1e-10

    def in_fluid(x):
        return (x[1] > WALL - tol) & (x[1] < HEIGHT - WALL + tol)

    num_cells = mesh.topology.index_map(2).size_local + mesh.topology.index_map(2).num_ghosts
    cell_values = np.full(num_cells, MARKERS["solid"], dtype=np.int32)
    cell_values[dolfinx.mesh.locate_entities(mesh, 2, in_fluid)] = MARKERS["fluid"]
    cell_tags = dolfinx.mesh.meshtags(mesh, 2, np.arange(num_cells, dtype=np.int32), cell_values)

    mesh.topology.create_entities(1)
    mesh.topology.create_connectivity(1, 2)
    values = np.zeros(mesh.topology.index_map(1).size_local + mesh.topology.index_map(1).num_ghosts, dtype=np.int32)
    at_end = dolfinx.mesh.locate_entities_boundary(mesh, 1, lambda x: np.isclose(x[0], 0.0) | np.isclose(x[0], LENGTH))
    at_fluid_end = np.intersect1d(at_end, dolfinx.mesh.locate_entities(mesh, 1, in_fluid))
    values[at_end] = MARKERS["solid_end"]
    values[at_fluid_end] = MARKERS["fluid_end"]
    for y in (WALL, HEIGHT - WALL):
        values[dolfinx.mesh.locate_entities(mesh, 1, lambda x, y=y: np.isclose(x[1], y))] = MARKERS["interface"]
    facets = np.flatnonzero(values).astype(np.int32)
    facet_tags = dolfinx.mesh.meshtags(mesh, 1, facets, values[facets])
    return FSIDomain.from_meshtags(
        mesh,
        cell_tags,
        facet_tags,
        fluid_tag=MARKERS["fluid"],
        solid_tag=MARKERS["solid"],
        interface_tag=MARKERS["interface"],
    )


@dataclass
class Step:
    """One time step: the residual norms of the iterates, the smallest det(I + grad D_F) over the fluid cells at
    each, and how the Newton iteration ended."""

    t: float
    norms: list = field(default_factory=list)
    min_det: list = field(default_factory=list)
    converged: bool = False
    reason: int = 0

    @property
    def iterations(self) -> int:
        return len(self.norms) - 1


class BloodVessel:
    """The problem with the parameters ``parameters``, solved by Newton's method with the Jacobian ``jacobian``, one
    of ``JACOBIANS``, assembled in every iteration, without line search, from the state of the previous step."""

    def __init__(self, parameters: Parameters, jacobian: str = "full"):
        if jacobian not in JACOBIANS:
            raise ValueError(f"jacobian must be one of {list(JACOBIANS)}, not {jacobian!r}")
        if parameters.mesh_ends not in ("free", "fixed") or parameters.pressure_load not in ("dirichlet", "traction"):
            raise ValueError("mesh_ends must be 'free' or 'fixed', and pressure_load 'dirichlet' or 'traction'")
        self.parameters = parameters
        self.t = 0.0
        self._create_spaces()
        self._create_bcs()
        self._create_residual()
        self._create_jacobian_forms()
        self._create_solver()
        self.jacobian = jacobian

    # Set-up

    def _create_spaces(self) -> None:
        p = self.parameters
        self.domain = domain = create_domain(p.diagonal, p.refinement)
        mesh = domain.mesh
        gamma, gamma_map, _, _ = dolfinx.mesh.create_submesh(mesh, 1, domain.interface_facets)
        self.entity_maps = [domain.fluid.cell_map, domain.solid.cell_map, gamma_map]
        fluid, solid, degree = domain.fluid.mesh, domain.solid.mesh, p.displacement_degree
        self.spaces = [
            dolfinx.fem.functionspace(fluid, ("P", 2, (2,))),
            dolfinx.fem.functionspace(fluid, ("P", 1)),
            dolfinx.fem.functionspace(gamma, ("DG", 0, (2,))),
            dolfinx.fem.functionspace(solid, ("P", degree, (2,))),
            dolfinx.fem.functionspace(solid, ("P", degree, (2,))),
            dolfinx.fem.functionspace(fluid, ("P", degree, (2,))),
            dolfinx.fem.functionspace(gamma, ("DG", 0, (2,))),
        ]
        self.new = [dolfinx.fem.Function(space, name=name) for space, name in zip(self.spaces, NAMES, strict=True)]
        self.old = [dolfinx.fem.Function(space) for space in self.spaces]
        sizes = [space.dofmap.index_map.size_local * space.dofmap.index_map_bs for space in self.spaces]
        self.offsets = np.concatenate([[0], np.cumsum(sizes)])
        self.pulse = dolfinx.fem.Function(self.spaces[1])

        # The interface from both sides: one-sided, for terms with the multipliers, and two-sided, for the traction
        # of the fluid on the solid.
        data = scifem.compute_interface_data(domain.cell_tags, domain.interface_facets)
        fluid_first = domain.cell_tags.values[data[0, 0]] == MARKERS["fluid"]
        sides = (data[:, :2], data[:, 2:]) if fluid_first else (data[:, 2:], data[:, :2])
        ends = dolfinx.fem.compute_integration_domains(
            dolfinx.fem.IntegralType.exterior_facet, mesh.topology, domain.facet_tags.find(MARKERS["fluid_end"])
        )
        ds = ufl.Measure(
            "ds", domain=mesh, subdomain_data=[(1, sides[0].flatten()), (2, sides[1].flatten()), (3, ends.flatten())]
        )
        self.ds_fluid, self.ds_solid, self.ds_end = ds(1), ds(2), ds(3)
        self.dS = ufl.Measure("dS", domain=mesh, subdomain_data=[(1, data.flatten())])(1)
        self.fluid_side, self.solid_side = ("+", "-") if fluid_first else ("-", "+")

    def _dofs(self, k: int, facets: np.ndarray) -> np.ndarray:
        """The nodes of the space ``k`` on the ``facets`` of its mesh."""
        return dolfinx.fem.locate_dofs_topological(self.spaces[k], 1, facets)

    def _create_bcs(self) -> None:
        p, domain = self.parameters, self.domain
        fluid_tags, solid_tags = domain.fluid.facet_tags, domain.solid.facet_tags
        zero = np.zeros(2)
        clamped = self._dofs(3, solid_tags.find(MARKERS["solid_end"]))
        # Each condition with the function it is on
        conditions = [(self.new[3], dolfinx.fem.dirichletbc(zero, clamped, self.spaces[3]))]
        interface = fluid_tags.find(MARKERS["interface"])
        if p.pressure_load == "dirichlet":
            conditions.append((self.new[1], dolfinx.fem.dirichletbc(self.pulse, self._dofs(1, interface))))
        if p.mesh_ends == "fixed":
            # The nodes of the interface at the ends follow the clamped solid, by the multiplier.
            ends = self._dofs(5, fluid_tags.find(MARKERS["fluid_end"]))
            conditions.append((self.new[5], dolfinx.fem.dirichletbc(zero, ends, self.spaces[5])))
        self.conditions = conditions
        self.bcs = [bc for _, bc in conditions]

        # The rows of the interface nodes of U_F and P_F and the columns of those of D_F, in the Newton system
        def rows(k):
            bs = self.spaces[k].dofmap.index_map_bs
            return (self.offsets[k] + bs * self._dofs(k, interface)[:, None] + np.arange(bs)).ravel()

        self.interface_rows = np.concatenate([rows(0), rows(1)])
        self.interface_columns = rows(5)

    def _create_residual(self) -> None:
        p, mesh = self.parameters, self.domain.mesh
        U_F, P_F, L_U, D_S, U_S, D_F, L_D = self.new
        U_F0, P_F0, _, D_S0, U_S0, D_F0, _ = self.old
        self.tests = ufl.TestFunctions(ufl.MixedFunctionSpace(*self.spaces))
        v_F, q_F, m_U, c_S, v_S, c_F, m_D = self.tests
        self.dt = dolfinx.fem.Constant(mesh, float(p.dt))
        dt = self.dt
        rho_f, mu_f, rho_s, mu_s, lambda_s, mu_d, lambda_d = (
            dolfinx.fem.Constant(mesh, float(c))
            for c in (p.rho_f, p.mu_f, p.rho_s, p.mu_s, p.lambda_s, p.mu_d, p.lambda_d)
        )
        Id, N = ufl.Identity(2), ufl.FacetNormal(mesh)
        dx_fluid, dx_solid = self.domain.dx_fluid, self.domain.dx_solid

        def mid(a, b):
            return 0.5 * (a + b)

        def viscous_gradient(U, D):
            """grad(U) F^-1, with the factor J in the cofactor of the other side"""
            return ufl.grad(U) * ufl.inv(Id + ufl.grad(D))

        U_mid, D_mid = mid(U_F, U_F0), mid(D_F, D_F0)

        def fluid(measure):
            """The momentum and mass equations of the fluid, with the integrals over ``measure``"""
            G = viscous_gradient(U_mid, D_F)
            r = rho_f * determinant(D_F) * ufl.inner((U_F - U_F0) / dt, v_F) * measure
            r += rho_f * ufl.inner(ufl.grad(U_mid) * cofactor(D_F).T * (U_mid - (D_F - D_F0) / dt), v_F) * measure
            r += ufl.inner((mu_f * (G + G.T) - P_F * Id) * cofactor(D_F), ufl.grad(v_F)) * measure
            r += q_F * ufl.inner(cofactor(D_F), ufl.grad(U_mid)) * measure
            return r

        # The ends: the do-nothing condition, mu grad(u) n = 0 with the thesis's free pressure. With the traction
        # load, the pressure there is zero instead, which the natural condition imposes.
        end_stress = mu_f * viscous_gradient(U_mid, D_F).T
        if p.pressure_load == "dirichlet":
            end_stress -= P_F * Id
        self.fluid_ends = -ufl.inner(end_stress * cofactor(D_F) * N, v_F) * self.ds_end
        self.fluid_cells = fluid(dx_fluid)
        # The fluid equations as integrals over the interface facets, for the Jacobians "facet" and "facet_scaled"
        self.fluid_facets = fluid(self.ds_fluid)
        # CellVolume / FacetArea of the cell at each facet, the same for all facets of these meshes
        squares = 4 if p.diagonal == "crossed" else 2
        self.facet_weight = 0.1 / p.refinement / squares

        solid = rho_s * ufl.inner((U_S - U_S0) / dt, c_S) * dx_solid
        solid += ufl.inner(Solid.STVK_piola(mid(D_S, D_S0), lambda_s, mu_s), ufl.grad(c_S)) * dx_solid
        solid += ufl.inner((D_S - D_S0) / dt - mid(U_S, U_S0), v_S) * dx_solid

        mesh_stress = 2.0 * mu_d * ufl.sym(ufl.grad(D_mid)) + lambda_d * ufl.div(D_mid) * Id
        mesh_motion = ufl.inner((D_F - D_F0) / dt, c_F) * dx_fluid
        mesh_motion += ufl.inner(mesh_stress, ufl.sym(ufl.grad(c_F))) * dx_fluid

        coupling = ufl.inner(m_D, D_F) * self.ds_fluid - ufl.inner(m_D, D_S) * self.ds_solid
        coupling += ufl.inner(m_U, U_F) * self.ds_fluid - ufl.inner(m_U, U_S) * self.ds_solid
        coupling += ufl.inner(c_F, L_D) * self.ds_fluid + ufl.inner(v_F, L_U) * self.ds_fluid

        # The traction of the fluid on the solid, with the normal of the solid
        G = viscous_gradient(U_mid, D_mid)
        pressure = mid(P_F, P_F0)
        if p.pressure_load == "traction":
            pressure += self.pulse
        stress = (mu_f * (G + G.T) - pressure * Id) * cofactor(D_mid)
        s, f = self.solid_side, self.fluid_side
        self.traction = -ufl.inner(stress(f) * N(s), c_S(s)) * self.dS

        residual = self.fluid_cells + self.fluid_ends + solid + mesh_motion + coupling + self.traction
        self.residual_blocks = [fix_quadrature_degree(block, 8) for block in ufl.extract_blocks(residual)]

    def _create_jacobian_forms(self) -> None:
        trials = [ufl.TrialFunction(space) for space in self.spaces]
        k_D, ale_rows = NAMES.index("D_F"), (0, 1, 3)  # the columns of D_F in the rows of v_F, q_F and c_S

        def derivative(block, k):
            form = ufl.algorithms.expand_derivatives(ufl.derivative(block, self.new[k], trials[k]))
            return None if form.empty() else form

        full = [[derivative(block, k) for k in range(len(NAMES))] for block in self.residual_blocks]
        frozen = [
            [None if (i in ale_rows and k == k_D) else f for k, f in enumerate(row)] for i, row in enumerate(full)
        ]
        # The diagonal blocks of the pressure and the multipliers are empty. That of the pressure gets a form with the
        # coefficient zero, since dolfinx sets the diagonal of the Dirichlet rows only in blocks that have a form.
        zero = dolfinx.fem.Constant(self.domain.mesh, 0.0)
        full[1][1] = frozen[1][1] = zero * trials[1] * self.tests[1] * self.domain.dx_fluid
        for i in (2, 6):
            full[i][i] = frozen[i][i] = ufl.ZeroBaseForm((ufl.TestFunction(self.spaces[i]), trials[i]))

        def only(blocks):
            """The block forms with the forms ``blocks`` (by row) in the columns of D_F"""
            n = len(NAMES)
            diagonal = [ufl.ZeroBaseForm((ufl.TestFunction(s), t)) for s, t in zip(self.spaces, trials, strict=True)]
            return [[blocks.get(i) if k == k_D and i in blocks else (diagonal[i] if i == k else None) for k in range(n)]
                    for i in range(n)]  # fmt: skip

        facet_blocks = ufl.extract_blocks(self.fluid_facets)
        facets = {i: derivative(fix_quadrature_degree(facet_blocks[i], 8), k_D) for i in (0, 1)}
        self.full_form = full
        self.jacobian_forms = {
            "full": full,
            "frozen": frozen,
            "vq": only({i: full[i][k_D] for i in (0, 1)}),
            "c": only({3: full[3][k_D]}),
            "facet": only(facets),
        }

    def _create_solver(self) -> None:
        p = self.parameters
        self.problem = dolfinx.fem.petsc.NonlinearProblem(
            self.residual_blocks,
            self.new,
            J=self.full_form,
            bcs=self.bcs,
            petsc_options_prefix="balaban_",
            entity_maps=self.entity_maps,
            petsc_options={
                "snes_type": "newtonls",
                "snes_linesearch_type": "none",
                "snes_atol": p.atol,
                "snes_rtol": 0.0,
                "snes_stol": 0.0,
                "snes_max_it": p.max_it,
                "snes_divergence_tolerance": 1e30,
                "ksp_type": "preonly",
                "pc_type": "lu",
                "pc_factor_mat_solver_type": "mumps",
                "mat_mumps_icntl_14": 100,
            },
        )
        jit = {"entity_maps": self.entity_maps}
        self._forms = {
            name: self.problem.J if name == "full" else dolfinx.fem.form(form, **jit)
            for name, form in self.jacobian_forms.items()
        }
        # One matrix with the pattern of every Jacobian, so that adding terms to it never changes its pattern: the
        # LU factorization reuses the symbolic factorization of the first matrix it gets.
        self._A = self._assemble("full")
        for name in ("frozen", "vq", "c", "facet"):
            C = self._assemble(name)
            self._A.axpy(1.0, C, PETSc.Mat.Structure.DIFFERENT_NONZERO_PATTERN)
            C.destroy()
        self._A.setOption(PETSc.Mat.Option.NEW_NONZERO_LOCATION_ERR, True)
        self.solver = self.problem.solver
        self.solver.setJacobian(lambda snes, x, J, P: self.assemble_jacobian(self.jacobian, P), self._A, self._A)
        self.solver.setMonitor(self._monitor)
        self.num_dofs = self.offsets[-1]
        W0 = dolfinx.fem.functionspace(self.domain.fluid.mesh, ("DG", self.parameters.displacement_degree * 2 - 2))
        self._det = dolfinx.fem.Function(W0)
        self._det_expression = dolfinx.fem.Expression(determinant(self.new[5]), W0.element.interpolation_points)

    # Jacobians

    def _assemble(self, name: str) -> PETSc.Mat:
        A = dolfinx.fem.petsc.assemble_matrix(self._forms[name], bcs=self.bcs, diag=1.0 if name == "frozen" else 0.0)
        A.assemble()
        return A

    def assemble_jacobian(self, name: str, A: PETSc.Mat) -> None:
        """Assemble the Jacobian ``name`` of ``JACOBIANS`` at the current state into ``A``."""
        A.zeroEntries()
        if name == "full":
            dolfinx.fem.petsc.assemble_matrix(A, self._forms["full"], bcs=self.bcs)
            A.assemble()
            return
        dolfinx.fem.petsc.assemble_matrix(A, self._forms["frozen"], bcs=self.bcs)
        A.assemble()

        def add(form, scale=1.0, rows=None, columns=None):
            """Add the matrix of ``form``, only its ``rows`` and ``columns`` if given"""
            C = self._assemble(form)
            masks = []
            for selected in (rows, columns):
                mask = None
                if selected is not None:
                    mask = A.createVecLeft()
                    mask.set(0.0)
                    mask.array[selected] = 1.0
                masks.append(mask)
            C.diagonalScale(*masks)
            A.axpy(scale, C, PETSc.Mat.Structure.SUBSET_NONZERO_PATTERN)
            for obj in (C, *(mask for mask in masks if mask is not None)):
                obj.destroy()

        interface = self.interface_columns
        if name == "interface_ale":
            add("vq", columns=interface)
            add("c", columns=interface)
        elif name != "j0":
            add("c")
            if name == "columns":
                add("vq", columns=interface)
            elif name == "rows_columns":
                add("vq", rows=self.interface_rows, columns=interface)
            elif name == "facet":
                add("facet")
            elif name == "facet_scaled":
                add("facet", scale=self.facet_weight)

    def contraction(self, name: str, num: int = 3) -> np.ndarray:
        """The ``num`` largest eigenvalues, by modulus, of the iteration matrix B^-1 (B - J) of Newton's method with
        the Jacobian B = ``name`` in place of the exact J at the current state. B - J only has columns of D_F, so
        these are the eigenvalues of its square block of D_F, computed as a dense matrix."""
        import scipy.sparse
        import scipy.sparse.linalg

        matrices = []
        for jacobian in ("full", name):
            self.assemble_jacobian(jacobian, self._A)
            indptr, indices, values = self._A.getValuesCSR()
            matrices.append(scipy.sparse.csr_matrix((values, indices, indptr), shape=self._A.getSize()).tocsc())
        J, B = matrices
        start, stop = self.offsets[5], self.offsets[6]
        difference = (B - J).tocsc()
        outside = scipy.sparse.hstack([difference[:, :start], difference[:, stop:]])
        if outside.nnz and abs(outside).max() > 1e-12 * abs(J).max():
            raise RuntimeError("The Jacobians differ outside the columns of D_F")
        X = scipy.sparse.linalg.splu(B).solve(difference[:, start:stop].toarray())
        eigenvalues = np.linalg.eigvals(X[start:stop])
        return eigenvalues[np.argsort(-np.abs(eigenvalues))][:num]

    # Solving

    def _monitor(self, snes, iteration, norm) -> None:
        self._det.interpolate(self._det_expression)
        self._step.norms.append(float(norm))
        self._step.min_det.append(float(self._det.x.array.min()))

    def solve_step(self) -> Step:
        """Solve one time step, from the state of the previous one. The state is kept if Newton's method failed."""
        p = self.parameters
        self.t += p.dt
        self._step = step = Step(self.t)
        t = self.t if p.pulse_time is None else p.pulse_time
        self.pulse.interpolate(lambda x: pulse(x[0], t, p.amplitude))
        for new, old in zip(self.new, self.old, strict=True):
            new.x.array[:] = old.x.array
        for function, bc in self.conditions:
            # The Dirichlet values are set in the initial guess.
            bc.set(function.x.array)
        self.problem.solve()
        step.reason = self.solver.getConvergedReason()
        step.converged = step.reason > 0
        if step.converged:
            for new, old in zip(self.new, self.old, strict=True):
                old.x.array[:] = new.x.array
        return step

    def reset(self, jacobian: str) -> None:
        """Go back to the state of rest at t = 0, with the Jacobian ``jacobian``."""
        self.jacobian, self.t = jacobian, 0.0
        for w in (*self.new, *self.old):
            w.x.array[:] = 0.0

    def run(self, num_steps: int) -> list[Step]:
        """Solve ``num_steps`` time steps, or up to the first that fails."""
        steps = []
        for _ in range(num_steps):
            steps.append(self.solve_step())
            if not steps[-1].converged:
                break
        return steps

    def destroy(self) -> None:
        self.solver.destroy()
        self._A.destroy()


def spectra(vessel: BloodVessel, jacobians: list[str], steps: list[int]):
    """Yield the contraction of each of ``jacobians`` at the solutions of the time steps ``steps``, on the trajectory
    of the exact Jacobian."""
    vessel.reset("full")
    for n in range(1, max(steps) + 1):
        if not vessel.solve_step().converged:
            raise RuntimeError(f"Newton's method with the exact Jacobian failed at t = {vessel.t}")
        if n in steps:
            for jacobian in jacobians:
                eigenvalues = vessel.contraction(jacobian)
                yield {"step": n, "jacobian": jacobian, "eigenvalues": eigenvalues}


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--jacobian", choices=list(JACOBIANS), nargs="+", default=["full", "interface_ale", "j0"])
    parser.add_argument("--num-steps", type=int, default=1)
    parser.add_argument("--spectra-steps", type=int, nargs="*", default=[], help="the time steps to give spectra at")
    parser.add_argument("--output", type=Path, help="write the results to this JSON file")
    for name, default in vars(Parameters()).items():
        kind = float if default is None else type(default)
        parser.add_argument("--" + name.replace("_", "-"), type=kind, default=default)
    args = parser.parse_args()
    parameters = Parameters(**{name: getattr(args, name) for name in vars(Parameters())})
    vessel = BloodVessel(parameters)
    results = {"parameters": vars(parameters), "runs": [], "spectra": []}
    for jacobian in args.jacobian:
        vessel.reset(jacobian)
        start = timer()
        steps = vessel.run(args.num_steps)
        iterations = [step.iterations for step in steps]
        last = steps[-1]
        print(
            f"{jacobian}: {len(steps) - (not last.converged)} of {args.num_steps} steps, {sum(iterations)} iterations, "
            f"{iterations[:12]}, reason {last.reason}, |R| {last.norms[0]:.1e} -> {last.norms[-1]:.1e}, "
            f"min det {min(min(step.min_det) for step in steps):.3g}, {timer() - start:.1f} s",
            flush=True,
        )
        results["runs"].append({"jacobian": jacobian, "steps": [vars(step) for step in steps]})
    if args.spectra_steps:
        jacobians = [jacobian for jacobian in args.jacobian if jacobian != "full"]
        for result in spectra(vessel, jacobians, args.spectra_steps):
            values = result["eigenvalues"]
            print(f"step {result['step']}, {result['jacobian']}: spectral radius {abs(values[0]):.2e}, {values[0]:.2e}")
            results["spectra"].append(result | {"eigenvalues": [[float(z.real), float(z.imag)] for z in values]})
    if args.output is not None:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(json.dumps(results))
    vessel.destroy()


if __name__ == "__main__":
    main()
