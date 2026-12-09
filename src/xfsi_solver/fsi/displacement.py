# Copyright (C) 2026 Ottar Hellan
#
# SPDX-License-Identifier: MIT

"""The displacements of a monolithic ALE FSI problem in velocity-pressure form, set from the velocity.

The solid displacement follows from the kinematic relation of the theta-scheme, u_s = u_s_old + dt * (theta * v +
(1 - theta) * v_old), node by node, and so do the values of the fluid displacement u_f on the interface, which
a mesh motion extends into the fluid.
"""

import dolfinx
import dolfinx.fem.petsc
import numpy as np

from xfsi_solver.fsi.domain import FSIDomain
from xfsi_solver.fsi.fields import FSIFields
from xfsi_solver.mesh_motion import NonlinearMeshMotion, default_mesh_motion_solver_options


def _unrolled(dofs: np.ndarray, block_size: int) -> np.ndarray:
    """The unrolled dofs of the blocked ``dofs``, all components of each node in turn."""
    return (block_size * dofs[:, None] + np.arange(block_size)).ravel()


def default_mesh_motion_description(options: dict | None, num_components: int) -> str | None:
    """The description of the default mesh motion solve, MUMPS on the x component with the factorization
    ``options["block_pc_type"]``, or None if ``options`` are not those of
    ``default_mesh_motion_solver_options`` with only another factorization."""
    default = default_mesh_motion_solver_options(num_components)
    if options is None:
        options = default
    if {k: v for k, v in options.items() if k != "block_pc_type"} != {
        k: v for k, v in default.items() if k != "block_pc_type"
    }:
        return None
    factorization = {"lu": "LU", "cholesky": "Cholesky"}.get(options.get("block_pc_type"), options.get("block_pc_type"))
    components = "both\n    components" if num_components == 2 else "all\n    three components"
    return f"MUMPS {factorization} on the x component, once for the whole run, for {components} at once by MatMatSolve"


class DisplacementUpdate:
    """Sets u_s and u_f of ``fields`` from v: u_s by the kinematic relation, node by node, and u_f by its
    values on the interface, from the same relation, extended into the fluid by the mesh motion.

    ``solid_bcs`` are the Dirichlet conditions of u_s, such as where the solid is clamped, which hold already
    since v and v_old vanish there, and are set again exactly after each update. u_f is 0 on the boundary of
    the fluid but the interface.

    The mesh motion is ``mesh_motion_type(u_f, bcs, solver_options=mesh_motion_options,
    max_quadrature_degree=mesh_motion_max_quadrature_degree)``, one of the functions of
    ``xfsi_solver.mesh_motion``, or a ``functools.partial`` of one with further arguments bound. A linear one
    has a matrix that is the same for the whole run, so it is assembled once, and by default factorized once,
    in the first solve; ``mesh_motion_options`` set its KSP, which may also be an iterative one. A nonlinear
    one, such as the stiffened harmonic mesh motion, is solved from the current u_f in every update, by the
    SNES that ``mesh_motion_options`` set: to convergence, or by one Newton step.

    U and V must have the same element: the dofs of a cell are then in the same order in U_s, U_f and V, and
    the dofmaps of the cells give the dof of v at each dof of u_s and u_f.
    """

    def __init__(
        self,
        domain: FSIDomain,
        fields: FSIFields,
        solid_bcs: list[dolfinx.fem.DirichletBC],
        theta: float,
        dt: float,
        *,
        mesh_motion_type,
        mesh_motion_options: dict | None = None,
        mesh_motion_max_quadrature_degree: int | None = None,
    ):
        if fields.U_s.ufl_element() != fields.V.ufl_element():
            raise ValueError(
                "The nodal update needs the same element for U and V, not "
                f"{fields.U_s.ufl_element()} and {fields.V.ufl_element()}"
            )
        self.fields = fields
        self.solid_bcs = solid_bcs
        self.theta = theta
        self.dt = dt
        V, U_s, U_f = fields.V, fields.U_s, fields.U_f
        fluid_mesh = domain.fluid.mesh
        block_size = U_s.dofmap.index_map_bs

        # u_f is 0 on the boundary of the fluid, and on the interface the displacement of the solid.
        self.u_f_bc_func = dolfinx.fem.Function(U_f)
        self.u_f_bc_func.x.array[:] = 0.0
        boundary_facets = dolfinx.mesh.exterior_facet_indices(fluid_mesh.topology)
        self.u_f_bc_dofs = dolfinx.fem.locate_dofs_topological(U_f, fluid_mesh.geometry.dim - 1, boundary_facets)
        self.u_f_bc = dolfinx.fem.dirichletbc(self.u_f_bc_func, self.u_f_bc_dofs)

        # The dof of v at each local dof of u_s, owned and ghost, unrolled
        num_u_s_dofs = U_s.dofmap.index_map.size_local + U_s.dofmap.index_map.num_ghosts
        v_dof_of_u_s = np.empty(num_u_s_dofs, dtype=np.int32)
        v_dof_of_u_s[U_s.dofmap.list[domain.solid.cells]] = V.dofmap.list[domain.solid.parent_cells]
        self.v_dof_of_u_s = _unrolled(v_dof_of_u_s, block_size)

        self.mesh_motion = mesh_motion_type(
            fields.u_f,
            [self.u_f_bc],
            solver_options=mesh_motion_options,
            max_quadrature_degree=mesh_motion_max_quadrature_degree,
        )
        self.mesh_motion_options = mesh_motion_options
        self.mesh_motion_max_quadrature_degree = mesh_motion_max_quadrature_degree
        # A functools.partial, which binds further arguments of a mesh motion, has the name of its function
        self._mesh_motion_name = getattr(mesh_motion_type, "func", mesh_motion_type).__name__.removesuffix(
            "_mesh_motion"
        )
        self.nonlinear = isinstance(self.mesh_motion, NonlinearMeshMotion)

        # The interface dofs of u_f, and the dofs of v at the same nodes. Every dof of u_f on a rank lies in
        # one of its fluid cells, whose dofs of v the rank holds too, and v is up to date on its ghosts, so
        # the values are set on the owned and ghost dofs alike, without communication. locate_dofs_topological
        # finds the interface dofs also on ranks that hold them only through fluid cells that touch the
        # interface at a vertex (remote=True), which no interface facet of the rank would reach.
        interface_dofs = dolfinx.fem.locate_dofs_topological(
            U_f,
            fluid_mesh.topology.dim - 1,
            domain.fluid.facet_tags.find(domain.interface_tag),
            remote=True,
        )
        num_u_f_dofs = U_f.dofmap.index_map.size_local + U_f.dofmap.index_map.num_ghosts
        v_dof_of_u_f = np.empty(num_u_f_dofs, dtype=np.int32)
        v_dof_of_u_f[U_f.dofmap.list[domain.fluid.cells]] = V.dofmap.list[domain.fluid.parent_cells]
        self.interface_u_f = _unrolled(interface_dofs, block_size)
        self.interface_v = _unrolled(v_dof_of_u_f[interface_dofs], block_size)

    def update(self) -> None:
        """Set u_s and the interface values of u_f from v by the kinematic relation, node by node, and u_f
        by the mesh motion."""
        f, dt, theta = self.fields, self.dt, self.theta
        f.u_s.x.array[:] = f.u_s_old.x.array + dt * (
            theta * f.v.x.array[self.v_dof_of_u_s] + (1.0 - theta) * f.v_old.x.array[self.v_dof_of_u_s]
        )
        for bc in self.solid_bcs:
            bc.set(f.u_s.x.array)
        self.u_f_bc_func.x.array[self.interface_u_f] = f.u_f_old.x.array[self.interface_u_f] + dt * (
            theta * f.v.x.array[self.interface_v] + (1.0 - theta) * f.v_old.x.array[self.interface_v]
        )
        self.mesh_motion.solve()

    def start_step(self, t: float) -> None:
        """Label the log rows of the mesh motion solves of the step to time ``t``, if the mesh motion keeps a
        log."""
        if self.nonlinear:
            self.mesh_motion.start_step(t)

    def extend(self, boundary_values: np.ndarray) -> np.ndarray:
        """The mesh motion of the boundary values ``boundary_values`` of u_f (owned and ghost, 0 but on the
        interface), as an array of u_f, by the solver of the mesh motion, with whatever
        ``mesh_motion_options`` set: a factorization reused from the update, or an iterative solve. The
        mesh motion is linear, so this is the derivative of u_f with respect to its interface values in that
        direction. u_f and the other functions of the mesh motion are left as they were. A nonlinear mesh
        motion has no such derivative here, so this raises ``NotImplementedError`` for one."""
        if self.nonlinear:
            raise NotImplementedError("extend needs a linear mesh motion")
        unknowns = self.mesh_motion.unknowns
        saved = [w.x.array.copy() for w in unknowns]
        saved_bc = self.u_f_bc_func.x.array.copy()
        self.u_f_bc_func.x.array[:] = boundary_values
        try:
            self.mesh_motion.solve()
            result = self.fields.u_f.x.array.copy()
        finally:
            for w, values in zip(unknowns, saved, strict=True):
                w.x.array[:] = values
            self.u_f_bc_func.x.array[:] = saved_bc
        return result

    def description(self) -> str:
        if self.nonlinear:
            reuse = self.mesh_motion.jacobian_every
            jacobian = "every Newton step" if reuse is None else f"the first solve of every {reuse} time steps"
            return (
                f"{self._mesh_motion_name}, with the SNES options {self.mesh_motion.solver_options}, "
                f"the Jacobian assembled in {jacobian}"
            )
        default = default_mesh_motion_description(self.mesh_motion_options, self.fields.U_f.dofmap.index_map_bs)
        if default is not None:
            return f"{self._mesh_motion_name}, {default}"
        return f"{self._mesh_motion_name}, with the KSP options {self.mesh_motion_options}"

    def destroy(self) -> None:
        """Destroy the mesh motion solver, collectively: call on all ranks."""
        self.mesh_motion.destroy()
