# Copyright (C) 2026 Ottar Hellan
#
# SPDX-License-Identifier: MIT

"""The exact Jacobian of the velocity-pressure Newton system, with the derivative through the mesh motion, and
the matrices of the derivative of the residual with respect to the fluid displacement, for research on the
approximate Jacobians of the solvers.

The Jacobian of the solvers is J_0, the derivative of the residual with respect to (v, p, ...) with the
displacements held fixed, optionally with the interface ALE terms theta dt C K, where C is the derivative of the
residual with respect to u_f and K maps v to the interface dofs of u_f at the same nodes. The exact Jacobian is
J_0 + theta dt C E K, with E the extension of interface values into the fluid by the mesh motion, which is
linear. :func:`attach_exact_jacobian` makes Newton solve with it, applied as an operator, by the KSP of the
solver options (for example GMRES), with the matrix with the interface ALE terms, J_0 + theta dt C K, as the
preconditioner matrix: each product with the operator takes one solve of the mesh motion, with its own solver,
direct or iterative as its options set (``DisplacementUpdate.extend``), and each assembly of the Jacobian also
assembles C on the whole fluid.

These are not options of the solvers. A research script builds a solver's problem (such as
``xfsi_solver.solvers.fsi2_incompressible.build_problem``), attaches them, and runs the time loop.
"""

import dolfinx
import dolfinx.fem.petsc
import numpy as np
import ufl
from petsc4py import PETSc

from xfsi_solver.tools.quadrature import fix_quadrature_degree


def fluid_ale_derivative(
    *, residual_blocks, u_f, spaces, entity_maps, bcs, problem, num_v, v, interface_u_f, interface_v, scale
):
    """The derivative C of the residual blocks with respect to u_f, as a matrix with the rows of the
    Newton system and the columns of u_f, and S, with the rows of u_f and the columns of the Newton
    system, which maps v to ``scale`` v at the interface dofs of u_f (``interface_u_f``, unrolled, owned
    and ghost, at the dofs ``interface_v`` of v). ``spaces`` are the spaces of the blocks. Returns a
    dict with "assemble", which assembles C and C S at the current state, "data" (C, S, C S and the
    number of owned rows of v, "num_v"), "destroy", and "forms", the block forms of C. The interface ALE
    terms of the Jacobian are theta dt C K = C S, with ``scale`` theta dt, but are assembled by
    ``xfsi_solver.tools.interface_ale``, on the fluid cells with an interface dof only."""
    U_f = u_f.function_space
    trial = ufl.TrialFunction(U_f)
    forms = []
    for block, space in zip(residual_blocks, spaces, strict=True):
        derivative = ufl.derivative(block, u_f, trial)
        if derivative.empty():
            derivative = ufl.ZeroBaseForm((ufl.TestFunction(space), trial))
        forms.append([dolfinx.fem.form(derivative, entity_maps=entity_maps)])
    C = dolfinx.fem.petsc.create_matrix(forms)
    J = problem.A
    comm_ = J.getComm()

    # The global row of the Newton system of each owned and ghost dof of v: the owned rows of v come first
    # in the owned rows of each rank.
    global_v = dolfinx.fem.Function(v.function_space)
    global_v.x.array[:num_v] = J.getOwnershipRange()[0] + np.arange(num_v)
    global_v.x.scatter_forward()
    index_map = U_f.dofmap.index_map
    bs = U_f.dofmap.index_map_bs
    num_u_f = bs * index_map.size_local
    # The interface dofs of v with Dirichlet conditions (where the interface meets the cylinder) have no
    # column: their Newton update is zero, and the Jacobian's columns there are those of the identity.
    dirichlet = np.zeros(v.x.array.size, dtype=bool)
    for bc in bcs:
        dofs, _ = bc.dof_indices()
        dirichlet[dofs] = True
    owned = (interface_u_f < num_u_f) & ~dirichlet[interface_v]
    rows = bs * index_map.local_range[0] + interface_u_f[owned]
    cols = np.rint(global_v.x.array[interface_v[owned]]).astype(PETSc.IntType)
    S = PETSc.Mat().createAIJ(((num_u_f, bs * index_map.size_global), J.getSizes()[1]), nnz=(1, 1), comm=comm_)
    S.setOption(PETSc.Mat.Option.NEW_NONZERO_ALLOCATION_ERR, False)
    for row, col in zip(rows, cols, strict=True):
        S.setValue(row, col, scale)
    S.assemble()

    state = {"CS": None}

    def assemble():
        C.zeroEntries()
        dolfinx.fem.petsc.assemble_matrix(C, forms, bcs=bcs, diag=0.0)
        C.assemble()
        if state["CS"] is None:
            state["CS"] = C.matMult(S)
        else:
            C.matMult(S, result=state["CS"])
        data["CS"] = state["CS"]

    def destroy():
        for obj in (C, S, state["CS"]):
            if obj is not None:
                obj.destroy()

    data = {"C": C, "S": S, "num_v": num_v}
    return {"assemble": assemble, "data": data, "destroy": destroy, "forms": forms}


def pressure_derivative_forms(
    *,
    p,
    p_S,
    v,
    u_f,
    u_f_old,
    u_s_condensed,
    u_s_old,
    spaces,
    other_rows,
    dt,
    theta,
    dx_fluid,
    dx_solid,
    entity_maps,
    max_quadrature_degree,
):
    """The block forms of the geometric derivatives of the pressure terms of the momentum equation (times
    dt): of the fluid term with respect to u_f, as C, and of the solid term with respect to v, with the
    rows and columns of the Newton system, at the pressures p and p_S ("fluid", "solid") and at a unit
    pressure in both ("fluid_unit", "solid_unit"). The fluid forms take the rows of p and p_S from
    ``other_rows``, so only their rows of v are those of the pressure term."""
    tests = [ufl.TestFunction(space) for space in spaces]
    dv = tests[0]
    mesh = v.function_space.mesh
    gdim = mesh.geometry.dim
    Id = ufl.Identity(gdim)

    def geometry(u, u_old):
        F, F_old = Id + ufl.grad(u), Id + ufl.grad(u_old)
        return theta * ufl.det(F) * ufl.inv(F).T + (1.0 - theta) * ufl.det(F_old) * ufl.inv(F_old).T

    unit = dolfinx.fem.Constant(mesh, 1.0)
    trial_f = ufl.TrialFunction(u_f.function_space)
    trial_v = ufl.TrialFunction(v.function_space)
    result = {}
    for name, pf, ps in (("", p, p_S), ("_unit", unit, unit)):
        fluid = dt * ufl.inner(-pf * geometry(u_f, u_f_old), ufl.grad(dv)) * dx_fluid
        solid = dt * ufl.inner(-ps * geometry(u_s_condensed, u_s_old), ufl.grad(dv)) * dx_solid
        fluid = fix_quadrature_degree(fluid, max_quadrature_degree)
        solid = fix_quadrature_degree(solid, max_quadrature_degree)
        # The rows of p and p_S are those of C (``other_rows``), since dolfinx compiles no empty block
        # between the solid and the fluid submesh; only the rows of v are of the pressure term.
        result["fluid" + name] = [[dolfinx.fem.form(ufl.derivative(fluid, u_f, trial_f), entity_maps=entity_maps)]]
        result["fluid" + name] += other_rows
        solid_blocks = [[None] * 3 for _ in range(3)]
        for i in range(3):
            solid_blocks[i][i] = ufl.ZeroBaseForm((tests[i], ufl.TrialFunction(spaces[i])))
        solid_blocks[0][0] = ufl.derivative(solid, v, trial_v)
        result["solid" + name] = [
            [None if f is None else dolfinx.fem.form(f, entity_maps=entity_maps) for f in row] for row in solid_blocks
        ]
    return result


def owned_interface_rows(V, mesh, interface_facets, problem):
    """The global rows of the Newton system of the owned dofs of v on the solid-fluid interface."""
    dofs = dolfinx.fem.locate_dofs_topological(V, mesh.topology.dim - 1, interface_facets)
    bs = V.dofmap.index_map_bs
    dofs = dofs[dofs < V.dofmap.index_map.size_local]
    first = problem.A.getOwnershipRange()[0]
    return (first + bs * dofs[:, None] + np.arange(bs)).ravel().astype(PETSc.IntType)


class ExactFluidALEOperator:
    """The python context of the exact Jacobian J_0 + C E S: x -> P x + C (E(S x) - S x), where P = J_0 + C S
    is the assembled matrix ``P``, with the interface ALE terms C S, and E(S x) - S x is the extension of the
    interface values S x into the fluid by the mesh motion of ``displacements``, less those values
    themselves."""

    def __init__(self, P, fluid_ale, displacements):
        self.P = P
        self.data = fluid_ale["data"]
        self.displacements = displacements
        self.interface = self.data["S"].createVecLeft()
        self.interior = self.data["S"].createVecLeft()
        U_f = displacements.fields.U_f
        self.boundary_values = dolfinx.fem.Function(U_f)
        self.num_owned = U_f.dofmap.index_map_bs * U_f.dofmap.index_map.size_local

    def mult(self, mat, x, y):
        self.data["S"].mult(x, self.interface)
        self.boundary_values.x.array[:] = 0.0
        self.boundary_values.x.array[: self.num_owned] = self.interface.getArray(readonly=True)
        self.boundary_values.x.scatter_forward()
        extended = self.displacements.extend(self.boundary_values.x.array)
        self.interior.getArray()[:] = extended[: self.num_owned] - self.interface.getArray(readonly=True)
        self.P.mult(x, y)
        self.data["C"].multAdd(self.interior, y, y)

    def destroy(self, mat=None):
        for vec in (self.interface, self.interior):
            vec.destroy()


def attach_fluid_ale_derivative(newton) -> dict:
    """Assemble C on the whole fluid and S, with C S, after every assembly of the Jacobian of ``newton``, a
    ``xfsi_solver.fsi.newton.FSINewtonSolver``. Returns the dict of :func:`fluid_ale_derivative`, whose "data"
    also holds "v_int_rows", the global rows of the owned interface dofs of v, "functions", v, p, u_s and u_f,
    and "bcs"; with a solid pressure p_S (an incompressible solid), also "pressure_forms"
    (:func:`pressure_derivative_forms`) and p_S in "functions"."""
    f, forms, domain, displacements = newton.fields, newton.forms, newton.domain, newton.displacements
    fluid_ale = fluid_ale_derivative(
        residual_blocks=newton.residual_blocks,
        u_f=f.u_f,
        spaces=f.spaces,
        entity_maps=domain.entity_maps,
        bcs=newton.bcs,
        problem=newton.problem,
        num_v=newton.num_v,
        v=f.v,
        interface_u_f=displacements.interface_u_f,
        interface_v=displacements.interface_v,
        scale=displacements.theta * displacements.dt,
    )
    p_S = f.extra.get("p_S")
    if p_S is not None:
        fluid_ale["data"]["pressure_forms"] = pressure_derivative_forms(
            p=f.p,
            p_S=p_S,
            v=f.v,
            u_f=f.u_f,
            u_f_old=f.u_f_old,
            u_s_condensed=forms.condensed_displacement(f.v, f.v_old, f.u_s_old),
            u_s_old=f.u_s_old,
            spaces=f.spaces,
            other_rows=fluid_ale["forms"][1:],
            dt=forms.dt,
            theta=forms.theta,
            dx_fluid=domain.dx_fluid,
            dx_solid=domain.dx_solid,
            entity_maps=domain.entity_maps,
            max_quadrature_degree=newton.options.max_quadrature_degree,
        )
    functions = {"v": f.v, "p": f.p, "u_s": f.u_s, "u_f": f.u_f} | ({} if p_S is None else {"p_S": p_S})
    fluid_ale["data"].update(
        v_int_rows=owned_interface_rows(f.V, domain.mesh, domain.interface_facets, newton.problem),
        functions=functions,
        bcs=newton.bcs,
    )
    newton._add_jacobian_hook(lambda snes, assembled: fluid_ale["assemble"]())
    newton._on_destroy(fluid_ale["destroy"])
    return fluid_ale


def attach_jacobian_callback(newton, fluid_ale: dict, callback) -> None:
    """Call ``callback(snes, data)`` after every assembly of the Jacobian of ``newton``, with the "data" of
    ``fluid_ale`` (:func:`attach_fluid_ale_derivative`, attached before) and "J", the assembled matrix the
    preconditioner is built from. The callback must be collective."""
    newton._add_jacobian_hook(lambda snes, assembled: callback(snes, {**fluid_ale["data"], "J": assembled}))


def attach_exact_jacobian(newton, fluid_ale: dict) -> None:
    """Make ``newton`` solve with the exact Jacobian J_0 + theta dt C E K, applied as an operator, with the
    assembled J_0 + theta dt C K as the preconditioner matrix. Needs the interface ALE terms with their default
    quadrature degree and rows, so that this matrix holds all of theta dt C K, and ``gamma_reassemble=None``,
    since the operator is that of the current iterate."""
    o = newton.options
    if not (
        o.interface_ale
        and o.interface_ale_quadrature_degree is None
        and set(o.interface_ale_rows) == {"momentum", "mass"}
    ):
        raise ValueError("the exact Jacobian needs interface_ale=True with its default quadrature degree and rows")
    if o.gamma_reassemble is not None:
        raise ValueError("the exact Jacobian needs gamma_reassemble=None")
    contexts = []

    def factory(P):
        exact = ExactFluidALEOperator(P, fluid_ale, newton.displacements)
        operator = PETSc.Mat().createPython(P.getSizes(), exact, comm=P.getComm())
        operator.setUp()
        contexts.append((operator, exact))
        return operator

    newton._set_jacobian_operator(factory)

    def destroy():
        for operator, exact in contexts:
            operator.destroy()
            exact.destroy()

    newton._on_destroy(destroy)
