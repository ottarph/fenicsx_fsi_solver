# Copyright (C) 2025 Ottar Hellan
#
# SPDX-License-Identifier: MIT

"""Newton's method with the full Jacobian for the FSI2 benchmark, on the forms of ``FSIForms``.

The unknowns are the displacement u on the whole mesh, the velocity v, the pressure p and the Laplacian z of the
mixed biharmonic mesh motion, and the Jacobian is the exact derivative of the whole residual, the derivatives
through the mesh motion included. The momentum and mass equations are those of ``FSIForms``, as in
``fsi2_simplified``, so both solvers solve the same discrete problem and differ only in how Newton's method
gets there: this one with the full Jacobian, ``fsi2_simplified`` with an approximate Jacobian on (v, p) alone.
"""

import sys
import warnings
from functools import reduce
from timeit import default_timer as timer

import dolfinx
import dolfinx.fem.petsc
import numpy as np
import ufl
from mpi4py import MPI
from mpi4py.MPI import COMM_WORLD as comm
from petsc4py import PETSc

from xfsi_solver.fsi.forms import FSIForms
from xfsi_solver.mesh_motion import biharmonic_mixed_mesh_motion
from xfsi_solver.petsc_options.fsi2d import DEFAULT_DIRECT_SOLVER_OPTIONS
from xfsi_solver.scripts.plot_qois import plot_run_qois
from xfsi_solver.tools.checkpoint import check_start_options, load_start_state, start_time
from xfsi_solver.tools.convergence import check_converged
from xfsi_solver.tools.newton_log import NewtonLog, field_blocks
from xfsi_solver.tools.parameters import lame_lambda, solid_material_coefficients, theta_value
from xfsi_solver.tools.qoi import (
    append_qoi_row,
    assemble_force,
    drag_lift_forms,
    find_point_dof,
    init_qoi_file,
    point_value,
)
from xfsi_solver.tools.quadrature import fix_quadrature_degree, quadrature_description
from xfsi_solver.tools.submesh import all_cells
from xfsi_solver.tools.vtkhdf import VTKHDFWriter

PHYSICAL_MARKERS = {
    "solid": 1,
    "ALE_fluid": 2,
    #
    "solid_fluid_interface": 11,
    #
    "obstacle": 21,  # no-slip for fluid
    "inflow": 22,  # parabolic inflow for fluid
    "outflow": 23,  # do-nothing for fluid
    "channel_side": 24,  # no-slip for fluid
    "solid_obstacle_interface": 25,  # homogeneous Dirichlet BC for solid
}

# MUMPS LU on the whole coupled system. Its factorization needs more workspace than the default estimate.
DEFAULT_SOLVER_OPTIONS = DEFAULT_DIRECT_SOLVER_OPTIONS | {"mat_mumps_icntl_14": 80}


def solve(
    mesh_path,
    T,
    dt_val,
    output_path,
    qoi_path,
    elements={  # noqa: B006
        "U": ("P", 2, (2,)),
        "V": ("P", 2, (2,)),
        "P": ("P", 1),
        "Z": ("P", 2, (2,)),
    },
    solver_options=None,
    rho_f=1.0e3,
    nu_f=1.0e-3,
    rho_s=1.0e4,
    mu_s=5.0e5,
    nu_s=None,
    lambda_s=None,
    solid_material="stvk",
    mooney_rivlin_3=None,
    U_bar=1.0,
    H=0.41,
    absolute_theta_shift=None,
    relative_theta_shift=None,
    checkpoint_dir=None,
    checkpoint_every=None,
    output_every=None,
    restart=False,
    initial_state_dir=None,
    max_quadrature_degree=None,
    newton_log_path=None,
    predict_displacements=True,
    snes_converged_reason_on=True,
):
    """Solve the FSI2 benchmark with Newton's method and the full Jacobian on (u, v, p, z).

    The momentum and mass equations are those of ``xfsi_solver.fsi.forms.FSIForms``, theta-weighted and
    written with cof(F), as in ``fsi2_simplified``, with the momentum equation multiplied by dt. The solid stress
    is that of the unknown u, and the rows of u on the solid cells, the interface included, hold the kinematic
    relation rho_s ((u - u_old) - dt (theta v + (1 - theta) v_old)) = 0, multiplied by dt as the momentum
    equation is. The rows of u on the other fluid dofs and the rows of z hold the mixed biharmonic mesh motion of
    ``xfsi_solver.mesh_motion.biharmonic_mixed_mesh_motion``, the default mesh motion of ``fsi2_simplified``, with
    u fixed to zero on the outer fluid boundary. The fluid equations take u on the fluid cells as the mesh
    displacement, so the mesh velocity is (u - u_old) / dt.

    At a converged step u, v and p are then those of ``fsi2_simplified`` with the mixed biharmonic mesh motion,
    to within the Newton tolerances, but the Jacobian here is the exact derivative of the residual: Newton
    converges quadratically, in about three iterations per step on FSI2, against five to seven for the
    approximate Jacobian of ``fsi2_simplified``, which leaves out the derivatives through the mesh motion and is
    smaller, (v, p) alone. Every Newton iteration assembles and factorizes the whole Jacobian, by
    ``solver_options``, by default MUMPS LU (``DEFAULT_SOLVER_OPTIONS``).

    The quadrature degree of every integral of the residual is set, to the degree UFL estimates for it, capped
    at ``max_quadrature_degree`` if that is given, before the Jacobian is derived from it
    (``xfsi_solver.tools.quadrature.fix_quadrature_degree``), so that the Jacobian is integrated with the same
    quadrature as the residual and is its exact derivative, as in ``fsi2_simplified``. The drag and lift get the
    same cap. They are those at t^{n+theta}, computed with the theta averages of u and v, as in
    ``fsi2_simplified``; in the row of a start state they are those of the state.

    With ``predict_displacements=True``, the default, the initial guess of each Newton solve sets u to a
    prediction, as ``fsi2_simplified`` does: u = u_old + dt * v_old on the solid cells, the interface included,
    and the mixed biharmonic mesh motion of those interface values on the fluid, with v and p of the previous
    step. With ``predict_displacements=False``, the initial guess is the previous step as it is.

    The checkpoints and the output hold (u, v, p) as VTKHDF files, as those of ``fsi2_simplified``, so either
    solver starts from the other's checkpoints with ``initial_state_dir``. z is not checkpointed: it is linear in
    u, and the first Newton iteration of a step sets it. The other arguments are those of ``fsi2_simplified``;
    ``newton_log_path`` records the blocks u, v, p and z.

    Returns the statistics of the time steps of this run, the same on every rank: the wall time of the time loop,
    ``elapsed_time``, ``num_steps``, ``num_newton_iterations``, ``num_assemblies`` of the Jacobian (one per
    Newton iteration), and the Newton iterations of each step, ``iterations_per_step``.
    """
    check_start_options(restart, checkpoint_dir, checkpoint_every, initial_state_dir)
    theta_val = theta_value(dt_val, absolute_theta_shift, relative_theta_shift, 1.0)
    if nu_s is None and lambda_s is None:
        nu_s = 0.4
    lambda_s_val = lame_lambda(mu_s, nu_s, lambda_s)
    mooney_rivlin_3 = solid_material_coefficients(solid_material, mooney_rivlin_3, mu_s, lambda_s_val)
    if solver_options is None:
        solver_options = DEFAULT_SOLVER_OPTIONS
    if not snes_converged_reason_on:
        solver_options = {key: value for key, value in solver_options.items() if key != "snes_converged_reason"}

    # load mesh and meshtags

    with dolfinx.io.XDMFFile(comm, mesh_path, "r") as infile:
        mesh = infile.read_mesh()
        cell_tags = infile.read_meshtags(mesh, name="Cell tags")
        mesh.topology.create_connectivity(1, 2)
        facet_tags = infile.read_meshtags(mesh, name="Facet tags")

    assert (
        len(
            np.setdiff1d(
                np.union1d(cell_tags.values, facet_tags.values), [PHYSICAL_MARKERS[i] for i in PHYSICAL_MARKERS]
            )
        )
        == 0
    ), "Physical markers and cell tags do not match"

    fluid_mesh, fluid_cell_map, fluid_vertex_map, _ = dolfinx.mesh.create_submesh(
        mesh, mesh.topology.dim, cell_tags.find(PHYSICAL_MARKERS["ALE_fluid"])
    )
    fluid_mesh.topology.create_connectivity(fluid_mesh.topology.dim - 1, fluid_mesh.topology.dim)
    fluid_facet_tags = dolfinx.mesh.transfer_meshtags_to_submesh(
        facet_tags, fluid_mesh, fluid_vertex_map, fluid_cell_map
    )
    entity_maps = [fluid_cell_map]

    dx = ufl.Measure("dx", domain=mesh, subdomain_data=cell_tags)
    ds = ufl.Measure("ds", domain=mesh, subdomain_data=facet_tags)
    dx_fluid = dx(PHYSICAL_MARKERS["ALE_fluid"])
    dx_solid = dx(PHYSICAL_MARKERS["solid"])

    # The fluid side of the solid-fluid interface, for the force on the beam
    import scifem

    new_tag_fluid = 101
    interface_facets = facet_tags.find(PHYSICAL_MARKERS["solid_fluid_interface"])
    idata = scifem.compute_interface_data(cell_tags, interface_facets)
    if idata.shape[0] > 0 and cell_tags.values[idata[0, 0]] == PHYSICAL_MARKERS["ALE_fluid"]:
        fluid_entities = idata[:, :2]
    else:
        fluid_entities = idata[:, 2:]
    new_measure_fluid = ufl.Measure("ds", domain=mesh, subdomain_data=[(new_tag_fluid, fluid_entities.flatten())])
    ds_interface_fluid = new_measure_fluid(new_tag_fluid)
    total_interface_facets_found = mesh.comm.allreduce(interface_facets.size, op=MPI.SUM)
    assert total_interface_facets_found > 0, "Interface not found."

    # problem parameters

    rho_f = dolfinx.fem.Constant(mesh, rho_f)
    nu_f = dolfinx.fem.Constant(mesh, nu_f)
    rho_s = dolfinx.fem.Constant(mesh, rho_s)
    mu_s = dolfinx.fem.Constant(mesh, mu_s)
    lambda_s = dolfinx.fem.Constant(mesh, lambda_s_val)
    if mooney_rivlin_3 is not None:
        mooney_rivlin_3_constants = {name: dolfinx.fem.Constant(mesh, value) for name, value in mooney_rivlin_3.items()}
    else:
        mooney_rivlin_3_constants = None

    t0 = start_time(mesh, restart, checkpoint_dir, initial_state_dir)
    dt = dolfinx.fem.Constant(mesh, dt_val)
    theta = dolfinx.fem.Constant(mesh, theta_val)

    num_steps = round((T - t0) / dt_val)
    if output_every is not None and num_steps < output_every:
        warnings.warn(
            f"output_every ({output_every}) is larger than the total number of time "
            f"steps ({num_steps}); at most one time will be written to "
            f"{output_path!r}, which is not a usable time series in ParaView.",
            stacklevel=2,
        )

    # function spaces and functions

    U = dolfinx.fem.functionspace(mesh, elements["U"])
    V = dolfinx.fem.functionspace(mesh, elements["V"])
    P = dolfinx.fem.functionspace(fluid_mesh, elements["P"])
    Z = dolfinx.fem.functionspace(fluid_mesh, elements["Z"])
    W = ufl.MixedFunctionSpace(U, V, P, Z)

    u, v, p, z = (
        dolfinx.fem.Function(U, name="u"),
        dolfinx.fem.Function(V, name="v"),
        dolfinx.fem.Function(P, name="p"),
        dolfinx.fem.Function(Z, name="z"),
    )
    u_old, v_old = dolfinx.fem.Function(U), dolfinx.fem.Function(V)
    du, dv, dp, dz = ufl.TestFunctions(W)

    # Dirichlet conditions

    inflow_bc_func = dolfinx.fem.Function(V)
    inflow_bc_dofs = dolfinx.fem.locate_dofs_topological(
        V, mesh.geometry.dim - 1, facet_tags.find(PHYSICAL_MARKERS["inflow"])
    )
    inflow_bc = dolfinx.fem.dirichletbc(inflow_bc_func, inflow_bc_dofs)

    class InflowFunc:
        def __init__(self, t: float = 0.0):
            self.t = t

        def __call__(self, x: np.ndarray) -> np.ndarray:
            values = np.zeros((2, x.shape[1]), dtype=x.dtype)
            values[0] = 1.5 * U_bar * 4 * x[1] * (H - x[1]) / H**2
            if self.t < 2.0:
                values[0] *= 0.5 * (1.0 - np.cos(0.5 * np.pi * self.t))
            return values

    noslip_bc_func = dolfinx.fem.Function(V)
    noslip_bc_facets = reduce(
        np.union1d,
        [
            facet_tags.find(PHYSICAL_MARKERS["obstacle"]),
            facet_tags.find(PHYSICAL_MARKERS["solid_obstacle_interface"]),
            facet_tags.find(PHYSICAL_MARKERS["channel_side"]),
        ],
    )
    noslip_bc = dolfinx.fem.dirichletbc(
        noslip_bc_func, dolfinx.fem.locate_dofs_topological(V, mesh.geometry.dim - 1, noslip_bc_facets)
    )

    # The mesh displacement is zero on the outer fluid boundary.
    u_f_bc_facets = reduce(
        np.union1d,
        [
            facet_tags.find(PHYSICAL_MARKERS["inflow"]),
            facet_tags.find(PHYSICAL_MARKERS["obstacle"]),
            facet_tags.find(PHYSICAL_MARKERS["channel_side"]),
            facet_tags.find(PHYSICAL_MARKERS["outflow"]),
        ],
    )
    u_f_bc = dolfinx.fem.dirichletbc(
        dolfinx.fem.Function(U), dolfinx.fem.locate_dofs_topological(U, mesh.geometry.dim - 1, u_f_bc_facets)
    )

    # The solid is clamped to the cylinder.
    u_s_bc = dolfinx.fem.dirichletbc(
        dolfinx.fem.Function(U),
        dolfinx.fem.locate_dofs_topological(
            U, mesh.geometry.dim - 1, facet_tags.find(PHYSICAL_MARKERS["solid_obstacle_interface"])
        ),
    )

    # The rows of u at the interface dofs hold the kinematic relation of the solid, not the mesh motion, whose
    # contributions from the fluid cells are removed from them after each assembly.
    dofs_interface = dolfinx.fem.locate_dofs_topological(U, mesh.topology.dim - 1, interface_facets)
    bc_deactivate = dolfinx.fem.dirichletbc(dolfinx.fem.Constant(mesh, (0.0, 0.0)), dofs_interface, U)

    bcs = [u_f_bc, inflow_bc, noslip_bc]

    # The residual: the momentum and mass equations of FSIForms, with u as the mesh displacement on the fluid
    # cells and the solid displacement on the solid cells, and the mixed biharmonic mesh motion in the rows of u
    # on the fluid cells and of z.
    forms = FSIForms(
        dv=dv,
        dp=dp,
        dx_fluid=dx_fluid,
        dx_solid=dx_solid,
        rho_f=rho_f,
        nu_f=nu_f,
        rho_s=rho_s,
        mu_s=mu_s,
        lambda_s=lambda_s,
        dt=dt,
        theta=theta,
        solid_material=solid_material,
        mooney_rivlin_3=mooney_rivlin_3_constants,
    )
    residual = forms.build_residual(v, v_old, p, u, u_old, u_old, u_s=u)

    residual += ufl.inner(z, dz) * dx_fluid
    residual -= ufl.inner(ufl.grad(u), ufl.grad(dz)) * dx_fluid
    residual += ufl.inner(ufl.grad(z), ufl.grad(du)) * dx_fluid
    # Zero terms that give the (u, u) block on the fluid cells, and the (u, u) and (u, v) blocks on the solid
    # cells, their sparsity pattern, which the kinematic relation fills after each assembly
    zero = dolfinx.fem.Constant(mesh, 0.0)
    residual += zero * ufl.inner(u, du) * dx_fluid
    residual += zero * ufl.inner(u, du) * dx_solid
    residual += zero * ufl.inner(v, du) * dx_solid

    residual_blocked = ufl.extract_blocks(residual)
    # Set the quadrature degree in every integral before the Jacobian is derived, so that it is integrated with
    # the quadrature of the residual.
    residual_blocked = [fix_quadrature_degree(form, max_quadrature_degree) for form in residual_blocked]

    problem = dolfinx.fem.petsc.NonlinearProblem(
        residual_blocked,
        [u, v, p, z],
        bcs=bcs,
        petsc_options_prefix="fsi2_fulljacobian_",
        entity_maps=entity_maps,
        petsc_options=solver_options,
    )

    # start state, output and QoIs

    checkpoint_fields = (u, v, p)
    submeshes = [(fluid_mesh, fluid_cell_map)]
    # (t, step) are the time and number of completed steps of the current state
    t, step, checkpointer, (output_path,) = load_start_state(
        mesh,
        checkpoint_fields,
        t0=t0,
        T=T,
        dt=dt_val,
        num_steps=num_steps,
        restart=restart,
        checkpoint_dir=checkpoint_dir,
        checkpoint_every=checkpoint_every,
        initial_state_dir=initial_state_dir,
        submeshes=submeshes,
        output_paths=[output_path],
        write_vtx=output_every is not None,
        file_format="vtkhdf",
        cell_tags=cell_tags,
    )

    writers = []
    if output_every is not None:
        writers = [VTKHDFWriter(output_path, mesh, checkpoint_fields, submeshes, cell_tags)]

    # The displacement at the tip of the beam, and the drag and lift at t^{n+theta}, from the theta averages of u
    # and v, as in fsi2_simplified. u_old and v_old hold the previous step when the row of a step is written.
    spot_dof = find_point_dof(U, np.array([0.6, 0.2, 0.0], dtype=np.float64))
    drag_forms, lift_forms = drag_lift_forms(
        mesh,
        theta * u + (1.0 - theta) * u_old,
        theta * v + (1.0 - theta) * v_old,
        p,
        nu_f,
        rho_f,
        [ds(PHYSICAL_MARKERS["obstacle"]), ds_interface_fluid],
        entity_maps,
        max_quadrature_degree=max_quadrature_degree,
    )

    def write_output(t, step):
        """Write the QoI row, and every output_every steps the output, of the state at time t."""
        if output_every is not None and step % output_every == 0:
            for writer in writers:
                writer.write(t)
        u_spot = point_value(u, spot_dof)
        drag = assemble_force(drag_forms, comm)
        lift = assemble_force(lift_forms, comm)
        append_qoi_row(qoi_path, comm, t, drag, lift, u_spot)

    # The kinematic relation in the rows of u on the solid cells, the interface included, assembled after the
    # residual and the Jacobian of the problem, with the same quadrature as the rest.

    solver = problem.solver
    b_vec, (fem_residual, res_args, res_kargs) = solver.getFunction()
    J_mat, P_mat, (fem_jacobian, jac_args, jac_kargs) = solver.getJacobian()

    # Prevent possibly overwriting the sparsity pattern on zeroRows.
    problem.A.setOption(PETSc.Mat.Option.KEEP_NONZERO_PATTERN, True)

    kinematic_ufl = fix_quadrature_degree(
        rho_s * ufl.inner((u - u_old) - dt * (theta * v + (1.0 - theta) * v_old), du) * dx_solid,
        max_quadrature_degree,
    )
    kinematic = dolfinx.fem.form(kinematic_ufl)
    jac_uu = dolfinx.fem.form(ufl.derivative(kinematic_ufl, u, ufl.TrialFunction(U)))
    jac_uv = dolfinx.fem.form(ufl.derivative(kinematic_ufl, v, ufl.TrialFunction(V)))

    # Global rows of the interface u-dofs owned by this process. The owned rows of the block matrix are numbered
    # [u, v, p, z] from the start of the ownership range, and every interface row is owned by a process that
    # located it, so zeroing owned rows covers all of them.
    dofs_d, num_owned_d = bc_deactivate.dof_indices()
    off_own, _ = problem.b.getAttr("_blocks")
    rows_d = (J_mat.getOwnershipRange()[0] + off_own[0] + dofs_d[:num_owned_d]).astype(PETSc.IntType)

    def zero_block(test_space, trial_space):
        return dolfinx.fem.form(ufl.ZeroBaseForm((ufl.TestFunction(test_space), ufl.TrialFunction(trial_space))))

    res_post = [
        kinematic,
        dolfinx.fem.form(ufl.ZeroBaseForm((dv,))),
        dolfinx.fem.form(ufl.ZeroBaseForm((dp,))),
        dolfinx.fem.form(ufl.ZeroBaseForm((dz,))),
    ]
    jac_post = [
        [jac_uu, jac_uv, None, None],
        [None, zero_block(V, V), None, None],
        [None, None, zero_block(P, P), None],
        [None, None, None, zero_block(Z, Z)],
    ]
    bcs_post = [u_s_bc, *bcs]
    bcs_rows = dolfinx.fem.bcs_by_block(dolfinx.fem.extract_function_spaces(res_post), bcs_post)
    bcs_cols = dolfinx.fem.bcs_by_block(dolfinx.fem.extract_function_spaces(jac_post, 1), bcs_post)

    num_assemblies = 0

    def wrapped_jacobian(snes: PETSc.SNES, x: PETSc.Vec, J: PETSc.Mat, P: PETSc.Mat) -> None:
        nonlocal num_assemblies
        fem_jacobian(snes, x, J, P, *jac_args, **jac_kargs)
        J.zeroRows(rows_d, diag=0.0)
        dolfinx.fem.petsc.assemble_matrix(J, jac_post, bcs=bcs_post)
        J.assemble()
        num_assemblies += 1

    def wrapped_residual(snes: PETSc.SNES, x: PETSc.Vec, b: PETSc.Vec) -> None:
        fem_residual(snes, x, b, *res_args, **res_kargs)  # u, v, p, z now hold x
        dolfinx.fem.petsc.set_bc(b, [[bc_deactivate], [], [], []], alpha=0.0)  # zero the interface rows of u
        with b.localForm() as bl:
            bl.array[b.getLocalSize() :] = 0.0  # remove the ghost entries
        dolfinx.fem.petsc.assemble_vector(b, res_post)
        dolfinx.fem.petsc.apply_lifting(b, jac_post, bcs=bcs_cols, x0=x, alpha=-1.0)
        b.ghostUpdate(PETSc.InsertMode.ADD, PETSc.ScatterMode.REVERSE)
        dolfinx.fem.petsc.set_bc(b, bcs_rows, x0=x, alpha=-1.0)
        b.ghostUpdate(PETSc.InsertMode.INSERT, PETSc.ScatterMode.FORWARD)

    solver.setJacobian(wrapped_jacobian, J_mat, P_mat)
    solver.setFunction(wrapped_residual, b_vec)

    if predict_displacements:
        if elements["U"] != elements["V"]:
            raise ValueError(
                f"The prediction needs the same element for U and V, not {elements['U']} and {elements['V']}"
            )
        if elements["Z"] != elements["U"]:
            raise ValueError(
                f"The prediction needs the same element for Z and U, not {elements['Z']} and {elements['U']}"
            )
        # U and V have the same element on the same mesh, so their dofs are numbered alike, and the prediction
        # u = u_old + dt * v_old holds dof by dof on the solid cells, the interface included.
        block_size = U.dofmap.index_map_bs

        def unrolled(dofs: np.ndarray) -> np.ndarray:
            return (block_size * dofs[:, None] + np.arange(block_size)).ravel()

        solid_u = unrolled(
            dolfinx.fem.locate_dofs_topological(U, mesh.topology.dim, cell_tags.find(PHYSICAL_MARKERS["solid"]))
        )

        # The mesh motion lives on the fluid submesh: u_f with the element of u, and z itself, with zero Dirichlet
        # values on the outer fluid boundary and the solid displacement on the interface. The dofmaps of the fluid
        # cells give the dof of u at each local dof of u_f. Every dof of u_f on a rank lies in one of its fluid
        # cells, so this covers the owned and ghost dofs.
        U_f = dolfinx.fem.functionspace(fluid_mesh, elements["U"])
        u_f = dolfinx.fem.Function(U_f, name="u_f")
        u_f_mesh_bc_func = dolfinx.fem.Function(U_f)
        u_f_mesh_bc_dofs = dolfinx.fem.locate_dofs_topological(
            U_f, fluid_mesh.topology.dim - 1, dolfinx.mesh.exterior_facet_indices(fluid_mesh.topology)
        )
        u_f_mesh_bc = dolfinx.fem.dirichletbc(u_f_mesh_bc_func, u_f_mesh_bc_dofs)
        mesh_motion = biharmonic_mixed_mesh_motion(
            u_f,
            [u_f_mesh_bc],
            z=z,
            petsc_options_prefix="fsi2_fulljacobian_mesh_motion_",
            max_quadrature_degree=max_quadrature_degree,
        )

        fluid_cells = all_cells(fluid_mesh)
        fluid_parent_cells = fluid_cell_map.sub_topology_to_topology(fluid_cells, inverse=False)
        num_u_f_dofs = U_f.dofmap.index_map.size_local + U_f.dofmap.index_map.num_ghosts
        u_dof_of_u_f = np.empty(num_u_f_dofs, dtype=np.int32)
        u_dof_of_u_f[U_f.dofmap.list[fluid_cells]] = U.dofmap.list[fluid_parent_cells]
        u_of_u_f = unrolled(u_dof_of_u_f)  # the dof of u at each unrolled dof of u_f
        fluid_interface_dofs = dolfinx.fem.locate_dofs_topological(
            U_f,
            fluid_mesh.topology.dim - 1,
            fluid_facet_tags.find(PHYSICAL_MARKERS["solid_fluid_interface"]),
            remote=True,
        )
        interface_u_f = unrolled(fluid_interface_dofs)

        def predict(snes: PETSc.SNES, x: PETSc.Vec) -> None:
            """Set the initial guess x of the Newton solve to the predicted displacements, with v and p of the
            previous step. Called by SNES before the residual of the initial guess, when the functions still
            hold the previous step."""
            u.x.array[solid_u] = u_old.x.array[solid_u] + dt_val * v_old.x.array[solid_u]
            # From u_old and v_old, not u: a rank may hold an interface dof only through a fluid cell
            # (remote=True above), where the line above has not set u.
            interface_u = u_of_u_f[interface_u_f]
            u_f_mesh_bc_func.x.array[interface_u_f] = u_old.x.array[interface_u] + dt_val * v_old.x.array[interface_u]
            mesh_motion.solve()
            u.x.array[u_of_u_f] = u_f.x.array
            u.x.scatter_forward()
            dolfinx.fem.petsc.assign([u, v, p, z], x)

        solver.setInitialGuess(predict)

    init_qoi_file(qoi_path, comm, restart, t, dt_val)
    if newton_log_path is not None:
        newton_log = NewtonLog(newton_log_path, field_blocks(problem, ["u", "v", "p", "z"]), comm, restart, t, dt_val)
        solver.setMonitor(newton_log)

    if not restart:
        # The start state has no previous step: its drag and lift are those of the start state
        u_old.x.array[:] = u.x.array
        v_old.x.array[:] = v.x.array
        write_output(t, step)

    PETSc.Sys.Print()
    mesh.comm.barrier()

    first_step = step
    num_newton_iterations = 0
    iterations_per_step = []
    start = timer()
    while step < num_steps:
        t = t0 + (step + 1) * dt_val
        inflow_bc_func.interpolate(InflowFunc(t))
        inflow_bc_func.x.scatter_forward()

        u_old.x.array[:] = u.x.array
        v_old.x.array[:] = v.x.array

        PETSc.Sys.Print(f"\n{t = :.3f}")

        if newton_log_path is not None:
            newton_log.start_step(t)
        problem.solve()
        num_newton_iterations += solver.getIterationNumber()
        iterations_per_step.append(solver.getIterationNumber())
        check_converged(problem, f"t = {t:.4f}", writers=writers)
        sys.stdout.flush()

        step += 1
        write_output(t, step)

        if checkpoint_every is not None and step % checkpoint_every == 0:
            checkpointer.write(checkpoint_fields, t, step, dt_val, t0)

    end = timer()
    if comm.rank == 0:
        initial_guess_description = (
            "the previous step, with u predicted from dt * v_old on the solid and the mesh motion on the fluid"
            if predict_displacements
            else "the previous step"
        )
        print(f"\n{comm.size = }")
        print(f"Elapsed time: {end - start:.3f} s")
        print(f"Time per step: {(end - start) / max(step - first_step, 1):.3f} s")
        print(
            "\nSolver setup:\n"
            f"  Quadrature degree: {quadrature_description(max_quadrature_degree)}, the Jacobian with that of the"
            " residual\n"
            "  Newton system: (u, v, p, z), the full Jacobian, assembled in every iteration\n"
            f"  Linear solve: {solver_options.get('pc_factor_mat_solver_type', '')} {solver_options.get('pc_type')}\n"
            f"  Initial guess: {initial_guess_description}\n"
            f"  Jacobian assemblies: {num_assemblies} in {num_newton_iterations} Newton iterations over "
            f"{step - first_step} time steps\n"
        )

    for writer in writers:
        writer.close()

    # Destroying the MUMPS factorization is collective, so destroy it on all ranks here instead of leaving it to
    # garbage collection, which can run at different points on different ranks.
    solver.destroy()
    if predict_displacements:
        mesh_motion.destroy()

    return {
        "elapsed_time": end - start,
        "num_steps": step - first_step,
        "num_newton_iterations": num_newton_iterations,
        "num_assemblies": num_assemblies,
        "iterations_per_step": iterations_per_step,
    }


def main():
    import argparse

    parser = argparse.ArgumentParser()
    parser.add_argument("--restart", action="store_true", help="continue from the latest checkpoint")
    parser.add_argument("--initial-state-dir", help="start from the latest checkpoint of another run in this directory")
    args = parser.parse_args()

    mesh_path = "data/meshes/fsi2/mesh_sec.xdmf"
    run_name = "fsi2_fulljacobian"
    dt_val = 0.0025
    T = 16.0 + 200 * dt_val
    max_quadrature_degree = 5  # Default None, no cap. As in fsi2_simplified.
    solve(
        mesh_path=mesh_path,
        T=T,
        dt_val=dt_val,
        output_path=f"output/pv/{run_name}.vtkhdf",
        qoi_path=f"output/qoi/{run_name}.txt",
        newton_log_path=f"output/qoi/{run_name}_newton.txt",
        checkpoint_dir=f"output/checkpoints/{run_name}",
        checkpoint_every=400,
        max_quadrature_degree=max_quadrature_degree,
        restart=args.restart,
        initial_state_dir=args.initial_state_dir,
    )

    if MPI.COMM_WORLD.rank == 0:
        plot_run_qois(f"output/qoi/{run_name}.txt", T)


if __name__ == "__main__":
    main()
