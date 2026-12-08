# Copyright (C) 2025 Ottar Hellan
#
# SPDX-License-Identifier: MIT

"""The FSI2 benchmark with Newton's method on the velocity and pressure only, on the shared FSI core of
``xfsi_solver.fsi``, with the set-up of ``xfsi_solver.benchmarks.channel``."""

from mpi4py import MPI

from xfsi_solver.benchmarks import channel
from xfsi_solver.fsi.displacement import DisplacementUpdate
from xfsi_solver.fsi.fields import FSIFields
from xfsi_solver.fsi.forms import FSIForms, MooneyRivlin3, NavierStokes, StVenantKirchhoff
from xfsi_solver.fsi.newton import FSINewtonSolver, NewtonOptions
from xfsi_solver.fsi.time_loop import RunOptions, run_time_loop
from xfsi_solver.mesh_motion import biharmonic_mixed_mesh_motion
from xfsi_solver.petsc_options.fsi2d import (
    DEFAULT_DIRECT_SOLVER_OPTIONS,
    MUMPS_ON_SOLID,
)
from xfsi_solver.scripts.plot_qois import FSI2_DET_F_QOI_LABELS, plot_run_qois
from xfsi_solver.tools.parameters import lame_lambda, solid_material_coefficients, theta_value

PHYSICAL_MARKERS = channel.PHYSICAL_MARKERS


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
    },
    solver_options=None,
    mesh_motion_type=None,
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
    snapshot_dir=None,
    snapshot_times=(),
    gamma_reassemble=0.05,
    max_quadrature_degree=None,
    mesh_motion_options=None,
    requires_v_sub_IS=False,
    newton_log_path=None,
    snes_atol_momentum=None,
    snes_atol_mass=None,
    predict_displacements=True,
    skip_dirichlet_lifting=True,
    snes_converged_reason_on=True,
    interface_ale=False,
    interface_ale_quadrature_degree=None,
    interface_ale_rows=("momentum", "mass"),
    interface_pressure_traction_jacobian=False,
    interface_pressure_traction_quadrature_degree=None,
):
    """Solve the FSI2 benchmark with Newton's method on the velocity and pressure only.

    The solid stress is written in terms of v through the kinematic relation, as in
    fsi2_biharmonic_mixed, and the Jacobian is that of the momentum and continuity equations with
    respect to (v, p), solved as ``solver_options`` sets: by default ``DEFAULT_DIRECT_SOLVER_OPTIONS``,
    MUMPS LU, or by FGMRES on a nest Jacobian, preconditioned by the block upper triangular Schur
    complement factor, with one BoomerAMG V-cycle on the selfp approximation of the Schur complement
    and, for the velocity block,

    - with ``DEFAULT_ITERATIVE_SOLVER_OPTIONS``, one GAMG V-cycle (rigid body modes as near-nullspace);
    - with ``MUMPS_ON_SOLID`` and ``requires_v_sub_IS=True``, a multiplicative fieldsplit into the
      velocity dofs on solid cells (with the interface), solved by MUMPS LU, and the fluid dofs, by one
      GAMG V-cycle (translations as near-nullspace) with two under-relaxed SOR steps per level. The
      solid rows are dominated by the solid stiffness, where GAMG's SOR smoothing, Jacobi between
      ranks, depends on the partition; the exact solve does not.

    ``requires_v_sub_IS=True`` builds the index sets of the inner split, and leaves the rigid body
    modes off the velocity block; it is needed with, and only with, a fieldsplit of the velocity block.

    The displacements are not unknowns of the Newton system: after each linear solve, a post-solve hook
    of the KSP updates v to the next iterate and sets the displacements from the kinematic relation,
    node by node: the solid displacement u_s = u_s_old + dt * (theta * v + (1 - theta) * v_old), and the
    same at the interface dofs of the fluid displacement u_f, which the mesh motion
    ``mesh_motion_type``, one of the functions of ``xfsi_solver.mesh_motion``, by default
    ``biharmonic_mixed_mesh_motion``, extends into the fluid, before SNES evaluates the residual there.
    The interface values come from v on the fluid cells, so no values pass between the meshes. By
    default, the mesh motion does not couple the x and y components, which have the same matrix, so only
    the x component is factorized, by MUMPS once for the whole run, and both components are solved with
    that factorization at once, by one MatMatSolve. ``mesh_motion_options``, the PETSc options of its
    KSP, replace that default. ``mesh_motion_type`` may also be a ``functools.partial`` of
    ``stiffened_harmonic_mesh_motion``, a nonlinear mesh motion, which is solved in every update from the
    current u_f, to convergence or by one Newton step as ``mesh_motion_options`` set, and can log its solves.

    With ``predict_displacements=True``, the default, the displacements are also set before each Newton
    solve, by an initial-guess hook of the SNES, as after a linear solve but from the velocity of the
    previous step: u_s = u_s_old + dt * v_old, the same on the interface for u_f, and its mesh motion.
    With ``predict_displacements=False``, the initial guess is the state of the previous step as it is,
    where u_f is still the fluid displacement of that step, so the mesh velocity (u_f - u_f_old) / dt in
    the residual of the initial guess vanishes, and the first Newton step, whose Jacobian has no
    derivative through the mesh motion, is followed by a mesh update by the displacement of a whole time
    step. On mesh_sec, with the beam oscillating, the prediction cuts the first-iteration contraction
    from 0.16 to 3e-3, and the time per step by 11% with the default Jacobian reuse and by 27% without
    (32bd021:notes/newton-convergence/report.md). With ``predict_displacements=False``, the mixed biharmonic
    mesh motion and exact solves, the iterates are those of fsi2_biharmonic_mixed.

    The solid is the St. Venant-Kirchhoff material with the Lame parameters ``mu_s`` and ``lambda_s`` (or ``nu_s``)
    by default, ``solid_material="stvk"``. With ``solid_material="mooney_rivlin_3"`` it is the compressible
    three-term Mooney-Rivlin material of ``xfsi_solver.fsi.materials.Solid.MR3_piola``, in plane strain, with the
    coefficients ``mooney_rivlin_3``, a dict of ``"C10"``, ``"C01"`` and ``"C11"`` in Pa and optionally ``"D1"`` in
    1/Pa, such as ``xfsi_solver.fsi.materials.MR3_FSI2_MATCHED``. The Cij set the shear response, with initial shear
    modulus 2 (C10 + C01); without ``"D1"``, the bulk modulus K = 2 / D1 is that of the SVK parameters, lambda_s + 2
    mu_s / 3 (``xfsi_solver.tools.parameters.mooney_rivlin_3_coefficients``). The material has no further unknowns:
    its stress is condensed in v as that of the SVK solid. The smallest and largest J = det(F) of the solid and of
    the fluid mesh are measured at every QoI row, at the points of a lattice of degree 4 on each cell, and written
    as the four columns after the tip displacement (``DET_F_QOI_HEADER``). A J <= 0 in the solid or on the fluid
    mesh, with either material, raises ``RuntimeError`` after its row is written. The drag and lift are those at
    t^{n+theta} = t - (1 - theta) dt, half a step before the time of their row for theta near 1/2: the pressure of a
    step is that of t^{n+theta}, and they are computed with the theta averages of v and u_f (see
    ``xfsi_solver.tools.qoi.drag_lift_forms``), which makes them second order in time; from v and u_f of t^{n+1}
    they would be first order. In the row of a start state they are those of the state. The Mooney-Rivlin energy is
    not polynomial in u, and on the second-order FSI2 meshes UFL estimates degree 26 for its residual (14 for SVK),
    so give ``max_quadrature_degree``: on FSI2 over t in [16, 17], a cap of 5 changed the tip displacement, drag and
    lift by less than 3e-5 of their amplitudes against a cap of 8 or none, at 0.25 s per step against 0.45 s
    uncapped on 4 ranks.

    The output, the restart checkpoints and the snapshots are VTKHDF files of the same layout
    (``xfsi_solver.tools.vtkhdf``), each of which opens in ParaView: u, v and p at the nodes of the
    mesh, with the cell tags and the owning rank of each cell. p, on the fluid submesh, is 0 on the
    solid cells, so in ParaView its values there blend from the interface value to 0 across the
    solid cells at the interface; a Threshold on ``cell_tags`` shows the fluid alone. With
    ``output_every``, the state is written to ``output_path`` every ``output_every`` steps; a restart
    writes a new file, ``output_path`` renamed by ``xfsi_solver.tools.checkpoint.restart_output_path``,
    so the output before it is kept.

    Checkpoints store the displacement as one function u on the parent mesh, with v and p, as the
    other FSI2 solvers do, so runs can restart from or start from each other's states: the
    checkpoints of the other solvers, and those of this solver before it wrote VTKHDF, are io4dolfinx
    ``.bp`` files, which are read as well. They hold no field of the mesh motion, which each solve
    computes again, so a run can also start from the state of a run with another mesh motion.

    With ``snapshot_dir``, the state at the time steps closest to the times ``snapshot_times`` is
    also kept, each in a checkpoint directory ``snapshot_dir/t<t:.4f>`` of its own, from which a run
    starts with ``initial_state_dir``, by ``xfsi_solver.tools.checkpoint.SnapshotWriter``: a time
    after ``T`` raises ``ValueError``, and a new run removes the snapshots of an earlier run in
    ``snapshot_dir``, while a restart keeps those up to the step it resumes from.

    If ``max_quadrature_degree`` is given, the quadrature degree of the residual and of the drag and
    lift is capped at it: integrals for which UFL estimates a higher degree are integrated inexactly
    at that degree, and the others keep their estimate. With the default None, every integral of the
    residual keeps the degree UFL estimates for it. The Jacobian, and the interface ALE terms, are
    integrated with the quadrature of the residual, so that they are its exact derivatives (by
    ``xfsi_solver.tools.quadrature.fix_quadrature_degree``); UFL alone would estimate higher degrees
    for most of them. The other arguments are those of
    ``fsi2_biharmonic_mixed.solve``, where ``newton_log_path`` has the blocks v and p.

    With ``snes_atol_momentum`` and ``snes_atol_mass`` both given, the Newton test is that of
    ``xfsi_solver.tools.block_convergence.BlockConvergence`` instead of PETSc's, which compares the norm of the
    whole residual with ``snes_atol``: the residual of the momentum equation (v) and the residuals of the mass
    equations (p) are each held to their own absolute tolerance, since they are in different units. ``snes_rtol``
    and ``snes_max_it`` still apply. With both None, the default, PETSc's test is used.

    Returns the statistics of the time steps of this run of ``xfsi_solver.fsi.time_loop.run_time_loop``: the
    wall time of the time loop, ``elapsed_time``, ``num_steps``, ``num_newton_iterations``,
    ``num_linear_iterations``, ``num_assemblies`` of the Jacobian, the Newton iterations, Jacobian assemblies,
    linear iterations and wall time of each step, ``iterations_per_step``, ``assemblies_per_step``,
    ``linear_iterations_per_step`` and ``step_times``, and the (minimum, maximum) of J of each step in the
    solid, ``J_solid_per_step``, and on the fluid mesh, ``J_fluid_per_step``. The counts and J are the same
    on every rank; the wall times are those of each rank.

    With ``skip_dirichlet_lifting=True``, the residual is assembled without lifting the Dirichlet
    conditions of v, and every Newton iterate holds their values exactly, by
    ``xfsi_solver.tools.skip_dirichlet_lifting.skip_dirichlet_lifting``: the values are set in the
    initial guess, before the displacement prediction, and the Newton update is held at zero on the
    Dirichlet dofs, in the post-solve hook before v is updated with it. dolfinx's residual lifts every
    condition, J (g - x), which is zero where x = g but runs the Jacobian kernels on every cell with a
    Dirichlet dof, in every residual evaluation. The converged solution is the same; the iterates differ
    from those of the default, False, in the first Newton step of a time step, which starts here from the
    new inflow values, and agree to the Newton tolerance.

    With ``snes_converged_reason_on=False``, the SNES does not print why each Newton solve stopped.
    Printing it makes PETSc keep a stdout viewer for the communicator of the mesh, in a table of
    fixed size, until PetscFinalize, so a process that creates a few hundred meshes, such as the
    test suite, which turns it off in tests/conftest.py, overflows the table and crashes.

    With ``interface_ale=True``, the Jacobian also holds the derivatives of the momentum and mass
    equations with respect to the interface displacement, through the interface dofs of u_f, which the
    kinematic relation sets to u_f_old + dt * (theta * v + (1 - theta) * v_old): theta * dt * C K, with
    C the derivative of the residual with respect to u_f and K the map from v to the interface dofs of
    u_f, at the same nodes. The derivatives through the interior of the fluid mesh, which the mesh
    motion moves with the interface, are still left out. The added entries couple dofs that share a
    cell, so they fit the pattern of the Jacobian. They are added to the blocks of a nest Jacobian, so
    with ``interface_ale`` the Jacobian is a nest matrix with any ``solver_options``; a direct solver
    such as MUMPS LU factorizes the nest as it is. Each assembly of the Jacobian then also assembles C,
    on the fluid cells with a dof on the interface only, since only these fill the columns of C that K
    takes. With ``interface_ale_quadrature_degree``, C is integrated with that quadrature degree instead
    of that of the residual, which makes it an approximation of the derivative, cheaper to assemble at a
    low degree.
    ``interface_ale_rows`` selects the rows that get the terms: ``"momentum"``, those of the (v, v) block,
    and ``"mass"``, those of the (p, v) block, by default both. On FSI2 the momentum rows gave nearly all of
    their effect on Newton's convergence.

    With ``interface_pressure_traction_jacobian=True``, the Jacobian also holds the derivative of the fluid
    pressure's force on the interface with respect to the interface's motion, through the geometric factor
    cof(F) N of the traction, by ``xfsi_solver.tools.interface_pressure_traction``: the form the Jacobian is
    derived from gets dt * theta * (-p) (cof(F(u_interface)) - cof(F(u_f))) N . dv on the fluid side of the
    interface, with u_interface = u_f_old + dt * (theta * v + (1 - theta) * v_old). This is zero, since u_f
    holds that value on the interface, but its derivative with respect to v is not. The residual is
    unchanged, so the solution is that of J_0. It is a lighter alternative to ``interface_ale``: with a mean
    fluid pressure on FSI2, it kept Newton's convergence close to that at zero pressure, where J_0 alone
    slows down and stalls, at the cost of one integral over the interface facets, with any
    ``solver_options`` and matrix type. The interface ALE terms already hold this derivative, so the two do
    not go together. With ``interface_pressure_traction_quadrature_degree``, the terms are integrated with
    that quadrature degree instead of the degree UFL estimates for them, capped at
    ``max_quadrature_degree``, which makes their derivative an approximation, cheaper to assemble at a low
    degree.
    """
    # The options are checked before the mesh is read.
    run = RunOptions(
        T=T,
        dt=dt_val,
        output_path=output_path,
        qoi_path=qoi_path,
        output_every=output_every,
        checkpoint_dir=checkpoint_dir,
        checkpoint_every=checkpoint_every,
        restart=restart,
        initial_state_dir=initial_state_dir,
        snapshot_dir=snapshot_dir,
        snapshot_times=tuple(snapshot_times),
    )
    newton_options = NewtonOptions(
        gamma_reassemble=gamma_reassemble,
        max_quadrature_degree=max_quadrature_degree,
        velocity_split="solid_fluid" if requires_v_sub_IS else None,
        predict_displacements=predict_displacements,
        skip_dirichlet_lifting=skip_dirichlet_lifting,
        snes_atol_momentum=snes_atol_momentum,
        snes_atol_mass=snes_atol_mass,
        snes_converged_reason_on=snes_converged_reason_on,
        interface_ale=interface_ale,
        interface_ale_quadrature_degree=interface_ale_quadrature_degree,
        interface_ale_rows=interface_ale_rows,
        interface_pressure_traction_jacobian=interface_pressure_traction_jacobian,
        interface_pressure_traction_quadrature_degree=interface_pressure_traction_quadrature_degree,
        newton_log_path=newton_log_path,
    )
    theta_val = theta_value(dt_val, absolute_theta_shift, relative_theta_shift, 1.0)
    if nu_s is None and lambda_s is None:
        nu_s = 0.4
    lambda_s_val = lame_lambda(mu_s, nu_s, lambda_s)
    coefficients = solid_material_coefficients(solid_material, mooney_rivlin_3, mu_s, lambda_s_val)
    if coefficients is not None:
        solid = MooneyRivlin3.from_coefficients(rho_s, coefficients)
    else:
        solid = StVenantKirchhoff(rho=rho_s, mu=mu_s, lambda_=lambda_s_val)
    if solver_options is None:
        solver_options = DEFAULT_DIRECT_SOLVER_OPTIONS
    if mesh_motion_type is None:
        mesh_motion_type = biharmonic_mixed_mesh_motion

    domain = channel.read_domain(mesh_path)
    forms = FSIForms(domain.mesh, fluid=NavierStokes(rho=rho_f, nu=nu_f), solid=solid, dt=dt_val, theta=theta_val)
    fields = FSIFields.create(domain, elements, forms.unknowns)
    velocity_bcs = channel.VelocityBCs(domain, fields.V, channel.FSI2Inflow(U_bar, H))
    displacements = DisplacementUpdate(
        domain,
        fields,
        channel.solid_bcs(domain, fields.U_s),
        theta_val,
        dt_val,
        mesh_motion_type=mesh_motion_type,
        mesh_motion_options=mesh_motion_options,
    )
    newton = FSINewtonSolver(
        domain,
        fields,
        forms,
        forms.build_residual(fields, domain),
        velocity_bcs.bcs,
        displacements,
        solver_options,
        newton_options,
    )
    qois = channel.ChannelQoIs(domain, fields, forms, channel.FSI2_POINT, max_quadrature_degree)

    def before_step(t):
        velocity_bcs.update(t)
        displacements.start_step(t)

    return run_time_loop(domain, fields, forms, displacements, newton, qois, run, before_step=before_step)


def main():
    import argparse

    parser = argparse.ArgumentParser()
    parser.add_argument("--restart", action="store_true", help="continue from the latest checkpoint")
    parser.add_argument("--initial-state-dir", help="start from the latest checkpoint of another run in this directory")
    parser.add_argument(
        "--snapshot-times", type=float, nargs="*", default=[], help="keep the state at the steps closest to these times"
    )
    args = parser.parse_args()

    mesh_path = "data/meshes/fsi2/mesh_sec.xdmf"
    run_name = "fsi2_simplified"
    dt_val = 0.0025
    T = 16.0 + 200 * dt_val
    output_path = f"output/pv/{run_name}.vtkhdf"
    qoi_path = f"output/qoi/{run_name}.txt"
    newton_log_path = f"output/qoi/{run_name}_newton.txt"
    checkpoint_dir = f"output/checkpoints/{run_name}"
    # Only with --snapshot-times, since a new run clears the snapshots of an earlier one; a restart
    # needs the same times again to write the snapshots after its checkpoint
    snapshot_times = args.snapshot_times
    snapshot_dir = f"output/snapshots/{run_name}" if snapshot_times else None
    checkpoint_every = 400
    output_every = None
    gamma_reassemble = 0.05  # Default 0.05.
    max_quadrature_degree = 5  # Default None, no cap. 6 gives the same QoIs, 20% faster.
    interface_ale = True  # Jacobian blocks of dv, dp rows wrt. u_f applied on the interface dofs
    interface_ale_quadrature_degree = 2  # Fast, but accurate enough for robustness
    interface_ale_rows = ("momentum",)
    # A lighter alternative to interface_ale, for the pressure robustness only; not with interface_ale
    interface_pressure_traction_jacobian = False
    interface_pressure_traction_quadrature_degree = None  # Default None, the estimate, capped
    solver_options = DEFAULT_DIRECT_SOLVER_OPTIONS
    # solver_options = DEFAULT_ITERATIVE_SOLVER_OPTIONS
    requires_v_sub_IS = False
    solver_options = MUMPS_ON_SOLID
    # solver_options = MUMPS_ON_SOLID | {"ksp_converged_reason_view_cancel": None}
    requires_v_sub_IS = True
    initial_state_dir = args.initial_state_dir
    restart = args.restart
    # restart = True

    # opts = PETSc.Options()
    # opts["solver_snes_monitor"] = None
    # opts["solver_ksp_converged_reason"] = None
    # opts["solver_ksp_monitor"] = None
    solve(
        mesh_path=mesh_path,
        T=T,
        dt_val=dt_val,
        output_path=output_path,
        qoi_path=qoi_path,
        newton_log_path=newton_log_path,
        checkpoint_dir=checkpoint_dir,
        checkpoint_every=checkpoint_every,
        snapshot_dir=snapshot_dir,
        snapshot_times=snapshot_times,
        output_every=output_every,
        gamma_reassemble=gamma_reassemble,  # Default 0.05.
        max_quadrature_degree=max_quadrature_degree,  # Default None, no cap. 6 gives the same QoIs, 20% faster.
        interface_ale=interface_ale,
        interface_ale_quadrature_degree=interface_ale_quadrature_degree,
        interface_ale_rows=interface_ale_rows,
        interface_pressure_traction_jacobian=interface_pressure_traction_jacobian,
        interface_pressure_traction_quadrature_degree=interface_pressure_traction_quadrature_degree,
        solver_options=solver_options,
        requires_v_sub_IS=requires_v_sub_IS,
        restart=restart,
        initial_state_dir=initial_state_dir,
    )
    # opts.view()

    if MPI.COMM_WORLD.rank == 0:
        plot_run_qois(qoi_path, T, qoi_labels=FSI2_DET_F_QOI_LABELS)


if __name__ == "__main__":
    main()
