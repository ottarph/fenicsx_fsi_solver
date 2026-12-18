# Copyright (C) 2026 Ottar Hellan
#
# SPDX-License-Identifier: MIT

"""The 3d FSI benchmark of Failer & Richter with Newton's method on the velocity and pressure only, on the shared
FSI core of ``xfsi_solver.fsi``, with the set-up of ``xfsi_solver.benchmarks.channel``."""

from mpi4py import MPI

from xfsi_solver.benchmarks import channel
from xfsi_solver.fsi.displacement import DisplacementUpdate
from xfsi_solver.fsi.fields import FSIFields
from xfsi_solver.fsi.forms import FSIForms, MooneyRivlin3, NavierStokes, StVenantKirchhoff
from xfsi_solver.fsi.newton import FSINewtonSolver, NewtonOptions
from xfsi_solver.fsi.time_loop import RunOptions, run_time_loop
from xfsi_solver.mesh_motion import biharmonic_c0ip_mesh_motion, default_mesh_motion_solver_options
from xfsi_solver.petsc_options.fsi3d import (
    DEFAULT_ITERATIVE_SOLVER_OPTIONS,
    MUMPS_ON_SOLID,
)
from xfsi_solver.scripts.plot_qois import DET_F_QOI_LABELS_3D, plot_run_qois
from xfsi_solver.tools.parameters import lame_lambda, solid_material_coefficients, theta_value

PHYSICAL_MARKERS = channel.PHYSICAL_MARKERS


def solve(
    mesh_path,
    T,
    dt_val,
    output_path,
    qoi_path,
    elements={  # noqa: B006
        "U": ("P", 2, (3,)),
        "V": ("P", 2, (3,)),
        "P": ("P", 1),
    },
    solver_options=None,
    mesh_motion_type=None,
    rho_f=1.0e3,
    nu_f=1.0e-3,
    rho_s=1.0e3,
    mu_s=2.0e6,
    nu_s=None,
    lambda_s=None,
    solid_material="stvk",
    mooney_rivlin_3=None,
    U_bar=1.75,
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
    gamma_reassemble=0.1,
    max_quadrature_degree=8,
    mesh_motion_options=None,
    mesh_motion_max_quadrature_degree=8,
    det_F_lattice_degree=4,
    requires_v_sub_IS=False,
    predict_displacements=True,
    skip_dirichlet_lifting=True,
    newton_log_path=None,
    snes_atol_momentum=None,
    snes_atol_mass=None,
    snes_converged_reason_on=True,
    interface_ale=False,
    interface_ale_quadrature_degree=None,
    interface_ale_rows=("momentum", "mass"),
    interface_pressure_traction_jacobian=False,
    interface_pressure_traction_quadrature_degree=None,
):
    """Solve the 3d FSI benchmark of Failer & Richter (J. Sci. Comput. 82:28, 2020, Sect. 5.1.2), an
    elastic beam attached to a cylinder in a channel of square cross section, with Newton's method on
    the velocity and pressure only.

    This is the 3d version of fsi2_simplified.py, with the benchmark set-up of threeDfsi_c0ip.py: the
    physical constants, by default those of the 3d configuration in Table 1 of Failer & Richter (with
    neither ``nu_s`` nor ``lambda_s`` given, ``lambda_s = 8.0e6``), the bi-parabolic inflow with mean
    ``U_bar``, ramped up over 0 <= t < 1, and the QoIs: the drag and the lift on the cylinder and the
    beam, and the displacement of the point B = (0.9, 0.2, 0.3) on the back face of the beam.

    The solid stress is written in terms of v through the kinematic relation, and the Jacobian is that
    of the momentum and continuity equations with respect to (v, p), solved as ``solver_options`` sets:
    with ``DEFAULT_DIRECT_SOLVER_OPTIONS``, by MUMPS LU, or by FGMRES on a nest Jacobian, preconditioned
    by the block upper triangular Schur complement factor, with one BoomerAMG V-cycle (strong threshold
    0.5, as hypre recommends in 3d) on the selfp approximation of the Schur complement and, for the
    velocity block,

    - by default, with ``DEFAULT_ITERATIVE_SOLVER_OPTIONS``, as in the K_c options of threeDfsi_c0ip, one
      GAMG V-cycle (rigid body modes as near-nullspace, three under-relaxed SOR steps per level);
    - with ``MUMPS_ON_SOLID`` and ``requires_v_sub_IS=True``, a multiplicative fieldsplit into the
      velocity dofs on solid cells (with the interface), solved by MUMPS LU, and the fluid dofs, by
      block Jacobi with ILU(0) on each rank. The solid rows are dominated by the solid stiffness, where
      GAMG's SOR smoothing, Jacobi between ranks, depends on the partition; the exact solve does not.
      The fluid rows are dominated by the mass, which needs no coarse grid.

    ``requires_v_sub_IS=True`` builds the index sets of the inner split, and leaves the rigid body modes
    off the velocity block; it is needed with, and only with, a fieldsplit of the velocity block.

    The displacements are not unknowns of the Newton system: after each linear solve, a post-solve hook
    of the KSP updates v to the next iterate and sets the displacements from the kinematic relation,
    node by node: the solid displacement u_s = u_s_old + dt * (theta * v + (1 - theta) * v_old), and the
    same at the interface dofs of the fluid displacement u_f, which the mesh motion
    ``mesh_motion_type``, one of the functions of ``xfsi_solver.mesh_motion``, by default
    ``biharmonic_c0ip_mesh_motion``, the mesh motion of threeDfsi_c0ip, extends into the fluid, before
    SNES evaluates the residual there. The interface values come from v on the fluid cells, so no values
    pass between the meshes. The mesh motion does not couple the x, y and z components, which have the
    same matrix, so only the x component is factorized, by MUMPS once for the whole run, and the three
    components are solved with that factorization at once, by one MatMatSolve: by Cholesky for the
    symmetric positive definite C0IP matrix, as in threeDfsi_c0ip, and by LU for the other mesh motions.
    ``mesh_motion_options``, the PETSc options of its KSP, replace that default. The quadrature degree
    of the mesh motion forms is capped at ``mesh_motion_max_quadrature_degree``, by default 8, as
    threeDfsi_c0ip caps its C0IP forms: UFL estimates degree 12 on the facets for P2 on the P2
    tetrahedral mesh, and the mesh motion residual is assembled in every Newton iteration. This cap is
    required too, and None raises ``ValueError``.

    As in fsi2_simplified, with ``predict_displacements=True``, the default, the displacements are also
    set before each Newton solve, by an initial-guess hook of the SNES, as after a linear solve but from
    the velocity of the previous step: u_s = u_s_old + dt * v_old, the same on the interface for u_f,
    and its mesh motion. Without it, u_f in the initial guess is still the fluid displacement of the
    previous step, so the mesh velocity (u_f - u_f_old) / dt in its residual vanishes, and the first
    Newton step, whose Jacobian has no derivative through the mesh motion, is followed by a mesh update
    by the displacement of a whole time step. In fsi2_simplified on mesh_sec, the prediction cut the
    first-iteration contraction from 0.16 to 3e-3, and the time per step by 11% with the default
    Jacobian reuse and by 27% without (32bd021:notes/newton-convergence/report.md).

    The Jacobian is reassembled when the residual norm decreased by less than a factor
    ``gamma_reassemble`` in the last Newton iteration, and otherwise reused, also across time steps;
    with ``gamma_reassemble=None``, it is reassembled in every Newton iteration.

    With ``newton_log_path``, every Newton iterate is recorded in that file by
    ``xfsi_solver.tools.newton_log.NewtonLog``, with the norms on the blocks v and p, as in
    fsi2_simplified.

    The output, the restart checkpoints and the snapshots are VTKHDF files of the same layout
    (``xfsi_solver.tools.vtkhdf``), each of which opens in ParaView: u, v and p at the nodes of the
    mesh, with the cell tags and the owning rank of each cell. p, on the fluid submesh, is 0 on the
    solid cells, so in ParaView its values there blend from the interface value to 0 across the
    solid cells at the interface; a Threshold on ``cell_tags`` shows the fluid alone. With
    ``output_every``, the state is written to ``output_path`` every ``output_every`` steps; a restart
    writes a new file, ``output_path`` renamed by ``xfsi_solver.tools.checkpoint.restart_output_path``,
    so the output before it is kept.

    Checkpoints store the displacement as one function u on the parent mesh, with v and p, as the 3d
    solvers do, so runs can restart from or start from each other's states: the checkpoints of the
    other 3d solvers, and those of this solver before it wrote VTKHDF, are io4dolfinx ``.bp`` files,
    which are read as well. They hold no field of the mesh motion, which each solve computes again, so
    a run can also start from the state of a run with another mesh motion.

    With ``snapshot_dir``, the state at the time steps closest to the times ``snapshot_times`` is
    also kept, each in a checkpoint directory ``snapshot_dir/t<t:.4f>`` of its own, from which a run
    starts with ``initial_state_dir``, by ``xfsi_solver.tools.checkpoint.SnapshotWriter``: a time
    after ``T`` raises ``ValueError``, and a new run removes the snapshots of an earlier run in
    ``snapshot_dir``, while a restart keeps those up to the step it resumes from.

    The quadrature degree of the residual and of the drag and lift is capped at
    ``max_quadrature_degree``, by default 8, as in threeDfsi_c0ip: integrals for which UFL estimates a
    higher degree are integrated inexactly at that degree, and the others keep their estimate. The cap
    is required, and ``max_quadrature_degree=None`` raises ``ValueError``. The Jacobian, and the
    interface ALE terms, are integrated with the quadrature of the residual, so that they are its exact
    derivatives (by ``xfsi_solver.tools.quadrature.fix_quadrature_degree``); UFL alone would estimate
    higher degrees for some of them. The other arguments are those of ``threeDfsi_c0ip.solve``.

    The solid is the St. Venant-Kirchhoff material with the Lame parameters ``mu_s`` and ``lambda_s`` (or ``nu_s``)
    by default, ``solid_material="stvk"``. With ``solid_material="mooney_rivlin_3"`` it is the compressible
    three-term Mooney-Rivlin material of ``xfsi_solver.fsi.materials.Solid.MR3_piola``, with the coefficients
    ``mooney_rivlin_3``, a dict of ``"C10"``, ``"C01"`` and ``"C11"`` in Pa and optionally ``"D1"`` in 1/Pa. The Cij
    set the shear response, with initial shear modulus 2 (C10 + C01); without ``"D1"``, the bulk modulus K = 2 / D1
    is that of the SVK parameters, lambda_s + 2 mu_s / 3
    (``xfsi_solver.tools.parameters.mooney_rivlin_3_coefficients``). Its stress is condensed in v as that of the SVK
    solid, and its integrals are capped at ``max_quadrature_degree`` as the others are. The smallest and largest J =
    det(F) of the solid and of the fluid mesh are measured at every QoI row, at the points of a lattice of degree
    ``det_F_lattice_degree`` on each cell, and written as the four columns after the displacement of B
    (``DET_F_QOI_HEADER_3D``). A J <= 0 in the solid or on the fluid mesh, with either material, raises
    ``RuntimeError`` after its row is written. The drag and lift are those at t^{n+theta} = t - (1 - theta) dt, half
    a step before the time of their row for theta near 1/2: the pressure of a step is that of t^{n+theta}, and they
    are computed with the theta averages of v and u_f (see ``xfsi_solver.tools.qoi.drag_lift_forms``), which makes
    them second order in time; from v and u_f of t^{n+1} they would be first order. In the row of a start state they
    are those of the state.

    With ``snes_atol_momentum`` and ``snes_atol_mass`` both given, the Newton test is that of
    ``xfsi_solver.tools.block_convergence.BlockConvergence`` instead of PETSc's, which compares the norm of the
    whole residual with ``snes_atol``: the residual of the momentum equation (v) and the residuals of the mass
    equations (p) are each held to their own absolute tolerance, since they are in different units. ``snes_rtol``
    and ``snes_max_it`` still apply. With both None, the default, PETSc's test is used.

    Returns the statistics of the time steps of this run: the wall time of the time loop,
    ``elapsed_time``, ``num_steps``, ``num_newton_iterations``, ``num_linear_iterations``,
    ``num_assemblies`` of the Jacobian, and per step, ``iterations_per_step``, ``assemblies_per_step``,
    ``linear_iterations_per_step`` and the wall time ``step_times``, and the (minimum, maximum) of J of each
    step in the solid, ``J_solid_per_step``, and on the fluid mesh, ``J_fluid_per_step``. The counts and J
    are the same on every rank; the wall times are those of each rank.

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
    equations with respect to the interface displacement, through the interface dofs of u_f, by
    ``xfsi_solver.tools.interface_ale.InterfaceALE``, as in fsi2_simplified: theta * dt * C K, with C the
    derivative of the residual with respect to u_f, assembled on the fluid cells with a dof on the
    interface, and K the map from v to the interface dofs of u_f. The derivatives through the interior
    of the fluid mesh are still left out. On FSI2 these terms kept Newton's contraction independent of
    the mean fluid pressure, which J_0 alone did not. The Jacobian is then a nest matrix with any
    ``solver_options``; a direct solver such as MUMPS LU factorizes the nest as it is. With
    ``interface_ale_quadrature_degree``, C is integrated with that quadrature degree instead of that of
    the residual, which makes it an approximation of the derivative, cheaper to assemble.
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
    if max_quadrature_degree is None:
        raise ValueError(
            "the 3d solver needs a quadrature cap, so max_quadrature_degree cannot be None: the degrees that "
            "UFL estimates (19 in the residual, 25 in the Jacobian) are far too expensive on tetrahedra"
        )
    if mesh_motion_max_quadrature_degree is None:
        raise ValueError(
            "the 3d solver needs a quadrature cap on the mesh motion, so mesh_motion_max_quadrature_degree cannot "
            "be None: its residual is assembled in every Newton iteration"
        )
    theta_val = theta_value(dt_val, absolute_theta_shift, relative_theta_shift, 1.0)
    if nu_s is None and lambda_s is None:
        lambda_s = 8.0e6
    lambda_s_val = lame_lambda(mu_s, nu_s, lambda_s)
    coefficients = solid_material_coefficients(solid_material, mooney_rivlin_3, mu_s, lambda_s_val)
    if coefficients is not None:
        solid = MooneyRivlin3.from_coefficients(rho_s, coefficients)
    else:
        solid = StVenantKirchhoff(rho=rho_s, mu=mu_s, lambda_=lambda_s_val)
    if solver_options is None:
        solver_options = DEFAULT_ITERATIVE_SOLVER_OPTIONS
    if mesh_motion_type is None:
        mesh_motion_type = biharmonic_c0ip_mesh_motion
    if mesh_motion_options is None and mesh_motion_type is biharmonic_c0ip_mesh_motion:
        # The C0IP matrix is symmetric positive definite, so it is factorized by Cholesky, as in threeDfsi_c0ip.
        mesh_motion_options = default_mesh_motion_solver_options(3) | {"block_pc_type": "cholesky"}

    domain = channel.read_domain(mesh_path)
    forms = FSIForms(domain.mesh, fluid=NavierStokes(rho=rho_f, nu=nu_f), solid=solid, dt=dt_val, theta=theta_val)
    fields = FSIFields.create(domain, elements, forms.unknowns)
    velocity_bcs = channel.VelocityBCs(domain, fields.V, channel.FSI3DInflow(U_bar, H))
    displacements = DisplacementUpdate(
        domain,
        fields,
        channel.solid_bcs(domain, fields.U_s),
        theta_val,
        dt_val,
        mesh_motion_type=mesh_motion_type,
        mesh_motion_options=mesh_motion_options,
        mesh_motion_max_quadrature_degree=mesh_motion_max_quadrature_degree,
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
    qois = channel.ChannelQoIs(
        domain, fields, forms, channel.FSI3D_POINT, max_quadrature_degree, det_F_lattice_degree=det_F_lattice_degree
    )
    return run_time_loop(domain, fields, forms, displacements, newton, qois, run, before_step=velocity_bcs.update)


def main():
    import argparse

    parser = argparse.ArgumentParser()
    parser.add_argument("--restart", action="store_true", help="continue from the latest checkpoint")
    parser.add_argument("--initial-state-dir", help="start from the latest checkpoint of another run in this directory")
    parser.add_argument(
        "--snapshot-times", type=float, nargs="*", default=[], help="keep the state at the steps closest to these times"
    )
    args = parser.parse_args()

    mesh_path = "data/meshes/fsi3d/mesh_sec_medium.xdmf"
    run_name = "threeDfsi_simplified_medium"
    dt_val = 0.004
    T = 10.0 + 8 * dt_val
    output_path = f"output/pv/{run_name}.vtkhdf"
    qoi_path = f"output/qoi/{run_name}.txt"
    newton_log_path = f"output/qoi/{run_name}_newton.txt"
    checkpoint_dir = f"output/checkpoints/{run_name}"
    # Only with --snapshot-times, since a new run clears the snapshots of an earlier one; a restart
    # needs the same times again to write the snapshots after its checkpoint
    snapshot_times = args.snapshot_times
    snapshot_dir = f"output/snapshots/{run_name}" if snapshot_times else None
    checkpoint_every = 250
    output_every = None
    gamma_reassemble = 0.1  # Default 0.1.
    max_quadrature_degree = 6  # Default 8.
    mesh_motion_max_quadrature_degree = 6  # Default 8.
    interface_ale = True  # Jacobian blocks of dv, dp rows wrt. u_f applied on the interface dofs
    interface_ale_quadrature_degree = 2  # Fast, but accurate enough for robustness
    interface_ale_rows = ("momentum", "mass")
    # A lighter alternative to interface_ale, for the pressure robustness only; not with interface_ale
    interface_pressure_traction_jacobian = False
    interface_pressure_traction_quadrature_degree = None  # Default None, the estimate, capped
    # solver_options = DEFAULT_ITERATIVE_SOLVER_OPTIONS
    # requires_v_sub_IS = False
    solver_options = MUMPS_ON_SOLID
    requires_v_sub_IS = True
    restart = args.restart
    initial_state_dir = args.initial_state_dir
    if not initial_state_dir:
        initial_state_dir = "output/checkpoints/threeDfsi_mixed_medium"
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
        gamma_reassemble=gamma_reassemble,
        max_quadrature_degree=max_quadrature_degree,
        mesh_motion_max_quadrature_degree=mesh_motion_max_quadrature_degree,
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

    if MPI.COMM_WORLD.rank == 0:
        plot_run_qois(qoi_path, T, qoi_labels=DET_F_QOI_LABELS_3D, reference_file=None, closeup_interval=(9.0, 10.0))


if __name__ == "__main__":
    main()
