# Copyright (C) 2026 Ottar Hellan
#
# SPDX-License-Identifier: MIT

"""The flexible flap behind a square head (Wall and Ramm, 1998) with Newton's method on the velocity and pressure
only, as ``fsi2_simplified``, on the shared FSI core of ``xfsi_solver.fsi``, with the set-up of
``xfsi_solver.benchmarks.wall_flap``.

The fluid is light against the solid, rho_s / rho_f = 1700 with the parameters of Schott et al. (2018), so the
added mass of the fluid is small, unlike in FSI2 (rho_s / rho_f = 10) and FSI3 (1).
"""

from types import SimpleNamespace

from mpi4py import MPI

from xfsi_solver.benchmarks import channel, wall_flap
from xfsi_solver.fsi.displacement import DisplacementUpdate
from xfsi_solver.fsi.fields import FSIFields
from xfsi_solver.fsi.forms import FSIForms, NavierStokes, StVenantKirchhoff
from xfsi_solver.fsi.newton import FSINewtonSolver, NewtonOptions
from xfsi_solver.fsi.time_loop import RunOptions, run_time_loop
from xfsi_solver.mesh_motion import biharmonic_mixed_mesh_motion
from xfsi_solver.petsc_options.fsi2d import DEFAULT_DIRECT_SOLVER_OPTIONS
from xfsi_solver.scripts.plot_qois import DET_F_QOI_LABELS, plot_run_qois
from xfsi_solver.tools.parameters import lame_lambda, theta_value

PHYSICAL_MARKERS = wall_flap.PHYSICAL_MARKERS
SCHOTT_2018 = wall_flap.SCHOTT_2018

# The y-axis labels of the QoIs, in the units of SCHOTT_2018; A is the middle of the tail's right end
QOI_LABELS = {
    "drag": "Drag [dyn/cm]",
    "lift": "Lift [dyn/cm]",
    "A_x": "$x$-displacement of the tip [cm]",
    "A_y": "$y$-displacement of the tip [cm]",
} | DET_F_QOI_LABELS


def build_problem(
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
    rho_f=SCHOTT_2018["rho_f"],
    nu_f=SCHOTT_2018["nu_f"],
    U=SCHOTT_2018["U"],
    t_ramp=0.1,
    rho_s=SCHOTT_2018["rho_s"],
    mu_s=SCHOTT_2018["mu_s"],
    nu_s=SCHOTT_2018["nu_s"],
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
    """Set up the flap behind a square head with Newton's method on the velocity and pressure only.

    The scheme, the Newton solver and their options are those of ``fsi2_simplified.solve``: see there. The
    differences are the set-up, ``xfsi_solver.benchmarks.wall_flap``, and its parameters. The defaults are those
    of Schott et al. (2018), ``SCHOTT_2018``, in cm, g and s: the fluid density ``rho_f`` and kinematic viscosity
    ``nu_f``, the inflow ``U``, ramped up over 0 <= t < ``t_ramp``, and the solid density ``rho_s``, shear
    modulus ``mu_s`` and Poisson ratio ``nu_s`` of a St. Venant-Kirchhoff solid in plane strain (the source uses
    a Neo-Hookean one; the strains of the thin tail are small, and the rotations, which both materials take
    exactly, large).

    The QoIs are those of ``fsi2_simplified``: the drag and lift on the head and the tail, the displacement of
    the middle of the tail's right end, ``wall_flap.TIP_POINT``, and the range of J = det(F) in the solid and on
    the fluid mesh. A J <= 0 raises ``RuntimeError`` after its row is written; with the large motion of the tail
    the fluid mesh may tangle near its tip, which the source avoids with a hybrid Eulerian-ALE fluid.

    theta is 0.5 + ``absolute_theta_shift`` or 0.5 + ``relative_theta_shift`` dt, by default 0.5 + dt; the
    source takes theta = 0.55 for the fluid at dt = 0.001.

    The arguments are those of :func:`solve`. Returns the set-up problem: its ``domain``, ``fields``, ``forms``,
    ``displacements``, ``newton``, ``qois``, ``run`` and ``before_step``, for ``run_time_loop``. Research scripts
    attach to it what is not an option of the solver, such as the exact Jacobian of
    ``xfsi_solver.research.exact_jacobian``.
    """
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
    solid = StVenantKirchhoff(rho=rho_s, mu=mu_s, lambda_=lame_lambda(mu_s, nu_s, None))
    if solver_options is None:
        solver_options = DEFAULT_DIRECT_SOLVER_OPTIONS
    if mesh_motion_type is None:
        mesh_motion_type = biharmonic_mixed_mesh_motion

    domain = wall_flap.read_domain(mesh_path)
    forms = FSIForms(domain.mesh, fluid=NavierStokes(rho=rho_f, nu=nu_f), solid=solid, dt=dt_val, theta=theta_val)
    fields = FSIFields.create(domain, elements, forms.unknowns)
    velocity_bcs = wall_flap.VelocityBCs(domain, fields.V, wall_flap.UniformInflow(U, t_ramp))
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
    qois = channel.ChannelQoIs(domain, fields, forms, wall_flap.TIP_POINT, max_quadrature_degree)
    return SimpleNamespace(
        domain=domain,
        fields=fields,
        forms=forms,
        displacements=displacements,
        newton=newton,
        qois=qois,
        run=run,
        before_step=velocity_bcs.update,
    )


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
    rho_f=SCHOTT_2018["rho_f"],
    nu_f=SCHOTT_2018["nu_f"],
    U=SCHOTT_2018["U"],
    t_ramp=0.1,
    rho_s=SCHOTT_2018["rho_s"],
    mu_s=SCHOTT_2018["mu_s"],
    nu_s=SCHOTT_2018["nu_s"],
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
    """Solve the flap behind a square head with Newton's method on the velocity and pressure only, as set up by
    :func:`build_problem` (see there).

    Returns the statistics of the time steps of ``xfsi_solver.fsi.time_loop.run_time_loop``.
    """
    p = build_problem(**locals())
    return run_time_loop(
        p.domain, p.fields, p.forms, p.displacements, p.newton, p.qois, p.run, before_step=p.before_step
    )


def main():
    import argparse

    parser = argparse.ArgumentParser()
    parser.add_argument("--mesh", default="data/meshes/wall_flap/mesh_quad.xdmf")
    parser.add_argument("--run-name", default="wall_flap_simplified")
    parser.add_argument("--T", type=float, default=7.0)
    parser.add_argument("--dt", type=float, default=0.001)
    parser.add_argument("--restart", action="store_true", help="continue from the latest checkpoint")
    parser.add_argument("--initial-state-dir", help="start from the latest checkpoint of another run in this directory")
    parser.add_argument(
        "--snapshot-times", type=float, nargs="*", default=[], help="keep the state at the steps closest to these times"
    )
    args = parser.parse_args()

    run_name = args.run_name
    T, dt_val = args.T, args.dt
    qoi_path = f"output/qoi/{run_name}.txt"
    snapshot_times = args.snapshot_times
    solve(
        mesh_path=args.mesh,
        T=T,
        dt_val=dt_val,
        output_path=f"output/pv/{run_name}.vtkhdf",
        qoi_path=qoi_path,
        newton_log_path=f"output/qoi/{run_name}_newton.txt",
        checkpoint_dir=f"output/checkpoints/{run_name}",
        checkpoint_every=500,
        # Only with --snapshot-times, since a new run clears the snapshots of an earlier one
        snapshot_dir=f"output/snapshots/{run_name}" if snapshot_times else None,
        snapshot_times=snapshot_times,
        output_every=20,
        # The residual is multiplied by dt, and in cm, g and s it is about 100 times smaller than that of FSI2 in
        # SI units against the forces (rho_f U^2 D dt h), so the default snes_atol = 1e-7 of FSI2 would stop
        # Newton after one iteration, at 1e-4 of the momentum residual of the step.
        solver_options=DEFAULT_DIRECT_SOLVER_OPTIONS | {"snes_atol": 1.0e-10},
        absolute_theta_shift=0.05,  # theta = 0.55, as in the source
        max_quadrature_degree=5,
        interface_ale=True,
        interface_ale_quadrature_degree=2,
        interface_ale_rows=("momentum",),
        restart=args.restart,
        initial_state_dir=args.initial_state_dir,
    )

    if MPI.COMM_WORLD.rank == 0:
        plot_run_qois(qoi_path, T, qoi_labels=QOI_LABELS, reference_file=None, closeup_interval=None)


if __name__ == "__main__":
    main()
