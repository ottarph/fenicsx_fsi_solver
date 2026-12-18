# Copyright (C) 2025 Ottar Hellan
#
# SPDX-License-Identifier: MIT

"""The FSI2i benchmark, FSI2 with an incompressible solid, with Newton's method on the velocities and pressures
only, on the shared FSI core of ``xfsi_solver.fsi``, with the set-up of ``xfsi_solver.benchmarks.channel``."""

from types import SimpleNamespace

import dolfinx
import dolfinx.fem.petsc
import numpy as np
from mpi4py import MPI

from xfsi_solver.benchmarks import channel
from xfsi_solver.fsi.displacement import DisplacementUpdate
from xfsi_solver.fsi.fields import FSIFields
from xfsi_solver.fsi.forms import FSIForms, IncompressibleMooneyRivlin, NavierStokes
from xfsi_solver.fsi.newton import FSINewtonSolver, NewtonOptions
from xfsi_solver.fsi.time_loop import RunOptions, run_time_loop
from xfsi_solver.mesh_motion import biharmonic_mixed_mesh_motion
from xfsi_solver.petsc_options.fsi2d import (  # noqa: F401
    DEFAULT_DIRECT_SOLVER_OPTIONS,
    DEFAULT_ITERATIVE_SOLVER_OPTIONS,
    MUMPS_ON_SOLID,
)
from xfsi_solver.scripts.plot_qois import INCOMPRESSIBLE_QOI_LABELS, plot_run_qois
from xfsi_solver.tools.parameters import theta_value

PHYSICAL_MARKERS = channel.PHYSICAL_MARKERS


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
        "P_S": ("P", 1),
    },
    solver_options=None,
    mesh_motion_type=None,
    rho_f=1.0e3,
    nu_f=1.0e-3,
    rho_s=1.0e4,
    c1=0.0,
    c2=2.5e5,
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
    outlet_pressure=0.0,
    outlet_pressure_ramp=None,
):
    """The problem of :func:`solve`, with the same arguments, set up but not run: a namespace of the
    ``domain``, ``fields``, ``forms``, ``displacements``, ``newton`` solver, ``qois``, the ``run`` options
    and ``before_step``, the arguments of ``xfsi_solver.fsi.time_loop.run_time_loop``. Research scripts
    attach to ``newton`` before they run it."""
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
    theta_val = theta_value(dt_val, absolute_theta_shift, relative_theta_shift, 2.0)
    if solver_options is None:
        solver_options = DEFAULT_DIRECT_SOLVER_OPTIONS
    if mesh_motion_type is None:
        mesh_motion_type = biharmonic_mixed_mesh_motion

    domain = channel.read_domain(mesh_path)
    forms = FSIForms(
        domain.mesh,
        fluid=NavierStokes(rho=rho_f, nu=nu_f),
        solid=IncompressibleMooneyRivlin(rho=rho_s, c1=c1, c2=c2),
        dt=dt_val,
        theta=theta_val,
    )
    fields = FSIFields.create(domain, elements, forms.unknowns)
    velocity_bcs = channel.VelocityBCs(domain, fields.V, channel.FSI2Inflow(U_bar, H))
    residual = forms.build_residual(fields, domain)

    # The outlet traction -p_outlet n on the outflow boundary
    p_outlet = dolfinx.fem.Constant(domain.mesh, float(outlet_pressure))
    if outlet_pressure != 0.0:
        residual += forms.reference_pressure_load(fields, p_outlet, domain.ds(PHYSICAL_MARKERS["outflow"]))
    t0 = run.start_time(domain.mesh)

    def before_step(t):
        velocity_bcs.update(t)
        if outlet_pressure_ramp is None:
            p_outlet.value = outlet_pressure
        else:
            s = min((t - t0) / outlet_pressure_ramp, 1.0)
            p_outlet.value = outlet_pressure * 0.5 * (1.0 - np.cos(np.pi * s))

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
        domain, fields, forms, residual, velocity_bcs.bcs, displacements, solver_options, newton_options
    )
    qois = channel.ChannelQoIs(domain, fields, forms, channel.FSI2_POINT, max_quadrature_degree)
    return SimpleNamespace(
        domain=domain,
        fields=fields,
        forms=forms,
        displacements=displacements,
        newton=newton,
        qois=qois,
        run=run,
        before_step=before_step,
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
        "P_S": ("P", 1),
    },
    solver_options=None,
    mesh_motion_type=None,
    rho_f=1.0e3,
    nu_f=1.0e-3,
    rho_s=1.0e4,
    c1=0.0,
    c2=2.5e5,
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
    outlet_pressure=0.0,
    outlet_pressure_ramp=None,
):
    """Solve the FSI2i benchmark, FSI2 with an incompressible solid, with Newton's method on the
    velocities and pressures only.

    The solid is an incompressible Mooney-Rivlin material with c1 = 0 and c2 = 2.5e5 (Wichrowski et
    al., Int. J. Numer. Methods Eng. 124 (2023), Sec. 2.3.2 and Table 4; their mu1 = 0, mu2 = 5e5 Pa
    are c1 = mu1 / 2, c2 = mu2 / 2). The constraint det(F) = 1 is imposed by a solid pressure p_S, on
    the solid submesh, in addition to the fluid pressure p, on the fluid submesh. The elastic stress,
    shifted by its value 2 (c1 - c2) I in the reference configuration, so that the solid is stress
    free at rest with p_S = 0, is theta-averaged in time. The pressures p and p_S are implicit, the
    multipliers of the step, with the geometric factors J F^-T of their stress terms theta-averaged like
    the rest of the momentum equation (at the new time level only, they make the scheme first order in
    time on a moving domain), and the constraints are imposed at the new time level. The time stepping
    is shifted Crank-Nicolson, with theta = 0.5 + ``absolute_theta_shift``, or theta = 0.5 +
    ``relative_theta_shift`` * ``dt_val``; with neither
    given, ``relative_theta_shift=2.0``, twice the shift of fsi2_simplified, and giving both raises
    ``ValueError``. The shift damps the stiff modes of the solid velocity by the factor
    (1 - theta) / theta per step, among them a mode that flips sign every step and that the
    displacement does not see.

    The solver is fsi2_simplified with this solid, the model ``IncompressibleMooneyRivlin`` of
    ``xfsi_solver.fsi.forms.FSIForms``, whose fluid terms are those of fsi2_simplified. The solid stress, the
    solid pressure stress and the constraint are written in terms of v through the kinematic relation
    u_s = u_s_old + dt * (theta * v + (1 - theta) * v_old) (Failer & Richter, J. Sci. Comput. 82:28, 2020, eq. (5)), and the Jacobian
    is that of the momentum, continuity and constraint equations with respect to (v, p, p_S), solved as
    ``solver_options`` sets: by default ``DEFAULT_DIRECT_SOLVER_OPTIONS``, MUMPS LU, or by FGMRES,
    preconditioned by the block upper triangular Schur complement factor over v and the combined
    pressure (p, p_S), with one BoomerAMG V-cycle on the selfp approximation of the Schur complement
    and, for the velocity block,

    - with ``DEFAULT_ITERATIVE_SOLVER_OPTIONS``, one GAMG V-cycle (rigid body modes as near-nullspace);
    - with ``MUMPS_ON_SOLID`` and ``requires_v_sub_IS=True``, a multiplicative fieldsplit into the
      velocity dofs on solid cells (with the interface), solved by MUMPS LU, and the fluid dofs, by one
      GAMG V-cycle (translations as near-nullspace) with two under-relaxed SOR steps per level.

    ``requires_v_sub_IS=True`` builds the index sets of the inner split, and leaves the rigid body
    modes off the velocity block; it is needed with, and only with, a fieldsplit of the velocity block.
    The fieldsplit options name the splits ``v_0`` and ``p_1``, as for fsi2_simplified, where ``p_1``
    here holds p and p_S. The Jacobian is one AIJ matrix, not a nest matrix as in fsi2_simplified,
    since the selfp approximation is built by products of the off-diagonal blocks, which PETSc does
    not form for the nest submatrix over the two pressures.

    The displacements are not unknowns of the Newton system: after each linear solve, a post-solve hook
    of the KSP updates v to the next iterate and sets the displacements from the kinematic relation,
    node by node: the solid displacement u_s, and the same at the interface dofs of the fluid
    displacement u_f, which the mesh motion ``mesh_motion_type``, one of the functions of
    ``xfsi_solver.mesh_motion``, by default ``biharmonic_mixed_mesh_motion``, extends into the fluid,
    before SNES evaluates the residual there. By default, the mesh motion does not couple the x and y
    components, which have the same matrix, so only the x component is factorized, by MUMPS once for
    the whole run, and both components are solved with that factorization at once, by one MatMatSolve.
    ``mesh_motion_options``, the PETSc options of its KSP, replace that default.

    With ``predict_displacements=True``, the default, the displacements are also set before each Newton
    solve, by an initial-guess hook of the SNES, as after a linear solve but from the velocity of the
    previous step: u_s = u_s_old + dt * v_old, the same on the interface for u_f, and its mesh motion.
    With ``predict_displacements=False``, the initial guess is the state of the previous step as it is.

    The momentum equation is multiplied by dt, as in fsi2_simplified; the continuity equation and the
    constraint are not. ``snes_atol`` therefore applies to dt times the momentum residual.

    The output, the restart checkpoints and the snapshots are VTKHDF files of the same layout
    (``xfsi_solver.tools.vtkhdf``), each of which opens in ParaView: u, v, p and p_S at the nodes of the
    mesh, with the cell tags and the owning rank of each cell. p, on the fluid submesh, is 0 on the
    solid cells, and p_S, on the solid submesh, is 0 on the fluid cells, so in ParaView their values
    blend to 0 across the cells next to the interface; a Threshold on ``cell_tags`` shows one part
    alone. With ``output_every``, the state is written to ``output_path`` every ``output_every`` steps;
    a restart writes a new file, ``output_path`` renamed by
    ``xfsi_solver.tools.checkpoint.restart_output_path``, so the output before it is kept.

    Checkpoints store the displacement as one function u on the parent mesh, with v, p and p_S. They
    hold no field of the mesh motion, which each solve computes again, so a run can start from the
    io4dolfinx ``.bp`` checkpoints of fsi2_biharmonic_mixed_incompressible, the solver this one
    replaces, whose extra field z is not read, as well as from those of this solver.

    With ``snapshot_dir``, the state at the time steps closest to the times ``snapshot_times`` is
    also kept, each in a checkpoint directory ``snapshot_dir/t<t:.4f>`` of its own, from which a run
    starts with ``initial_state_dir``, by ``xfsi_solver.tools.checkpoint.SnapshotWriter``: a time
    after ``T`` raises ``ValueError``, and a new run removes the snapshots of an earlier run in
    ``snapshot_dir``, while a restart keeps those up to the step it resumes from.

    The QoI file has, after the drag, lift and tip displacement, three measures of the violation of det(F) = 1 in
    the solid, by ``xfsi_solver.tools.qoi.incompressibility_violation``, and the smallest and largest det(F) of
    the solid and of the fluid mesh, sampled at the points of a lattice of degree 4 on each cell by
    ``xfsi_solver.tools.qoi.deformation_jacobian_range``. The drag and lift are those at t^{n+theta}
    = t - (1 - theta) dt, half a step before the time of their row for theta near 1/2: the pressure of a step is
    that of t^{n+theta}, and they are computed with the theta averages of v and u_f (see
    ``xfsi_solver.tools.qoi.drag_lift_forms``), which makes them second order in time; from v and u_f of t^{n+1}
    they would be first order. In the row of a start state they are those of the state.

    If ``max_quadrature_degree`` is given, the quadrature degree of the residual and of the drag and
    lift is capped at it: integrals for which UFL estimates a higher degree are integrated inexactly
    at that degree, and the others keep their estimate. With the default None, every integral of the
    residual keeps the degree UFL estimates for it. The Jacobian is integrated with the quadrature of
    the residual, so that it is its exact derivative (by
    ``xfsi_solver.tools.quadrature.fix_quadrature_degree``); UFL alone would estimate higher degrees
    for most of its blocks. The measures of the violation of det(F) = 1 are not capped.

    With ``skip_dirichlet_lifting=True``, the residual is assembled without lifting the Dirichlet
    conditions of v, and every Newton iterate holds their values exactly, by
    ``xfsi_solver.tools.skip_dirichlet_lifting.skip_dirichlet_lifting``: the values are set in the
    initial guess, before the displacement prediction, and the Newton update is held at zero on the
    Dirichlet dofs, in the post-solve hook before v is updated with it. The converged solution is the
    same as with False, where dolfinx lifts the conditions in every residual evaluation.

    ``elements`` gives the finite element of each function space ``U``, ``V``, ``P`` and ``P_S``, as
    the tuple passed to ``dolfinx.fem.functionspace``; U and V must be the same. The physical constants
    are the fluid density ``rho_f`` and kinematic viscosity ``nu_f``, the solid density ``rho_s`` and
    Mooney-Rivlin coefficients ``c1`` and ``c2``, the mean inflow velocity ``U_bar``, and the channel
    height ``H``. ``newton_log_path`` has the blocks v, p and p_S. ``gamma_reassemble`` sets the
    Jacobian reuse, as in fsi2_simplified.

    With ``snes_atol_momentum`` and ``snes_atol_mass`` both given, the Newton test is that of
    ``xfsi_solver.tools.block_convergence.BlockConvergence`` instead of PETSc's, which compares the norm of the
    whole residual with ``snes_atol``: the residual of the momentum equation (v) and the residuals of the mass
    equations (p and p_S) are each held to their own absolute tolerance, since they are in different
    units. ``snes_rtol`` and ``snes_max_it`` still apply. With both None, the default, PETSc's test is used.

    Returns the statistics of the time steps of this run of ``xfsi_solver.fsi.time_loop.run_time_loop``: the
    wall time of the time loop, ``elapsed_time``, ``num_steps``, ``num_newton_iterations``,
    ``num_linear_iterations``, ``num_assemblies`` of the Jacobian, and per step, ``iterations_per_step``,
    ``assemblies_per_step``, ``linear_iterations_per_step`` and the wall time ``step_times``, and the
    (minimum, maximum) of J of each step in the solid, ``J_solid_per_step``, and on the fluid mesh,
    ``J_fluid_per_step``. The counts and J are the same on every rank; the wall times are those of each rank.
    A J <= 0 in the solid or on the fluid mesh raises ``RuntimeError`` after its row is written.

    With ``snes_converged_reason_on=False``, the SNES does not print why each Newton solve stopped.
    Printing it makes PETSc keep a stdout viewer for the communicator of the mesh, in a table of
    fixed size, until PetscFinalize, so a process that creates a few hundred meshes, such as the
    test suite, which turns it off in tests/conftest.py, overflows the table and crashes.

    With ``interface_ale=True``, the Jacobian also holds the derivatives of the momentum and continuity
    equations with respect to the interface displacement, through the interface dofs of u_f, which the
    kinematic relation sets to u_f_old + dt * (theta * v + (1 - theta) * v_old): theta * dt * C K, with
    C the derivative of the residual with respect to u_f and K the map from v to the interface dofs of
    u_f, at the same nodes, by ``xfsi_solver.tools.interface_ale``, as in fsi2_simplified. The constraint
    det(F) = 1 does not depend on u_f. The derivatives through the interior of the fluid mesh, which the
    mesh motion moves with the interface, are still left out. The added entries couple dofs that share a
    cell, so they fit the pattern of the Jacobian, into whose (v, v) and (p, v) blocks they are assembled,
    with any ``solver_options``. Each assembly of the Jacobian then also assembles C, on the fluid cells
    with a dof on the interface only. With ``interface_ale_quadrature_degree``, C is integrated with that
    quadrature degree instead of that of the residual, which makes it an approximation of the derivative,
    cheaper to assemble at a low degree. ``interface_ale_rows`` selects the rows that get the terms:
    ``"momentum"``, those of the (v, v) block, and ``"mass"``, those of the (p, v) block, by default both.
    The fluid pressure's force on the interface gets the derivative of its geometric factor with
    respect to the interface's motion from these terms, which the solid pressure's force has in J_0
    already: with a mean pressure, which both pressures take up in FSI2i, J_0 alone converges more
    slowly the higher the pressure.

    With ``interface_pressure_traction_jacobian=True``, the Jacobian holds only that derivative of the
    fluid pressure's force on the interface, through the geometric factor cof(F) N of its traction, by
    ``xfsi_solver.tools.interface_pressure_traction``, as in fsi2_simplified: the form the Jacobian is
    derived from gets dt * theta * (-p) (cof(F(u_interface)) - cof(F(u_f))) N . dv on the fluid side of the
    interface, with u_interface = u_f_old + dt * (theta * v + (1 - theta) * v_old). This is zero, since u_f
    holds that value on the interface, but its derivative with respect to v is not. The residual is
    unchanged, so the solution is that of J_0. It is a lighter alternative to ``interface_ale``, at the
    cost of one integral over the interface facets; the interface ALE terms already hold this derivative,
    so the two do not go together. With ``interface_pressure_traction_quadrature_degree``, the terms are
    integrated with that quadrature degree instead of the degree UFL estimates for them, capped at
    ``max_quadrature_degree``, which makes their derivative an approximation, cheaper to assemble at a low
    degree.

    With a nonzero ``outlet_pressure`` P0, in Pa, the outflow boundary has the traction -P0 n in place
    of the zero traction of the do-nothing condition, as the mean pressure of the aneurysm runs does
    there. With ``outlet_pressure_ramp`` T_r, in s, it rises as P0 (1 - cos(pi (t - t0) / T_r)) / 2 from
    the start time t0 of the run to t0 + T_r, and stays at P0; with None it is P0 from the first step.
    Both media are incompressible and the outflow boundary does not move, so a uniform offset of p
    and p_S by the outlet pressure solves the shifted problem with the same v and displacements: the
    fluid and solid pressure terms of the offset, with the same theta-averaged geometry, add up to a
    boundary integral, whose interface parts cancel and whose outflow part the traction balances.

    The exact Jacobian, with the derivative through the mesh motion, is not an option of this solver: research
    scripts attach it to the problem of :func:`build_problem` by ``xfsi_solver.research.exact_jacobian``.
    """
    p = build_problem(**locals())
    return run_time_loop(
        p.domain, p.fields, p.forms, p.displacements, p.newton, p.qois, p.run, before_step=p.before_step
    )


def main():
    import argparse

    parser = argparse.ArgumentParser()
    parser.add_argument("--restart", action="store_true", help="continue from the latest checkpoint")
    parser.add_argument("--initial-state-dir", help="start from the latest checkpoint of another run in this directory")
    parser.add_argument(
        "--snapshot-times", type=float, nargs="*", default=[], help="keep the state at the steps closest to these times"
    )
    args = parser.parse_args()

    # mesh_sec with the element size halved in the solid, from create_mesh_FSI2.py with solid_refinement=2
    mesh_path = "data/meshes/fsi2/mesh_sec_solid2x.xdmf"
    run_name = "fsi2_incompressible"
    dt_val = 0.0025
    T = 15.0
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
    max_quadrature_degree = None  # Default None, no cap.
    interface_ale = True  # Jacobian blocks of dv, dp rows wrt. u_f applied on the interface dofs
    interface_ale_quadrature_degree = 2  # Fast, but accurate enough for robustness
    interface_ale_rows = ("momentum",)
    # A lighter alternative to interface_ale, for the pressure robustness only; not with interface_ale
    interface_pressure_traction_jacobian = False
    interface_pressure_traction_quadrature_degree = None  # Default None, the estimate, capped
    solver_options = DEFAULT_DIRECT_SOLVER_OPTIONS
    # solver_options = DEFAULT_ITERATIVE_SOLVER_OPTIONS
    requires_v_sub_IS = False
    # solver_options = MUMPS_ON_SOLID
    # requires_v_sub_IS = True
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
        max_quadrature_degree=max_quadrature_degree,  # Default None, no cap.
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
        # FSI2i has no FeatFlow reference, and the last 2 s is the window of the Wichrowski et al. reference.
        plot_run_qois(
            qoi_path,
            T,
            qoi_labels=INCOMPRESSIBLE_QOI_LABELS,
            reference_file=None,
            closeup_interval=(max(T - 2.0, 0.0), T),
        )


if __name__ == "__main__":
    main()
