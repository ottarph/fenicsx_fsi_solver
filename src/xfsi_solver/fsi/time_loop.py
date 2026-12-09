# Copyright (C) 2026 Ottar Hellan
#
# SPDX-License-Identifier: MIT

"""The time loop of an FSI solver: the start state, the time steps, the output, the checkpoints and the
snapshots, the QoI rows, and the summary at the end of the run."""

import sys
import warnings
from dataclasses import dataclass
from timeit import default_timer as timer

from petsc4py import PETSc

from xfsi_solver.fsi.displacement import DisplacementUpdate
from xfsi_solver.fsi.domain import FSIDomain
from xfsi_solver.fsi.fields import FSIFields
from xfsi_solver.fsi.forms import FSIForms
from xfsi_solver.fsi.newton import FSINewtonSolver
from xfsi_solver.tools.checkpoint import SnapshotWriter, check_start_options, load_start_state, start_time
from xfsi_solver.tools.convergence import check_converged
from xfsi_solver.tools.qoi import append_qoi_row, init_qoi_file
from xfsi_solver.tools.quadrature import quadrature_description
from xfsi_solver.tools.vtkhdf import VTKHDFWriter


@dataclass(frozen=True)
class RunOptions:
    """The time interval of a run and where it starts from and writes to. Checked when created.

    The run goes from the start time t0 to ``T`` in steps of ``dt``: t0 is 0 for a new run, and the time of
    the start state with ``restart`` (the latest checkpoint in ``checkpoint_dir``) or ``initial_state_dir``
    (that of another run). ``qoi_path`` gets one row per step. With ``output_every``, the state is written to
    ``output_path`` every ``output_every`` steps; a restart writes a new file, ``output_path`` renamed by
    ``xfsi_solver.tools.checkpoint.restart_output_path``, so the output before it is kept. With
    ``checkpoint_every``, a restart checkpoint is written to ``checkpoint_dir`` every ``checkpoint_every``
    steps. With ``snapshot_dir``, the state at the time steps closest to the times ``snapshot_times`` is kept,
    each in a checkpoint directory ``snapshot_dir/t<t:.4f>`` of its own, by
    ``xfsi_solver.tools.checkpoint.SnapshotWriter``. The output, the checkpoints and the snapshots are VTKHDF
    files (``xfsi_solver.tools.vtkhdf``).
    """

    T: float
    dt: float
    output_path: str
    qoi_path: str
    output_every: int | None = None
    checkpoint_dir: str | None = None
    checkpoint_every: int | None = None
    restart: bool = False
    initial_state_dir: str | None = None
    snapshot_dir: str | None = None
    snapshot_times: tuple = ()

    def __post_init__(self):
        check_start_options(
            self.restart,
            self.checkpoint_dir,
            self.checkpoint_every,
            self.initial_state_dir,
            self.snapshot_dir,
            self.snapshot_times,
        )

    def start_time(self, mesh) -> float:
        """The start time t0 of the run. Collective."""
        return start_time(mesh, self.restart, self.checkpoint_dir, self.initial_state_dir)


class QoIs:
    """The quantities of interest of a solver, one row per time step. Subclasses give ``header``, the
    tab-separated names of the columns after t, and :meth:`row`."""

    header: str

    def row(self) -> tuple[list, tuple | None]:
        """The values of the row of the current state, on rank 0 (any values on the other ranks), and the
        (minimum, maximum) of det(F) in the solid and on the fluid mesh, the same on every rank, or None if
        the QoIs do not measure them. Collective."""
        raise NotImplementedError


def run_time_loop(
    domain: FSIDomain,
    fields: FSIFields,
    forms: FSIForms,
    displacements: DisplacementUpdate,
    newton: FSINewtonSolver,
    qois: QoIs,
    run: RunOptions,
    before_step=None,
) -> dict:
    """Run the time steps of ``run`` with ``newton``, from the start state, and destroy the solvers at the
    end. ``before_step(t)``, if given, is called at the start of each step to time t, before the state of the
    previous step becomes the old state: set the Dirichlet values and loads of the step there.

    After every step, the QoI row of ``qois`` is written; if they measure det(F), a J <= 0 in the solid or on
    the fluid mesh raises ``RuntimeError`` after its row is written, with the output closed: a solid with
    det(F) <= 0 has passed through itself, and a fluid mesh with det(F) <= 0 has inverted cells, on which the
    ALE terms change sign without failing. A Newton solve that does not converge raises ``RuntimeError``.

    Returns the statistics of the time steps of this run: the wall time of the time loop, ``elapsed_time``,
    ``num_steps``, ``num_newton_iterations``, ``num_linear_iterations``, ``num_assemblies`` of the Jacobian,
    and per step ``iterations_per_step``, ``assemblies_per_step``, ``linear_iterations_per_step``,
    ``step_times``, and, if measured, the (minimum, maximum) of J in the solid, ``J_solid_per_step``, and on
    the fluid mesh, ``J_fluid_per_step``. The counts and J are the same on every rank; the wall times are
    those of each rank.
    """
    mesh, comm, dt = domain.mesh, domain.mesh.comm, run.dt
    f = fields

    t0 = run.start_time(mesh)
    num_steps = round((run.T - t0) / dt)
    if run.output_every is not None and num_steps < run.output_every:
        warnings.warn(
            f"output_every ({run.output_every}) is larger than the total number of time "
            f"steps ({num_steps}); at most one time will be written to "
            f"{run.output_path!r}, which is not a usable time series in ParaView.",
            stacklevel=2,
        )

    # (t, step) are the time and number of completed steps of the current state
    checkpoint_fields = f.checkpoint_fields
    t, step, checkpointer, (output_path,) = load_start_state(
        mesh,
        checkpoint_fields,
        t0=t0,
        T=run.T,
        dt=dt,
        num_steps=num_steps,
        restart=run.restart,
        checkpoint_dir=run.checkpoint_dir,
        checkpoint_every=run.checkpoint_every,
        initial_state_dir=run.initial_state_dir,
        submeshes=f.checkpoint_submeshes,
        output_paths=[run.output_path],
        write_vtx=run.output_every is not None,
        file_format="vtkhdf",
        cell_tags=domain.cell_tags,
    )
    f.displacement.scatter()  # u_s, u_f <- u, which is 0 on a new run from rest
    snapshots = SnapshotWriter(
        run.snapshot_dir,
        mesh,
        f.checkpoint_submeshes,
        run.snapshot_times,
        t0=t0,
        dt=dt,
        num_steps=num_steps,
        step=step,
        restart=run.restart,
        file_format="vtkhdf",
        cell_tags=domain.cell_tags,
    )
    writers = []
    if run.output_every is not None:
        writers = [VTKHDFWriter(output_path, mesh, checkpoint_fields, f.checkpoint_submeshes, domain.cell_tags)]

    def write_output(t, step):
        """Write the QoI row, and every output_every steps the output, of the state at time t. Return the det(F)
        ranges of the row, or None."""
        if run.output_every is not None and step % run.output_every == 0:
            f.displacement.gather()  # u is written with v
            for writer in writers:
                writer.write(t)
        values, det_F = qois.row()
        append_qoi_row(run.qoi_path, comm, t, *values)
        return det_F

    # Open the QoI file on fresh runs, discard entries after the restart time if a restarted run.
    init_qoi_file(run.qoi_path, comm, run.restart, t, dt, header=qois.header)
    newton.attach_newton_log(run.restart, t, dt)

    if not run.restart:
        # The start state has no previous step: its QoIs are those of the start state
        f.v_old.x.array[:] = f.v.x.array
        f.u_f_old.x.array[:] = f.u_f.x.array
        write_output(t, step)
        if snapshots.due(step):
            snapshots.write(checkpoint_fields, t, step, dt, t0)  # u holds the start state

    PETSc.Sys.Print()
    comm.barrier()

    first_step = step
    stats = {"iterations": [], "assemblies": [], "linear_iterations": [], "step_times": []}
    J_solid_per_step, J_fluid_per_step = [], []
    start = timer()
    while step < num_steps:
        step_start = timer()
        t = t0 + (step + 1) * dt
        if before_step is not None:
            before_step(t)

        f.v_old.x.array[:] = f.v.x.array[:]
        f.u_s_old.x.array[:] = f.u_s.x.array[:]
        f.u_f_old.x.array[:] = f.u_f.x.array[:]

        PETSc.Sys.Print(f"\n{t = :.3f}")

        step_stats = newton.solve_step(t)
        for key in ("iterations", "assemblies", "linear_iterations"):
            stats[key].append(step_stats[key])
        check_converged(newton.problem, f"t = {t:.4f}", writers=writers, ksp_check=None)

        step += 1
        det_F = write_output(t, step)
        stats["step_times"].append(timer() - step_start)
        PETSc.Sys.Print(
            f"  step time {stats['step_times'][-1]:.3f} s, linear iterations {step_stats['linear_iterations']} in "
            f"{step_stats['iterations']} solves "
            f"({step_stats['linear_iterations'] / max(step_stats['iterations'], 1):.1f} per solve), "
            f"Jacobians assembled {step_stats['assemblies']}"
        )
        if comm.rank == 0:
            sys.stdout.flush()

        if det_F is not None:
            J_solid, J_fluid = det_F
            J_solid_per_step.append(J_solid)
            J_fluid_per_step.append(J_fluid)
            if J_solid[0] <= 0.0 or J_fluid[0] <= 0.0:
                for writer in writers:
                    writer.close()
                raise RuntimeError(
                    f"At t = {t:.4f}, the smallest det(F) is not positive: {J_solid[0]:g} in the solid, "
                    f"{J_fluid[0]:g} on the fluid mesh"
                )

        restart_checkpoint_due = run.checkpoint_every is not None and step % run.checkpoint_every == 0
        if snapshots.due(step) or restart_checkpoint_due:
            f.displacement.gather()
        # The snapshot goes first, so that every snapshot up to the step of a restart checkpoint is complete
        if snapshots.due(step):
            snapshots.write(checkpoint_fields, t, step, dt, t0)
        if restart_checkpoint_due:
            checkpointer.write(checkpoint_fields, t, step, dt, t0)

    end = timer()
    num_newton_iterations = sum(stats["iterations"])
    num_linear_iterations = sum(stats["linear_iterations"])
    if comm.rank == 0:
        print(f"\n{comm.size = }")
        print(f"Elapsed time: {end - start:.3f} s")
        print(f"Time per step: {(end - start) / max(step - first_step, 1):.3f} s")
        if len(stats["step_times"]) > 1:
            # The first step also sets up the factorizations and the AMG hierarchies.
            print(
                f"Time per step after the first: {sum(stats['step_times'][1:]) / (len(stats['step_times']) - 1):.3f} s"
            )
        if newton.use_fieldsplit and num_newton_iterations > 0:
            print(f"Linear iterations per solve: {num_linear_iterations / num_newton_iterations:.1f}")
        print(
            summary(
                domain,
                forms,
                displacements,
                newton,
                J_solid_per_step,
                J_fluid_per_step,
                num_newton_iterations,
                step - first_step,
            )
        )

    for writer in writers:
        writer.close()

    # Destroying the MUMPS factorizations and the AMG hierarchies is collective, so destroy them on all ranks
    # here instead of leaving it to garbage collection, which can run at different points on different ranks.
    newton.destroy()
    displacements.destroy()

    result = {
        "elapsed_time": end - start,
        "num_steps": step - first_step,
        "num_newton_iterations": num_newton_iterations,
        "num_linear_iterations": num_linear_iterations,
        "num_assemblies": newton.num_assemblies,
        "iterations_per_step": stats["iterations"],
        "assemblies_per_step": stats["assemblies"],
        "linear_iterations_per_step": stats["linear_iterations"],
        "step_times": stats["step_times"],
    }
    if J_solid_per_step:
        result |= {"J_solid_per_step": J_solid_per_step, "J_fluid_per_step": J_fluid_per_step}
    return result


def summary(domain, forms, displacements, newton, J_solid_per_step, J_fluid_per_step, num_newton_iterations, num_steps):
    """The set-up of the solver, printed at the end of a run."""
    d = newton.description()
    theta = float(forms.theta.value)
    if J_solid_per_step:
        J_description = (
            f"solid [{min(r[0] for r in J_solid_per_step):.6f}, {max(r[1] for r in J_solid_per_step):.6f}], "
            f"fluid mesh [{min(r[0] for r in J_fluid_per_step):.6f}, {max(r[1] for r in J_fluid_per_step):.6f}]"
        )
    else:
        J_description = "no time steps"
    models = forms.description(domain.gdim)
    lines = [
        f"  Quadrature degree: {d['quadrature']}",
        f"  Interface ALE: {d['interface_ale']}",
        f"  Interface pressure traction Jacobian: {d['traction']}",
        f"  Time stepping: theta = 0.5 + {theta - 0.5:g} = {theta:g}",
        f"  Fluid: {models['fluid']}",
        f"  Solid material: {models['solid']}",
        f"  Range of J = det(F) over the time steps: {J_description}",
        "  Solid stress: in terms of v, via u_s = u_s_old + dt * (theta * v + (1 - theta) * v_old)",
        f"  Newton system: ({d['unknowns']}) only; u_s and the interface values of u_f set from v node by node,",
        "    and u_f by the mesh motion, after each linear solve",
        f"  Newton test: {d['newton_test']}",
        f"  Linear solve: {d['linear_solve']}  Mesh motion: {displacements.description()}",
    ]
    if displacements.mesh_motion_max_quadrature_degree is not None:
        mesh_motion_degree = quadrature_description(displacements.mesh_motion_max_quadrature_degree)
        lines.append(f"  Mesh motion quadrature degree: {mesh_motion_degree}")
    lines += [
        f"  Initial guess: {d['initial_guess']}",
        f"  Lifting of the Dirichlet conditions of v: {d['dirichlet']}",
        f"  Jacobian reuse: {d['reuse']}",
        f"  Jacobian assemblies: {newton.num_assemblies} in {num_newton_iterations} Newton iterations "
        f"over {num_steps} time steps",
    ]
    return "\nSolver setup:\n" + "\n".join(lines) + "\n"
