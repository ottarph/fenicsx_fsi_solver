# Copyright (C) 2026 Ottar Hellan
#
# SPDX-License-Identifier: MIT

"""The flap behind a square head with full Newton, the exact Jacobian, against the approximate Jacobians of
``wall_flap_simplified``, from the same state, for the convergence of Newton's method at a low added mass.

Every mode solves the same residual, that of ``wall_flap_simplified`` with the mixed biharmonic mesh motion, and
differs only in the Jacobian (``MODES``):

- ``full``: the exact Jacobian J_0 + theta dt C E K, with the derivative through the mesh motion (C, the
  derivative of the residual with respect to the fluid displacement, E, the extension of interface values by the
  mesh motion, and K, the map from v to the interface values), by ``xfsi_solver.research.exact_jacobian``. It is
  applied as an operator, by GMRES to a relative tolerance of 1e-12, preconditioned by MUMPS LU of the assembled
  J_0 + theta dt C K; each product takes one solve of the mesh motion, with its factorization.
- ``interface_ale``: J_0 + theta dt C K on the momentum rows, integrated with quadrature degree 2, the setting of
  ``wall_flap_simplified.main``.
- ``interface_ale_full``: J_0 + theta dt C K on the momentum and mass rows with the quadrature of the residual,
  the preconditioner matrix of ``full``.
- ``J_0``: the derivative with the displacements held fixed.

The Jacobian is assembled at every Newton iteration in every mode (``gamma_reassemble=None``), so the iterations
compare the Jacobians and not their reuse, and Newton runs to ``snes_rtol`` of the residual of each step's initial
guess, with the floor ``snes_atol``. Each mode writes its QoIs and its Newton log, with the residual of every
iterate, under ``--out-dir``::

    mpirun -n 4 python -m xfsi_solver.scripts.wall_flap_full_newton --mode full \\
        --initial-state-dir output/checkpoints/wall_flap_simplified --t0 6.0 --steps 50 \\
        --out-dir output/wall_flap_full_newton
"""

import argparse
import json
from pathlib import Path

from mpi4py import MPI

from xfsi_solver.fsi.time_loop import run_time_loop
from xfsi_solver.petsc_options.fsi2d import DEFAULT_DIRECT_SOLVER_OPTIONS
from xfsi_solver.research.exact_jacobian import attach_exact_jacobian, attach_fluid_ale_derivative
from xfsi_solver.solvers.wall_flap_simplified import build_problem

# The keyword arguments of wall_flap_simplified.build_problem for each Jacobian; "full" also gets the exact
# Jacobian of xfsi_solver.research.exact_jacobian, whose preconditioner matrix needs all interface ALE terms.
MODES = {
    "J_0": {},
    "interface_ale": {"interface_ale": True, "interface_ale_quadrature_degree": 2, "interface_ale_rows": ("momentum",)},
    "interface_ale_full": {"interface_ale": True},
    "full": {"interface_ale": True},
}


def solver_options(mode: str, snes_rtol: float = 1e-10, snes_atol: float = 1e-13, snes_max_it: int = 40) -> dict:
    """The PETSc options of the runs: MUMPS LU and the same SNES settings in every mode, and for the full
    Jacobian GMRES to a tight tolerance with the interface-ALE matrix factored as the preconditioner."""
    options = DEFAULT_DIRECT_SOLVER_OPTIONS | {
        "snes_rtol": snes_rtol,
        "snes_atol": snes_atol,
        "snes_max_it": snes_max_it,
    }
    if mode == "full":
        options |= {"ksp_type": "gmres", "ksp_rtol": 1e-12, "ksp_atol": 0.0, "ksp_max_it": 200}
        options |= {"ksp_gmres_restart": 200}
    return options


def run_mode(mode: str, snes_rtol: float = 1e-10, snes_atol: float = 1e-13, snes_max_it: int = 40, **solve_kwargs):
    """Run wall_flap_simplified with the Jacobian of ``mode`` and the arguments ``solve_kwargs`` of its
    ``build_problem``, without Jacobian reuse. Returns the statistics of the run."""
    kwargs = solve_kwargs | MODES[mode]
    kwargs |= {"gamma_reassemble": None, "solver_options": solver_options(mode, snes_rtol, snes_atol, snes_max_it)}
    p = build_problem(**kwargs)
    if mode == "full":
        attach_exact_jacobian(p.newton, attach_fluid_ale_derivative(p.newton))
    return run_time_loop(
        p.domain, p.fields, p.forms, p.displacements, p.newton, p.qois, p.run, before_step=p.before_step
    )


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--mesh", default="data/meshes/wall_flap/mesh_quad.xdmf")
    parser.add_argument("--initial-state-dir", help="start from the latest checkpoint of another run; from rest if not")
    parser.add_argument("--t0", type=float, default=0.0, help="the time of the initial state")
    parser.add_argument("--mode", choices=list(MODES), default="full")
    parser.add_argument("--dt", type=float, default=0.001)
    parser.add_argument("--steps", type=int, default=50)
    parser.add_argument("--snes-rtol", type=float, default=1e-10)
    parser.add_argument("--snes-atol", type=float, default=1e-13)
    parser.add_argument("--snes-max-it", type=int, default=40)
    parser.add_argument("--out-dir", required=True)
    args = parser.parse_args()

    out = Path(args.out_dir)
    stem = out / args.mode
    if MPI.COMM_WORLD.rank == 0:
        out.mkdir(parents=True, exist_ok=True)
    MPI.COMM_WORLD.barrier()
    stats = run_mode(
        args.mode,
        snes_rtol=args.snes_rtol,
        snes_atol=args.snes_atol,
        snes_max_it=args.snes_max_it,
        mesh_path=args.mesh,
        T=args.t0 + args.steps * args.dt,
        dt_val=args.dt,
        output_path=f"{stem}.vtkhdf",
        qoi_path=f"{stem}_qoi.txt",
        newton_log_path=f"{stem}_newton.txt",
        initial_state_dir=args.initial_state_dir,
        absolute_theta_shift=0.05,  # theta = 0.55, as wall_flap_simplified.main
        max_quadrature_degree=5,
    )
    if MPI.COMM_WORLD.rank == 0:
        summary = {key: stats[key] for key in ("num_steps", "num_newton_iterations", "elapsed_time")}
        summary["iterations_per_step"] = list(stats["iterations_per_step"])
        with open(f"{stem}_stats.json", "w") as f:
            json.dump({"args": vars(args), "stats": summary}, f, indent=1, default=float)


if __name__ == "__main__":
    main()
