# Copyright (C) 2026 Ottar Hellan
#
# SPDX-License-Identifier: MIT

"""Newton against Anderson-accelerated Newton in ``fsi2_simplified``, at one Jacobian and time step.

Runs ``fsi2_simplified.solve`` with exact (MUMPS LU) linear solves, the Jacobian assembled in every iteration
and the residual assembled with lifting, as Anderson mixing needs, and writes the Newton iterations and Jacobian
assemblies of each step to ``<out-dir>/<name>.json``, with the residual norms of every iteration in the Newton
log next to it. ``--benchmark fsi1`` takes the parameters of the FSI1 benchmark (rho_s = 1e3, U_bar = 0.2), as a
pseudo-transient run from rest; ``fsi2`` those of FSI2. ``--jacobian`` is ``j0`` (the Jacobian with respect to
(v, p) alone), ``j0t`` (with the interface pressure traction terms) or ``ale`` (with the interface ALE terms on
the momentum rows), and ``--anderson-m 0``, the default, is plain Newton. ``--mixing`` is what Anderson combines
(``anderson_mixing``): ``residual``, the default, the residuals at the Newton results, or ``step``, the Newton
steps from them. ``--predict`` is the initial guess of
each step (``predict_displacements``): ``velocity``, the default, the displacements from dt * v_old; ``none``, the
previous step as it is; ``acceleration``, v extrapolated with the previous step's acceleration and the
displacements from it.

    mpirun -n 1 python -m xfsi_solver.scripts.anderson_fsi_comparison --benchmark fsi1 --dt 0.16 --T 3.2 \\
        --theta-shift 0.5 --jacobian j0 --anderson-m 2 --out-dir output/anderson
"""

import argparse
import json
from pathlib import Path

from mpi4py import MPI

from xfsi_solver.petsc_options.fsi2d import DEFAULT_DIRECT_SOLVER_OPTIONS
from xfsi_solver.solvers import fsi2_simplified

BENCHMARKS = {
    "fsi1": {"rho_s": 1.0e3, "mu_s": 5.0e5, "U_bar": 0.2},
    "fsi2": {"rho_s": 1.0e4, "mu_s": 5.0e5, "U_bar": 1.0},
}
JACOBIANS = {
    "j0": {},
    "j0t": {"interface_pressure_traction_jacobian": True},
    "ale": {"interface_ale": True, "interface_ale_quadrature_degree": 2, "interface_ale_rows": ("momentum",)},
}
PREDICTIONS = {"velocity": True, "none": False, "acceleration": "acceleration"}


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--benchmark", choices=BENCHMARKS, default="fsi1")
    parser.add_argument("--jacobian", choices=JACOBIANS, default="j0")
    parser.add_argument("--anderson-m", type=int, default=0, help="depth of the Anderson mixing; 0 is plain Newton")
    parser.add_argument(
        "--mixing", choices=fsi2_simplified.ANDERSON_MIXING, default="residual", help="what Anderson combines"
    )
    parser.add_argument("--dt", type=float, default=0.16)
    parser.add_argument("--T", type=float, default=3.2, help="end time")
    parser.add_argument(
        "--theta-shift", type=float, help="absolute theta shift, 0.5 for backward Euler; by default the solver's"
    )
    parser.add_argument("--predict", choices=PREDICTIONS, default="velocity", help="initial guess of each step")
    parser.add_argument("--atol", type=float, default=1.0e-10, help="snes_atol")
    parser.add_argument("--max-it", type=int, default=50, help="snes_max_it")
    parser.add_argument("--mesh", default="data/meshes/fsi2/mesh_sec.xdmf")
    parser.add_argument("--initial-state-dir", help="start from the latest checkpoint in this directory")
    parser.add_argument("--out-dir", default="output/anderson")
    args = parser.parse_args()

    name = f"{args.benchmark}_dt{args.dt:g}_T{args.T:g}_{args.jacobian}_m{args.anderson_m}"
    if args.anderson_m and args.mixing != "residual":
        name += f"_mix-{args.mixing}"
    if args.predict != "velocity":
        name += f"_predict-{args.predict}"
    out = Path(args.out_dir)
    solver_options = DEFAULT_DIRECT_SOLVER_OPTIONS | {"snes_atol": args.atol, "snes_max_it": args.max_it}
    result = fsi2_simplified.solve(
        mesh_path=args.mesh,
        T=args.T,
        dt_val=args.dt,
        output_path=str(out / f"{name}.vtkhdf"),
        qoi_path=str(out / f"{name}_qoi.txt"),
        newton_log_path=str(out / f"{name}_newton.txt"),
        output_every=10**9,
        initial_state_dir=args.initial_state_dir,
        absolute_theta_shift=args.theta_shift,
        solver_options=solver_options,
        gamma_reassemble=None,
        skip_dirichlet_lifting=False,
        max_quadrature_degree=5,
        anderson_m=args.anderson_m or None,
        anderson_mixing=args.mixing,
        predict_displacements=PREDICTIONS[args.predict],
        **BENCHMARKS[args.benchmark],
        **JACOBIANS[args.jacobian],
    )
    if MPI.COMM_WORLD.rank == 0:
        summary = {"args": vars(args)} | {
            key: result[key]
            for key in ("elapsed_time", "num_steps", "num_newton_iterations", "num_assemblies", "iterations_per_step")
        }
        (out / f"{name}.json").write_text(json.dumps(summary, indent=1))
        print(f"{name}: {result['num_newton_iterations']} iterations, {result['elapsed_time']:.1f} s")


if __name__ == "__main__":
    main()
