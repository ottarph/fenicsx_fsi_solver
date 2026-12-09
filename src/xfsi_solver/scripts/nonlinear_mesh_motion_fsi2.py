# Copyright (C) 2026 Ottar Hellan
#
# SPDX-License-Identifier: MIT

"""FSI2 with the stiffened harmonic mesh motion, solved exactly or by one Newton step in every update of the
displacements, to compare the convergence of the FSI Newton iteration between the two.

    mpirun -n 8 python -m xfsi_solver.scripts.nonlinear_mesh_motion_fsi2 --variant exact --T 12 \\
        --run-name spinup --snapshot-times 12
    mpirun -n 8 python -m xfsi_solver.scripts.nonlinear_mesh_motion_fsi2 --variant one_step --T 13 \\
        --run-name one_step --initial-state-dir output/nonlinear_mm/spinup/snapshots/t12.0000

Each run writes to ``output/nonlinear_mm/<run name>/``: the QoIs, the Newton log of the FSI iteration, the log of
every mesh motion solve (``mesh_motion.txt``, for the stiffened variants), checkpoints and snapshots.
``--variant biharmonic`` runs the default linear mesh motion, the mixed biharmonic one, for comparison.
"""

import argparse
import functools
from pathlib import Path

from xfsi_solver.mesh_motion import (
    NONLINEAR_EXACT_OPTIONS,
    NONLINEAR_ONE_STEP_OPTIONS,
    biharmonic_mixed_mesh_motion,
    stiffened_harmonic_mesh_motion,
)
from xfsi_solver.solvers.fsi2_simplified import solve

VARIANTS = {"exact": NONLINEAR_EXACT_OPTIONS, "one_step": NONLINEAR_ONE_STEP_OPTIONS, "biharmonic": None}


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--variant", choices=list(VARIANTS), required=True)
    parser.add_argument("--run-name", required=True)
    parser.add_argument("--T", type=float, required=True)
    parser.add_argument("--dt", type=float, default=0.0025)
    parser.add_argument("--alpha", type=float, default=1.0, help="the exponent of the stiffening by J")
    parser.add_argument("--beta", type=float, default=0.0, help="the exponent of the stiffening by cell volume")
    parser.add_argument(
        "--jacobian-every",
        type=int,
        default=0,
        help="assemble the mesh motion Jacobian only in the first solve of every this many steps; 0 for always",
    )
    parser.add_argument("--gamma-reassemble", type=float, default=0.05, help="negative for none (reassemble always)")
    parser.add_argument("--mesh", default="data/meshes/fsi2/mesh_sec.xdmf")
    parser.add_argument("--initial-state-dir", help="start from the latest checkpoint in this directory")
    parser.add_argument("--restart", action="store_true", help="continue from the latest checkpoint of this run")
    parser.add_argument("--snapshot-times", type=float, nargs="*", default=[])
    parser.add_argument("--checkpoint-every", type=int, default=400)
    parser.add_argument("--max-quadrature-degree", type=int, default=5, help="of the FSI forms")
    args = parser.parse_args()

    run_dir = Path("output/nonlinear_mm") / args.run_name
    if args.variant == "biharmonic":
        mesh_motion_type = biharmonic_mixed_mesh_motion
    else:
        mesh_motion_type = functools.partial(
            stiffened_harmonic_mesh_motion,
            alpha=args.alpha,
            beta=args.beta,
            log_path=run_dir / "mesh_motion.txt",
            jacobian_every=args.jacobian_every or None,
        )
    solve(
        mesh_path=args.mesh,
        T=args.T,
        dt_val=args.dt,
        output_path=str(run_dir / "output.vtkhdf"),
        output_every=None,
        qoi_path=str(run_dir / "qoi.txt"),
        newton_log_path=str(run_dir / "newton.txt"),
        checkpoint_dir=str(run_dir / "checkpoints"),
        checkpoint_every=args.checkpoint_every,
        snapshot_dir=str(run_dir / "snapshots") if args.snapshot_times else None,
        snapshot_times=args.snapshot_times,
        restart=args.restart,
        initial_state_dir=args.initial_state_dir,
        gamma_reassemble=None if args.gamma_reassemble < 0 else args.gamma_reassemble,
        max_quadrature_degree=args.max_quadrature_degree,
        mesh_motion_type=mesh_motion_type,
        mesh_motion_options=VARIANTS[args.variant],
    )


if __name__ == "__main__":
    main()
