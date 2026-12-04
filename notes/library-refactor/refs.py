"""Reference runs of the solvers touched by the refactor, and their comparison.

    python refs.py run <out_dir> <config>      # one configuration (called through mpirun by `all`)
    python refs.py all <out_dir> [--3d] [-j N]  # every configuration, N at a time
    python refs.py compare <ref_dir> <new_dir>

Each configuration writes <config>_qoi.txt, <config>_newton.txt (wall time column dropped) and
<config>_stdout.txt (the "Solver setup" summary, without timing lines). compare diffs them bitwise.
"""

import argparse
import json
import os
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

FSI2 = "data/meshes/fsi2/mesh_sec_coarse.xdmf"
FSI3 = "data/meshes/fsi3d/mesh_sec_coarse.xdmf"
DT2 = 0.0025
DT3 = 0.004

# name -> (module, ranks, kwargs as a python expression evaluated after imports)
CONFIGS = {
    # fsi2_simplified
    "s_direct": ("fsi2_simplified", 1, "dict(mesh_path=FSI2, T=4*DT2, dt_val=DT2)"),
    "s_production": (
        "fsi2_simplified",
        2,
        "dict(mesh_path=FSI2, T=4*DT2, dt_val=DT2, solver_options=d2.MUMPS_ON_SOLID, requires_v_sub_IS=True,"
        " interface_ale=True, interface_ale_quadrature_degree=2, interface_ale_rows=('momentum',),"
        " max_quadrature_degree=5)",
    ),
    "s_iterative": (
        "fsi2_simplified",
        1,
        "dict(mesh_path=FSI2, T=4*DT2, dt_val=DT2, solver_options=d2.DEFAULT_ITERATIVE_SOLVER_OPTIONS)",
    ),
    "s_ale_iterative": (
        "fsi2_simplified",
        1,
        "dict(mesh_path=FSI2, T=3*DT2, dt_val=DT2, solver_options=d2.DEFAULT_ITERATIVE_SOLVER_OPTIONS,"
        " interface_ale=True)",
    ),
    "s_traction": (
        "fsi2_simplified",
        1,
        "dict(mesh_path=FSI2, T=3*DT2, dt_val=DT2, interface_pressure_traction_jacobian=True,"
        " interface_pressure_traction_quadrature_degree=2)",
    ),
    "s_mr3": (
        "fsi2_simplified",
        1,
        "dict(mesh_path=FSI2, T=3*DT2, dt_val=DT2, solid_material='mooney_rivlin_3',"
        " mooney_rivlin_3=materials.MR3_FSI2_MATCHED, max_quadrature_degree=5)",
    ),
    "s_nopredict_lift_noreuse": (
        "fsi2_simplified",
        1,
        "dict(mesh_path=FSI2, T=3*DT2, dt_val=DT2, predict_displacements=False, skip_dirichlet_lifting=False,"
        " gamma_reassemble=None, mesh_motion_type=mm.harmonic_mesh_motion)",
    ),
    "s_blockatol": (
        "fsi2_simplified",
        1,
        "dict(mesh_path=FSI2, T=3*DT2, dt_val=DT2, snes_atol_momentum=1e-9, snes_atol_mass=1e-9,"
        " relative_theta_shift=1.0, nu_s=0.3)",
    ),
    # fsi2_incompressible
    "i_direct": ("fsi2_incompressible", 1, "dict(mesh_path=FSI2, T=4*DT2, dt_val=DT2)"),
    "i_mumps_on_solid": (
        "fsi2_incompressible",
        2,
        "dict(mesh_path=FSI2, T=3*DT2, dt_val=DT2, solver_options=d2.MUMPS_ON_SOLID, requires_v_sub_IS=True,"
        " interface_ale=True)",
    ),
    "i_iterative": (
        "fsi2_incompressible",
        1,
        "dict(mesh_path=FSI2, T=3*DT2, dt_val=DT2, solver_options=d2.DEFAULT_ITERATIVE_SOLVER_OPTIONS)",
    ),
    "i_outlet": (
        "fsi2_incompressible",
        1,
        "dict(mesh_path=FSI2, T=4*DT2, dt_val=DT2, outlet_pressure=5000.0, outlet_pressure_ramp=2*DT2,"
        " interface_pressure_traction_jacobian=True)",
    ),
    # 3d
    "t_direct": ("threeDfsi_simplified", 4, "dict(mesh_path=FSI3, T=2*DT3, dt_val=DT3)"),
    "t_mumps_on_solid_ale": (
        "threeDfsi_simplified",
        4,
        "dict(mesh_path=FSI3, T=2*DT3, dt_val=DT3, solver_options=d3.MUMPS_ON_SOLID, requires_v_sub_IS=True,"
        " interface_ale=True, interface_ale_rows=('momentum',))",
    ),
}
# The research mode of the exact Jacobian, through scripts/incompressible_pressure_fsi2
RESEARCH = ["r_full", "r_interface_ale"]


def run(out_dir: Path, name: str) -> None:
    import numpy as np  # noqa: F401
    from mpi4py import MPI

    from xfsi_solver.fsi import materials  # noqa: F401
    from xfsi_solver import mesh_motion as mm  # noqa: F401
    from xfsi_solver.petsc_options import fsi2d as d2, fsi3d as d3  # noqa: F401

    out_dir.mkdir(parents=True, exist_ok=True)
    qoi = out_dir / f"{name}_qoi.txt"
    newton = out_dir / f"{name}_newton.txt"
    if name in RESEARCH:
        stats, records = research(name.removeprefix("r_"), out_dir, name, qoi, newton)
    else:
        module_name, _, expr = CONFIGS[name]
        module = __import__(f"xfsi_solver.solvers.{module_name}", fromlist=["solve"])
        kwargs = eval(expr)
        stats = module.solve(
            output_path=str(out_dir / f"{name}.vtkhdf"), qoi_path=str(qoi), newton_log_path=str(newton), **kwargs
        )
        records = None
    if MPI.COMM_WORLD.rank == 0:
        stats = {k: v for k, v in stats.items() if k not in ("elapsed_time", "step_times")}
        with open(out_dir / f"{name}_stats.json", "w") as f:
            json.dump({"stats": stats, "records": records}, f, indent=1, default=float)


def research(mode, out_dir, name, qoi, newton):
    """The configuration of tests/test_incompressible_pressure_fsi2.run, with an outlet pressure."""
    from xfsi_solver.scripts import incompressible_pressure_fsi2 as script

    records = []
    recorder = script.PressureRecorder(records, (2, 3), at_iteration=1)
    if hasattr(script, "run_mode"):  # after the refactor
        stats = script.run_mode(
            mode, recorder, mesh_path=FSI2, T=3 * DT2, dt_val=DT2, output_path=str(out_dir / f"{name}.vtkhdf"),
            qoi_path=str(qoi), newton_log_path=str(newton),
            solver_options=script.solver_options(mode, snes_rtol=1e-10, snes_max_it=30, snes_atol=1e-13),
            gamma_reassemble=None, outlet_pressure=5000.0,
        )
    else:
        stats = script.solve(
            mesh_path=FSI2, T=3 * DT2, dt_val=DT2, output_path=str(out_dir / f"{name}.vtkhdf"),
            qoi_path=str(qoi), newton_log_path=str(newton),
            solver_options=script.solver_options(mode, snes_rtol=1e-10, snes_max_it=30, snes_atol=1e-13),
            gamma_reassemble=None, outlet_pressure=5000.0, **script.MODES[mode], jacobian_callback=recorder,
        )
    return stats, records


def run_all(out_dir: Path, three_d: bool, jobs: int, only=None) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    names = [n for n in CONFIGS if three_d or not n.startswith("t_")] + RESEARCH
    if only:
        names = [n for n in names if n in only]
    env = os.environ | {"OMP_NUM_THREADS": "1", "OPENBLAS_NUM_THREADS": "1"}

    def one(name):
        ranks = CONFIGS[name][1] if name in CONFIGS else 1
        cmd = ["timeout", "1800", "mpirun", "-n", str(ranks), ".venv/bin/python", "-u", __file__, "run", str(out_dir), name]
        with open(out_dir / f"{name}_stdout_raw.txt", "w") as f:
            result = subprocess.run(cmd, stdout=f, stderr=subprocess.STDOUT, env=env)
        raw = (out_dir / f"{name}_stdout_raw.txt").read_text().splitlines()
        keep = [
            line
            for line in raw
            if not any(s in line for s in ("Elapsed time", "Time per step", "Linear iterations per solve", "step time"))
            and "pressure terms at step" not in line
        ]
        (out_dir / f"{name}_stdout.txt").write_text("\n".join(keep) + "\n")
        print(f"{name}: exit {result.returncode}", flush=True)
        return result.returncode

    with ThreadPoolExecutor(jobs) as pool:
        codes = list(pool.map(one, names))
    print("FAILED" if any(codes) else "ALL OK", flush=True)


def strip_newton(path: Path) -> list[str]:
    lines = path.read_text().splitlines()
    out = []
    for line in lines:
        if line.startswith("#"):
            out.append(line)
            continue
        cols = line.split()
        del cols[3]  # the wall time
        out.append(" ".join(cols))
    return out


def flatten(obj) -> list:
    if isinstance(obj, dict):
        return [y for k in sorted(obj) for y in [k] + flatten(obj[k])]
    if isinstance(obj, list):
        return [y for x in obj for y in flatten(x)]
    return [obj]


def compare(ref: Path, new: Path) -> int:
    bad = 0
    for path in sorted(ref.glob("*_qoi.txt")):
        name = path.name.removesuffix("_qoi.txt")
        if not (new / path.name).exists():
            print(f"{name}: MISSING")
            bad += 1
            continue
        diffs = []
        if path.read_text() != (new / path.name).read_text():
            diffs.append("qoi")
        if strip_newton(ref / f"{name}_newton.txt") != strip_newton(new / f"{name}_newton.txt"):
            diffs.append("newton")
        a, b = json.loads((ref / f"{name}_stats.json").read_text()), json.loads((new / f"{name}_stats.json").read_text())
        # Statistics the refactored solvers added are not in the reference
        b["stats"] = {k: v for k, v in b["stats"].items() if k in a["stats"]}
        if a != b:
            # 3d runs on 4 ranks: MUMPS in parallel leaves round-off differences between identical runs
            fa, fb = flatten(a), flatten(b)
            rel = max(
                (abs(x - y) / max(abs(x), abs(y), 1e-300) for x, y in zip(fa, fb) if isinstance(x, float)), default=0
            )
            if len(fa) != len(fb) or [type(x) for x in fa] != [type(x) for x in fb] or rel > 1e-12:
                diffs.append("stats")
            else:
                print(f"{name}: stats agree to rel {rel:.1e}")
        added = ("  Time stepping:", "  Fluid:")
        new_stdout = [l for l in (new / f"{name}_stdout.txt").read_text().splitlines() if not l.startswith(added)]
        ref_stdout = [l for l in (ref / f"{name}_stdout.txt").read_text().splitlines() if not l.startswith(added)]
        if new_stdout != ref_stdout:
            diffs.append("stdout")
        print(f"{name}: {'IDENTICAL' if not diffs else 'DIFFERS in ' + ', '.join(diffs)}")
        bad += bool(diffs)
    return bad


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("cmd")
    parser.add_argument("a")
    parser.add_argument("b", nargs="?")
    parser.add_argument("--3d", dest="three_d", action="store_true")
    parser.add_argument("-j", type=int, default=4)
    parser.add_argument("--only", nargs="*")
    args = parser.parse_args()
    if args.cmd == "run":
        run(Path(args.a), args.b)
    elif args.cmd == "all":
        run_all(Path(args.a), args.three_d, args.j, args.only)
    else:
        sys.exit(compare(Path(args.a), Path(args.b)))
