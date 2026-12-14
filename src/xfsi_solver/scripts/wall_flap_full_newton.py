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
- ``partitioned_multiplicative``, ``partitioned_additive``: J_0, solved not by LU but by one sweep of a fieldsplit
  into the fluid unknowns (v on the fluid nodes off the interface, and p) and the solid ones (v on the solid nodes,
  with the interface), each by MUMPS LU, with ``ksp_type`` preonly (:func:`set_partitioned_split`). Each Newton
  iteration is then one iteration of a partitioned scheme on the linearized problem: multiplicative, the fluid
  with the interface velocity held, then the solid with the fluid's residual, as Dirichlet-Neumann (block
  Gauss-Seidel); additive, both from the same iterate (block Jacobi). Iterated to the Newton tolerance, it is a
  strongly coupled partitioned scheme.
- ``partitioned_loose``: one multiplicative sweep per time step and no more (SNES ``ksponly``), from the
  predicted displacements: a loosely coupled, staggered scheme, which does not solve the monolithic problem.

- ``full_jacobian``: the full Jacobian with the mesh motion unknowns, assembled
  (``xfsi_solver.research.full_jacobian``), by MUMPS LU (``--full-pc lu``, the exact Newton step, as ``full``)
  or a fieldsplit in groups of v_s, w (the mesh motion), v_f and p (``--full-pc multiplicative|additive``,
  ``--splits``, by default v_s, then w, then (v_f, p)), with blocks left out (``--drop``) and the derivative
  through the interface values or the interior mesh motion left out (``--no-interface-ale``,
  ``--no-mesh-ale``).

The iterations of the partitioned modes can be accelerated (``--acceleration``, :class:`SweepAcceleration`) by
Aitken's dynamic relaxation or by Anderson acceleration, both applied to the update of each sweep, on all of
(v, p), across the iterations of a time step.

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

import dolfinx
import numpy as np
from mpi4py import MPI
from petsc4py import PETSc

from xfsi_solver.fsi.time_loop import run_time_loop
from xfsi_solver.petsc_options.fsi2d import DEFAULT_DIRECT_SOLVER_OPTIONS
from xfsi_solver.research.exact_jacobian import attach_exact_jacobian, attach_fluid_ale_derivative
from xfsi_solver.research.full_jacobian import attach_full_jacobian
from xfsi_solver.solvers.wall_flap_simplified import build_problem

# The keyword arguments of wall_flap_simplified.build_problem for each Jacobian; "full" also gets the exact
# Jacobian of xfsi_solver.research.exact_jacobian, whose preconditioner matrix needs all interface ALE terms.
MODES = {
    "J_0": {},
    "interface_ale": {"interface_ale": True, "interface_ale_quadrature_degree": 2, "interface_ale_rows": ("momentum",)},
    "interface_ale_full": {"interface_ale": True},
    "full": {"interface_ale": True},
    "partitioned_multiplicative": {},
    "partitioned_additive": {},
    "partitioned_loose": {},
    "full_jacobian": {},
}
PARTITIONED = {
    "partitioned_multiplicative": PETSc.PC.CompositeType.MULTIPLICATIVE,
    "partitioned_loose": PETSc.PC.CompositeType.MULTIPLICATIVE,
    "partitioned_additive": PETSc.PC.CompositeType.ADDITIVE,
}
# MUMPS LU on each block of the partitioned split, as on the whole system in the other modes
BLOCK_OPTIONS = {
    key: DEFAULT_DIRECT_SOLVER_OPTIONS[key] for key in ("ksp_type", "pc_type", "pc_factor_mat_solver_type")
}
BLOCK_OPTIONS["mat_mumps_cntl_1"] = DEFAULT_DIRECT_SOLVER_OPTIONS["mat_mumps_cntl_1"]


def set_partitioned_split(newton, composite_type) -> None:
    """Solve the Newton system of ``newton``, a monolithic (v, p) Jacobian, by one sweep of a fieldsplit into the
    fluid unknowns ("fluid": v on the nodes of the fluid cells off the interface, and p) and the solid ones ("solid":
    v on the nodes of the solid cells, with the interface), in this order, each by MUMPS LU, combined by
    ``composite_type`` (``PETSc.PC.CompositeType``)."""
    if newton.kind is not None:
        raise ValueError("the partitioned split needs a monolithic Jacobian: no interface ALE, no fieldsplit options")
    domain, V, problem = newton.domain, newton.fields.V, newton.problem
    comm = domain.mesh.comm
    bs = V.dofmap.index_map_bs
    num_owned_nodes = V.dofmap.index_map.size_local
    solid_nodes = dolfinx.fem.locate_dofs_topological(
        V, domain.mesh.topology.dim, domain.cell_tags.find(domain.solid_tag)
    )
    solid_nodes = solid_nodes[solid_nodes < num_owned_nodes]
    in_solid = np.zeros(bs * num_owned_nodes, dtype=bool)
    in_solid[(bs * solid_nodes[:, None] + np.arange(bs)).ravel()] = True
    # The owned rows of each rank are [v | p] from its first row on
    offsets, _ = problem.b.getAttr("_blocks")
    first = problem.A.getOwnershipRange()[0]
    rows_solid = first + np.flatnonzero(in_solid)
    rows_fluid = np.concatenate([first + np.flatnonzero(~in_solid), first + np.arange(offsets[1], offsets[-1])])
    is_fluid = PETSc.IS().createGeneral(rows_fluid.astype(PETSc.IntType), comm=comm)
    is_solid = PETSc.IS().createGeneral(rows_solid.astype(PETSc.IntType), comm=comm)

    opts = PETSc.Options()
    prefix = problem.solver.getOptionsPrefix()
    for split in ("fluid", "solid"):
        for key, value in BLOCK_OPTIONS.items():
            opts[f"{prefix}fieldsplit_{split}_{key}"] = value
    ksp = problem.solver.getKSP()
    ksp.setType("preonly")
    pc = ksp.getPC()
    pc.setType("fieldsplit")
    pc.setFieldSplitType(composite_type)
    pc.setFieldSplitIS(("fluid", is_fluid), ("solid", is_solid))


class SweepAcceleration:
    """Accelerate the fixed-point iteration x_{k+1} = x_k - Y_k of a partitioned sweep, Y_k = P^{-1} F(x_k), by
    changing the update Y_k in place before the Newton solver applies it (it wraps the solver's post-solve hook).
    The history starts again at every time step.

    - ``"aitken"``: Y_k becomes omega_k Y_k with omega_0 = ``omega_0`` and Aitken's dynamic relaxation
      omega_k = -omega_{k-1} Y_{k-1}.(Y_k - Y_{k-1}) / |Y_k - Y_{k-1}|^2, from the sweeps' own updates.
    - ``"anderson"``: Anderson acceleration (type II) of depth ``depth``, without damping: with the differences
      dY_i = Y_{i+1} - Y_i and dX_i = x_{i+1} - x_i of the last ``depth`` iterates, gamma minimizes
      |Y_k - dY gamma|, and Y_k becomes Y_k + (dX - dY) gamma.

    The Dirichlet rows stay exact: their update is the same in every sweep after the first, where omega_0 = 1
    and Anderson has no history.
    """

    def __init__(self, newton, kind: str, depth: int = 5, omega_0: float = 1.0):
        if kind not in ("aitken", "anderson"):
            raise ValueError(f"unknown acceleration {kind!r}")
        self.kind, self.depth, self.omega_0 = kind, depth, omega_0
        self.snes = newton.solver
        self._apply_update = newton._post_velocity_solve_update
        self.snes.getKSP().setPostSolve(self._post_solve)
        self.omegas: list[float] = []  # the omega of every sweep, for Aitken
        self._history: list[tuple[PETSc.Vec | None, PETSc.Vec]] = []  # (x_i, Y_i), Y_i the sweep's own update
        self._omega = omega_0

    def _post_solve(self, ksp: PETSc.KSP, b: PETSc.Vec, x: PETSc.Vec) -> None:
        if self.snes.getIterationNumber() == 0:
            for vecs in self._history:
                for vec in vecs:
                    if vec is not None:
                        vec.destroy()
            self._history.clear()
            self._omega = self.omega_0
        Y = x.copy()
        if self.kind == "aitken":
            if self._history:
                Y_old = self._history.pop()[1]
                dY = Y - Y_old
                dY_dY = dY.dot(dY)
                if dY_dY > 0.0:
                    self._omega = -self._omega * Y_old.dot(dY) / dY_dY
                dY.destroy()
                Y_old.destroy()
            x.scale(self._omega)
            self.omegas.append(self._omega)
            self._history.append((None, Y))
        else:
            self._history.append((self.snes.getSolution().copy(), Y))
            history = self._history[-(self.depth + 1) :]
            if len(history) > 1:
                dX = [b_[0] - a_[0] for a_, b_ in zip(history[:-1], history[1:], strict=True)]
                dY = [b_[1] - a_[1] for a_, b_ in zip(history[:-1], history[1:], strict=True)]
                gram = np.array([[u.dot(w) for w in dY] for u in dY])
                rhs = np.array([u.dot(Y) for u in dY])
                gamma = np.linalg.lstsq(gram, rhs, rcond=1e-12)[0]
                for g, dx, dy in zip(gamma, dX, dY, strict=True):
                    x.axpy(g, dx)
                    x.axpy(-g, dy)
                for vec in dX + dY:
                    vec.destroy()
            while len(self._history) > self.depth + 1:
                for vec in self._history.pop(0):
                    vec.destroy()
        self._apply_update(ksp, b, x)


def solver_options(mode: str, snes_rtol: float = 1e-10, snes_atol: float = 1e-13, snes_max_it: int = 40) -> dict:
    """The PETSc options of the runs: MUMPS LU and the same SNES settings in every mode, and for the full
    Jacobian GMRES to a tight tolerance with the interface-ALE matrix factored as the preconditioner."""
    options = DEFAULT_DIRECT_SOLVER_OPTIONS | {
        "snes_rtol": snes_rtol,
        "snes_atol": snes_atol,
        "snes_max_it": snes_max_it,
    }
    if mode == "partitioned_loose":
        options |= {"snes_type": "ksponly"}
    if mode == "full":
        options |= {"ksp_type": "gmres", "ksp_rtol": 1e-12, "ksp_atol": 0.0, "ksp_max_it": 200}
        options |= {"ksp_gmres_restart": 200}
    return options


def run_mode(
    mode: str,
    snes_rtol: float = 1e-10,
    snes_atol: float = 1e-13,
    snes_max_it: int = 40,
    acceleration: str | None = None,
    anderson_depth: int = 5,
    full_jacobian: dict | None = None,
    **solve_kwargs,
):
    """Run wall_flap_simplified with the Jacobian of ``mode`` and the arguments ``solve_kwargs`` of its
    ``build_problem``, without Jacobian reuse, and for a partitioned mode the ``acceleration`` of its sweeps
    ("aitken", "anderson" or None), and for ``full_jacobian`` the keyword arguments ``full_jacobian`` of
    ``FullJacobian``. Returns the statistics of the run."""
    kwargs = solve_kwargs | MODES[mode]
    kwargs |= {"gamma_reassemble": None, "solver_options": solver_options(mode, snes_rtol, snes_atol, snes_max_it)}
    p = build_problem(**kwargs)
    if mode == "full":
        attach_exact_jacobian(p.newton, attach_fluid_ale_derivative(p.newton))
    if mode in PARTITIONED:
        set_partitioned_split(p.newton, PARTITIONED[mode])
    if mode == "full_jacobian":
        attach_full_jacobian(p.newton, attach_fluid_ale_derivative(p.newton), **(full_jacobian or {}))
    if acceleration is not None:
        if mode not in PARTITIONED and mode != "full_jacobian":
            raise ValueError("acceleration is for the partitioned modes")
        SweepAcceleration(p.newton, acceleration, depth=anderson_depth)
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
    parser.add_argument("--acceleration", choices=["aitken", "anderson"], help="of the partitioned sweeps")
    parser.add_argument("--anderson-depth", type=int, default=5)
    parser.add_argument("--full-pc", choices=["lu", "multiplicative", "additive"], default="lu")
    parser.add_argument("--splits", default="v_s/w/v_f,p", help="the splits of --full-pc, in order")
    parser.add_argument("--drop", action="append", default=[], help="a block row:col to leave out, e.g. v_s:v_f")
    parser.add_argument("--no-interface-ale", action="store_true")
    parser.add_argument("--no-mesh-ale", action="store_true")
    parser.add_argument(
        "--lag",
        help="the splits to factorize only once, comma-separated by name (v_f_p for v_f,p), or none; "
        "by default the split w, if there is one, whose block is constant",
    )
    parser.add_argument("--label", help="the name of the outputs, instead of the mode's")
    parser.add_argument("--out-dir", required=True)
    args = parser.parse_args()

    out = Path(args.out_dir)
    name = args.label or (args.mode if args.acceleration is None else f"{args.mode}_{args.acceleration}")
    stem = out / name
    full_jacobian = {
        "pc": args.full_pc,
        "splits": tuple(tuple(split.split(",")) for split in args.splits.split("/")),
        "drop": [tuple(block.split(":")) for block in args.drop],
        "interface_ale": not args.no_interface_ale,
        "mesh_ale": not args.no_mesh_ale,
    }
    if args.lag is not None:
        full_jacobian["lag"] = () if args.lag == "none" else tuple(args.lag.split(","))
    if MPI.COMM_WORLD.rank == 0:
        out.mkdir(parents=True, exist_ok=True)
    MPI.COMM_WORLD.barrier()
    stats = run_mode(
        args.mode,
        snes_rtol=args.snes_rtol,
        snes_atol=args.snes_atol,
        snes_max_it=args.snes_max_it,
        acceleration=args.acceleration,
        anderson_depth=args.anderson_depth,
        full_jacobian=full_jacobian if args.mode == "full_jacobian" else None,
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
