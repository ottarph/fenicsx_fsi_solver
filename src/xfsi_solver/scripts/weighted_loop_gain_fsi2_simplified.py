# Copyright (C) 2026 Ottar Hellan
#
# SPDX-License-Identifier: MIT

"""Norms of the loop gain K of fsi2_simplified in norms on the interface velocity weighted by the distance to the
beam's tip corners, against its spectral radius.

    python -m xfsi_solver.scripts.weighted_loop_gain_fsi2_simplified --mesh MESH --initial-state-dir DIR --t0 T0 \\
        --mesh-motion harmonic --out-dir OUT

Newton's error with an approximate Jacobian B obeys e_(k+1) = -B^-1 D e_k near the solution, D = J - B (see
``xfsi_solver.scripts.loop_gain_fsi2_simplified``). D depends on v only through its interface values v_i, so the
nonzero eigenvalues of B^-1 D are those of K = P_i B^-1 D R_i, the map from v_i to the v_i of the next error (R_i
puts interface values into v, P_i takes them out). This script builds K as a dense matrix, one product with D and
one solve with B per interface dof, after one time step from the given state, and computes:

- its eigenvalues (and, as a check, the dominant ones of B^-1 D by SLEPc on the whole system);
- ||K|| = max ||K x||_G / ||x||_G for Gram matrices G of norms on v_i:
  - ``l2``: the Euclidean norm of the nodal values;
  - ``L2_beta``: int_Gamma (r / L)^(2 beta) |v|^2 ds, the interface L2 norm weighted by the distance r to the
    nearest of ``--corners`` (the tip corners by default; in the reference configuration), L = ``--length``;
  - ``H1_beta``: min over extensions w of v into the whole domain of
    int_Omega (r / L)^(2 beta) |grad w|^2 dx + (1 / L) int_Gamma |v|^2 ds, a weighted H^(1/2)-type trace norm (the
    Schur complement onto v_i of the weighted Dirichlet form).

rho(K) <= ||K||_G in every norm, so a norm in which ||K|| stays close to rho(K) and does not grow under mesh
refinement is a candidate for a uniform bound; a growing rho(K) rules out a uniform bound in every norm.
A start state from another mesh motion (the settled states are biharmonic) has its fluid mesh moved to this one's
in the first step, a mesh velocity of that jump over dt; ``--step`` analyses a later step, and ``--linesearch``
damps Newton through the jump. ``--extension`` instead keeps the run's state and B and applies D with another
extension E: Newton's loop gain at that state for an incremental mesh motion of that type. Runs on one rank only.
Writes ``analysis.json`` and ``loop_gain.npz`` (K of each approximation, and the coordinates and indices of the
interface dofs) to ``--out-dir``.
"""

import argparse
import json
import types
from pathlib import Path

import dolfinx
import dolfinx.fem.petsc
import numpy as np
import scipy.linalg
import scipy.sparse.linalg
import ufl
from mpi4py import MPI
from petsc4py import PETSc

from xfsi_solver.mesh_motion.problem import default_mesh_motion_solver_options
from xfsi_solver.petsc_options.fsi2d import DEFAULT_DIRECT_SOLVER_OPTIONS
from xfsi_solver.scripts.loop_gain_fsi2_simplified import (
    APPROXIMATIONS,
    MESH_MOTIONS,
    _InverseTimes,
    dominant_eigenvalues,
    loop_gain_operators,
    release,
)
from xfsi_solver.solvers.fsi2_simplified import PHYSICAL_MARKERS, solve

TIP_CORNERS = ((0.6, 0.19), (0.6, 0.21))
BETAS = (-0.4, -0.2, 0.0, 0.2, 0.4, 0.6, 0.8)


def interface_columns(state) -> np.ndarray:
    """The unrolled indices in v of the interface dofs that are not Dirichlet dofs, sorted."""
    bc_dofs = np.concatenate([bc.dof_indices()[0] for bc in state.bcs])
    return np.setdiff1d(np.unique(state.interface_v), bc_dofs)


def loop_gain_matrix(B: PETSc.Mat, D: PETSc.Mat, columns: np.ndarray) -> np.ndarray:
    """K = P_i B^-1 D R_i, dense, for the interface dofs ``columns`` (serial)."""
    context = _InverseTimes(B, D)
    x, y = B.createVecs()
    K = np.empty((len(columns), len(columns)))
    for j, column in enumerate(columns):
        x.zeroEntries()
        x.setValue(int(column), 1.0)
        x.assemble()
        context.mult(None, x, y)
        K[:, j] = y.getArray(readonly=True)[columns]
    for obj in (x, y):
        obj.destroy()
    context.release()
    return K


def extension_state(state, extension, solver_options=None):
    """A copy of ``state`` whose mesh motion is a new one of type ``extension`` (a function of
    ``xfsi_solver.mesh_motion``), on a new u_f with its own Dirichlet values on the same dofs, the whole fluid
    boundary, as fsi2_simplified sets them: for applying D with another extension E at the same state.
    ``solver_options`` are those of the mesh motion (None: its defaults)."""
    U_f = state.U_f
    fluid_mesh = U_f.mesh
    fluid_mesh.topology.create_connectivity(fluid_mesh.topology.dim - 1, fluid_mesh.topology.dim)
    facets = dolfinx.mesh.exterior_facet_indices(fluid_mesh.topology)
    dofs = dolfinx.fem.locate_dofs_topological(U_f, fluid_mesh.topology.dim - 1, facets)
    u_f, u_f_bc = dolfinx.fem.Function(U_f), dolfinx.fem.Function(U_f)
    bcs = [dolfinx.fem.dirichletbc(u_f_bc, dofs)]
    mesh_motion = extension(u_f, bcs, solver_options=solver_options, petsc_options_prefix="extension_")
    return types.SimpleNamespace(**{**vars(state), "u_f": u_f, "u_f_bc": u_f_bc, "mesh_motion": mesh_motion})


def corner_distance(mesh, corners=TIP_CORNERS):
    """The UFL distance to the nearest of ``corners``."""
    x = ufl.SpatialCoordinate(mesh)
    distances = [ufl.sqrt((x[0] - a) ** 2 + (x[1] - b) ** 2) for a, b in corners]
    r = distances[0]
    for d in distances[1:]:
        r = ufl.min_value(r, d)
    return r


def _assemble(form) -> "scipy.sparse.csr_matrix":
    return dolfinx.fem.assemble_matrix(dolfinx.fem.form(form)).to_scipy().tocsr()


def interface_measure(state, degree):
    return ufl.Measure(
        "dS", domain=state.V.mesh, subdomain_data=state.facet_tags, metadata={"quadrature_degree": degree}
    )(PHYSICAL_MARKERS["solid_fluid_interface"])


def interface_gram(state, columns, beta, length, degree=10, corners=TIP_CORNERS) -> np.ndarray:
    """The Gram matrix on ``columns`` of int_Gamma (r / L)^(2 beta) |v|^2 ds / L."""
    u, w = ufl.TrialFunction(state.V), ufl.TestFunction(state.V)
    weight = (corner_distance(state.V.mesh, corners) / length) ** (2 * beta)
    G = _assemble(weight("+") * ufl.inner(u("+"), w("+")) / length * interface_measure(state, degree))
    return G[columns][:, columns].toarray()


def extension_gram(state, columns, beta, length, degree=8, corners=TIP_CORNERS) -> np.ndarray:
    """The Schur complement onto ``columns`` of int_Omega (r / L)^(2 beta) |grad w|^2 dx + int_Gamma |w|^2 ds / L."""
    V = state.V
    u, w = ufl.TrialFunction(V), ufl.TestFunction(V)
    weight = (corner_distance(V.mesh, corners) / length) ** (2 * beta)
    dx = ufl.Measure("dx", domain=V.mesh, metadata={"quadrature_degree": degree})
    form = weight * ufl.inner(ufl.grad(u), ufl.grad(w)) * dx
    form += ufl.inner(u("+"), w("+")) / length * interface_measure(state, degree)
    A = _assemble(form).tocsc()
    n = A.shape[0]
    interior = np.setdiff1d(np.arange(n), columns)
    A_ii = A[interior][:, interior].tocsc()
    A_ig = A[interior][:, columns].toarray()
    A_gg = A[columns][:, columns].toarray()
    S = A_gg - A_ig.T @ scipy.sparse.linalg.splu(A_ii).solve(A_ig)
    return 0.5 * (S + S.T)


def operator_norm(K: np.ndarray, G: np.ndarray) -> float:
    """max ||K x||_G / ||x||_G, ||x||_G^2 = x^T G x: the largest singular value of C^T K C^-T, G = C C^T."""
    C = scipy.linalg.cholesky(G, lower=True)
    KC = scipy.linalg.solve_triangular(C, K.T, lower=True).T  # K C^-T
    return float(scipy.linalg.svdvals(C.T @ KC)[0])


class Analysis:
    """The ``step_callback`` of fsi2_simplified: K of each approximation and its norms, after step ``step``."""

    def __init__(
        self,
        approximations,
        betas,
        length,
        nev,
        step=1,
        extension=None,
        mesh_motion_solves=4,
        corners=TIP_CORNERS,
        mesh_motion_options=None,
    ):
        self.step = step
        self.extension = extension
        self.mesh_motion_solves = mesh_motion_solves
        self.corners = tuple(tuple(c) for c in corners)
        self.mesh_motion_options = mesh_motion_options
        self.calls = 0
        self.approximations = tuple(approximations)
        self.betas = tuple(betas)
        self.length = length
        self.nev = nev
        self.result = None
        self.matrices = {}

    def __call__(self, state) -> None:
        self.calls += 1
        if self.calls != self.step:
            return
        columns = interface_columns(state)
        coordinates = state.V.tabulate_dof_coordinates()[columns // state.V.dofmap.index_map_bs, :2]
        grams = {"l2": np.eye(len(columns))}
        for beta in self.betas:
            grams[f"L2_{beta:g}"] = interface_gram(state, columns, beta, self.length, corners=self.corners)
            grams[f"H1_{beta:g}"] = extension_gram(state, columns, beta, self.length, corners=self.corners)
        operators, work = loop_gain_operators(state, self.approximations)
        if self.extension is not None:
            replaced = extension_state(state, self.extension, self.mesh_motion_options)
            for _, D in operators.values():
                D.getPythonContext().state = replaced
        for _, D in operators.values():
            D.getPythonContext().mesh_motion_solves = self.mesh_motion_solves
        self.result = {"t": state.t, "theta": state.theta, "dt": state.dt, "interface_dofs": len(columns)}
        for name, (B, D) in operators.items():
            K = loop_gain_matrix(B, D, columns)
            eigenvalues = np.linalg.eigvals(K)
            eigenvalues = eigenvalues[np.argsort(-np.abs(eigenvalues))]
            spectrum = dominant_eigenvalues(B, D, self.nev)
            norms = {key: operator_norm(K, G) for key, G in grams.items()}
            self.matrices[name] = K
            self.result[name] = {
                "rho": float(abs(eigenvalues[0])),
                "eigenvalues": [[z.real, z.imag] for z in eigenvalues[:10]],
                "rho_slepc": float(abs(complex(*spectrum["eigenvalues"][0]))),
                "norms": norms,
                "norm_of_K2_root": {key: operator_norm(K @ K, G) ** 0.5 for key, G in grams.items()},
            }
            PETSc.Sys.Print(
                f"{name}: rho(K) = {abs(eigenvalues[0]):.4e} (SLEPc {self.result[name]['rho_slepc']:.4e}), "
                + ", ".join(f"{key} {value:.3e}" for key, value in norms.items())
            )
        release(operators, work)
        self.matrices["columns"] = columns
        self.matrices["coordinates"] = coordinates


def run(args) -> None:
    if MPI.COMM_WORLD.size != 1:
        raise RuntimeError("weighted_loop_gain_fsi2_simplified runs on one rank only")
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    extension = None if args.extension is None else MESH_MOTIONS[args.extension]
    corners = np.reshape(args.corners, (-1, 2))
    mesh_motion_options = None
    if args.mesh_motion_pivot_threshold is not None:
        mesh_motion_options = default_mesh_motion_solver_options(2) | {
            "block_mat_mumps_cntl_1": args.mesh_motion_pivot_threshold
        }
    analysis = Analysis(
        args.approximations,
        args.betas,
        args.length,
        args.nev,
        args.step,
        extension,
        args.mesh_motion_solves,
        corners,
        mesh_motion_options,
    )
    solver_options = dict(DEFAULT_DIRECT_SOLVER_OPTIONS)
    if args.linesearch is not None:
        solver_options.update(snes_linesearch_type=args.linesearch, snes_max_it=50)
    solve(
        mesh_path=args.mesh,
        T=args.t0 + args.step * args.dt,
        solver_options=solver_options,
        dt_val=args.dt,
        output_path=str(out_dir / "run.vtkhdf"),
        qoi_path=str(out_dir / "qoi.txt"),
        newton_log_path=str(out_dir / "newton.txt"),
        initial_state_dir=args.initial_state_dir,
        mesh_motion_type=MESH_MOTIONS[args.mesh_motion],
        mesh_motion_options=mesh_motion_options,
        gamma_reassemble=None,
        step_callback=analysis,
    )
    result = {
        "mesh": args.mesh,
        "initial_state_dir": args.initial_state_dir,
        "mesh_motion": args.mesh_motion,
        "length": args.length,
        "step": args.step,
        "mesh_motion_solves": args.mesh_motion_solves,
        "mesh_motion_pivot_threshold": args.mesh_motion_pivot_threshold,
        "extension": args.extension or args.mesh_motion,
        "linesearch": args.linesearch,
        "betas": list(args.betas),
        "corners": analysis.corners,
        **analysis.result,
    }
    (out_dir / "analysis.json").write_text(json.dumps(result, indent=1))
    np.savez_compressed(out_dir / "loop_gain.npz", **analysis.matrices)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--mesh", required=True, help="the FSI2 mesh (XDMF)")
    parser.add_argument("--initial-state-dir", required=True, help="the checkpoint directory of the start state")
    parser.add_argument("--t0", type=float, required=True, help="the time of the start state")
    parser.add_argument("--dt", type=float, default=0.0025, help="the time step")
    parser.add_argument("--mesh-motion", choices=sorted(MESH_MOTIONS), default="biharmonic_mixed")
    parser.add_argument("--approximations", nargs="+", choices=APPROXIMATIONS, default=["J_0", "interface_ale"])
    parser.add_argument("--betas", nargs="+", type=float, default=list(BETAS), help="the weights' exponents")
    parser.add_argument(
        "--mesh-motion-pivot-threshold",
        type=float,
        default=None,
        help="MUMPS's relative pivot threshold (cntl_1) in the factorization of the mesh motion and of the extension, "
        "instead of their default 1e-4, with which the mixed biharmonic solve diverges under repeated solves on "
        "meshes with very small corner cells",
    )
    parser.add_argument(
        "--corners",
        nargs="+",
        type=float,
        default=[c for corner in TIP_CORNERS for c in corner],
        help="x y x y ...: the corners from which the weights' distance r is measured (default the beam's tip corners)",
    )
    parser.add_argument("--length", type=float, default=0.02, help="L, the length scale of the weights (m)")
    parser.add_argument(
        "--extension",
        choices=sorted(MESH_MOTIONS),
        default=None,
        help="the extension E in D = J - B, if not the run's mesh motion: K at the same state for another E",
    )
    parser.add_argument("--step", type=int, default=1, help="analyse the state after this many steps")
    parser.add_argument(
        "--mesh-motion-solves",
        type=int,
        default=4,
        help="the solves of the extension in each product with D (iterative refinement; the mixed biharmonic "
        "extension's factorization is inexact, and with corner cells of 0.02 mm 4 solves leave 1e-5)",
    )
    parser.add_argument(
        "--linesearch",
        choices=("bt", "l2", "basic"),
        default=None,
        help="a line search for Newton (default none), for a start state that the step's mesh motion moves far",
    )
    parser.add_argument("--nev", type=int, default=4, help="eigenvalues of B^-1 D from SLEPc, as a check")
    parser.add_argument("--out-dir", required=True)
    run(parser.parse_args())


if __name__ == "__main__":
    main()
