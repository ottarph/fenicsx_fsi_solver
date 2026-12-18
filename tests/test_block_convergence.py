"""BlockConvergence on a small blocked nonlinear problem whose two residuals differ in scale by 1e6, and in the
2D solvers that take its tolerances."""

import dolfinx
import dolfinx.fem.petsc
import numpy as np
import pytest
import ufl
from mpi4py import MPI
from petsc4py import PETSc

from xfsi_solver.solvers import fsi2_incompressible, fsi2_simplified
from xfsi_solver.tools.block_convergence import BlockConvergence, momentum_mass_convergence
from xfsi_solver.tools.newton_log import field_blocks, read_newton_log


def problem(kind):
    """-div(grad u) + u + u^3 = 1 and 1e-6 (w + w^3 - 1) = 0 on the unit square, as one blocked problem."""
    mesh = dolfinx.mesh.create_unit_square(MPI.COMM_WORLD, 6, 6)
    U = dolfinx.fem.functionspace(mesh, ("Lagrange", 1))
    W = dolfinx.fem.functionspace(mesh, ("Lagrange", 1))
    u, w = dolfinx.fem.Function(U), dolfinx.fem.Function(W)
    du, dw = ufl.TestFunction(U), ufl.TestFunction(W)
    F = [
        (ufl.inner(ufl.grad(u), ufl.grad(du)) + (u + u**3) * du - du) * ufl.dx,
        1e-6 * (w + w**3 - 1.0) * dw * ufl.dx,
    ]
    options = {
        "snes_type": "newtonls",
        "snes_linesearch_type": "none",
        "snes_atol": 1e-10,
        "snes_rtol": 1e-14,
        "snes_stol": 0.0,
        "snes_max_it": 20,
        "ksp_type": "preonly",
        "pc_type": "lu",
    }
    if kind == "nest":
        options |= {"pc_factor_mat_solver_type": "mumps"}  # MUMPS factorizes a nest matrix as it is
    p = dolfinx.fem.petsc.NonlinearProblem(
        F, [u, w], petsc_options_prefix=f"test_block_{kind}_", petsc_options=options, kind=kind
    )
    return p, u, w


@pytest.mark.parametrize("kind", ["mpi", "nest"])
def test_each_block_is_held_to_its_tolerance(kind):
    p, u, w = problem(kind)
    test = momentum_mass_convergence(p, ["u", "w"], 1e-10, 1e-17, MPI.COMM_WORLD)
    p.solve()
    assert p.solver.getConvergedReason() == PETSc.SNES.ConvergedReason.CONVERGED_FNORM_ABS
    assert test.norms["u"] <= 1e-10 and test.norms["w"] <= 1e-17
    # The w block is a millionth of the u block in scale, so its tolerance is set a million times tighter
    assert np.allclose(w.x.array, 0.6823278038280193, rtol=1e-10)  # the real root of w + w^3 = 1


def test_max_it_and_rtol():
    p, _, _ = problem("mpi")
    test = BlockConvergence(field_blocks(p, ["u", "w"]), {"u": 0.0, "w": 0.0}, MPI.COMM_WORLD)
    p.solver.setConvergenceTest(test)
    p.solver.setTolerances(rtol=0.0, max_it=2)
    p.solve()
    assert p.solver.getConvergedReason() == PETSc.SNES.ConvergedReason.DIVERGED_MAX_IT
    assert p.solver.getIterationNumber() == 2


def test_tolerances_are_checked():
    p, _, _ = problem("mpi")
    blocks = field_blocks(p, ["u", "w"])
    with pytest.raises(ValueError, match="blocks"):
        BlockConvergence(blocks, {"u": 1.0}, MPI.COMM_WORLD)
    with pytest.raises(ValueError, match="non-negative"):
        BlockConvergence(blocks, {"u": 1.0, "w": -1.0}, MPI.COMM_WORLD)
    with pytest.raises(ValueError, match="together"):
        momentum_mass_convergence(p, ["u", "w"], 1.0, None, MPI.COMM_WORLD)
    assert momentum_mass_convergence(p, ["u", "w"], None, None, MPI.COMM_WORLD) is None


@pytest.mark.parametrize(
    ("module", "blocks"),
    [(fsi2_simplified, ["v", "p"]), (fsi2_incompressible, ["v", "p", "p_S"])],
    ids=["fsi2_simplified", "fsi2_incompressible"],
)
def test_solvers_converge_each_block_to_its_tolerance(output_dirs, module, blocks):
    dt_val = 0.0025
    name = module.__name__.rsplit(".", 1)[1]
    log_path = output_dirs["qoi"] / f"{name}_block_newton.txt"
    atol_momentum, atol_mass = 1e-6, 1e-8
    module.solve(
        mesh_path="data/meshes/fsi2/mesh_sec_coarse.xdmf",
        T=3 * dt_val,
        dt_val=dt_val,
        output_path=str(output_dirs["pv"] / f"{name}_block.vtkhdf"),
        qoi_path=str(output_dirs["qoi"] / f"{name}_block.txt"),
        newton_log_path=str(log_path),
        snes_atol_momentum=atol_momentum,
        snes_atol_mass=atol_mass,
    )
    rows = read_newton_log(log_path)
    _, starts = np.unique(rows["t"], return_index=True)
    for start, end in zip(starts, [*starts[1:], len(rows)], strict=True):
        last = rows[end - 1]
        assert last["residual_v"] <= atol_momentum
        assert all(last[f"residual_{b}"] <= atol_mass for b in blocks[1:])
        # PETSc's snes_atol = 1e-7 on the whole residual does not decide: Newton goes on until the blocks pass
        assert last["it"] >= 1
