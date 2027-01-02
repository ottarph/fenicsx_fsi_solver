import shutil
import subprocess
import sys

import numpy as np
import pytest

pytest.importorskip("dolfinx_adjoint", reason="needs the adjoint extra")

import dolfinx_adjoint  # noqa: E402
import pyadjoint  # noqa: E402
from mpi4py import MPI  # noqa: E402

from xfsi_solver.scripts.partitioned_newton_taped import COUPLED, LENGTH, Channel, run  # noqa: E402
from xfsi_solver.tools.taped_newton import ReusedLinearProblem, newton_solver  # noqa: E402


def solid_field(channel, f):
    """The interpolant of f at the dofs of the solid, and zero at the others."""
    w = dolfinx_adjoint.Function(channel.V)
    w.interpolate(f)
    values = w.x.array.reshape(-1, 2).copy()
    w.x.array[:] = 0.0
    w.x.array.reshape(-1, 2)[channel.solid_dofs] = values[channel.solid_dofs]
    return w


def tangent_error(channel, residual, amplitude):
    """The relative difference of the tangent and a central difference at a wall displacement of ``amplitude``."""

    def bump(x):
        return np.sin(np.pi * x[0] / LENGTH)

    u = solid_field(channel, lambda x: (0.2 * amplitude * bump(x) ** 2, amplitude * bump(x)))
    z = solid_field(channel, lambda x: (1e-3 * bump(x) * x[0], 1e-3 * bump(x) * np.cos(3 * x[0])))
    owned = slice(channel.V.dofmap.index_map.size_local * 2)

    def evaluate(eps):
        w = dolfinx_adjoint.Function(channel.V)
        w.x.array[:] = u.x.array + eps * z.x.array
        return residual(w).x.array[owned].copy()

    eps = 1e-2
    difference = (evaluate(eps) - evaluate(-eps)) / (2 * eps)
    evaluate(0.0)
    error = residual.tlm(z).x.array[owned] - difference
    return np.sqrt(channel.mesh.comm.allreduce(error @ error) / channel.mesh.comm.allreduce(difference @ difference))


@pytest.mark.parametrize("solid", ["stvk", "linear"])
def test_tangent_matches_finite_differences_at_successive_states(solid):
    # The second state must not use the matrices of the first.
    channel = Channel(nx=10, ny=6, solid=solid)
    residual = channel.residual()
    assert tangent_error(channel, residual, 2e-3) < 1e-6
    assert tangent_error(channel, residual, 2e-2) < 1e-6


def test_tangent_follows_changed_constants_and_history():
    channel = Channel(nx=10, ny=6)
    run(channel, 1)
    residual = channel.residual()
    channel.inlet_pressure.value = 0.0
    assert tangent_error(channel, residual, 1e-2) < 1e-6


def test_matrices_are_assembled_once_per_state(monkeypatch):
    base = ReusedLinearProblem.__mro__[1]
    solve, assemblies = base.solve, []
    monkeypatch.setattr(base, "solve", lambda self: assemblies.append(self) or solve(self))

    channel = Channel(nx=10, ny=6)
    residual = channel.residual()
    snes = newton_solver(residual, COUPLED, "count_")
    J = snes.getJacobian()[0]
    x, y = J.createVecs()
    for state, amplitude in enumerate((1e-3, 2e-3), start=1):
        solid_field(channel, lambda x, a=amplitude: (0 * x[0], a * np.sin(np.pi * x[0] / LENGTH)))._ad_to_petsc(x)
        snes.computeFunction(x, snes.getFunction()[0])
        for _ in range(3):
            J.mult(x, y)
        # The fluid and the solid. The mesh motion is linear, so its matrix stays the same after the first time.
        assert len(assemblies) == 1 + 2 * state


def test_newton_converges_quadratically():
    for norms, _ in run(Channel(nx=20), 3):
        assert norms[-1] < 1e-9
        assert len(norms) <= 5
        # From r to C r^2, with a constant of order 1 that holds down to round-off.
        assert all(new < 10 * old**2 + 1e-9 for old, new in zip(norms[1:], norms[2:], strict=False))


def test_residual_is_zero_at_the_solution_of_a_step():
    channel = Channel(nx=10, ny=6, solid="linear")
    residual = channel.residual()
    snes = newton_solver(residual, COUPLED, "single_")
    x = snes.getJacobian()[0].createVecRight()
    channel.begin_step()._ad_to_petsc(x)
    snes.solve(None, x)
    u = dolfinx_adjoint.Function(channel.V)
    u._ad_from_petsc(x)
    assert np.abs(residual(u).x.array).max() < 1e-9
    assert np.abs(u.x.array).max() > 1e-3
    assert pyadjoint.get_working_tape() is not residual.tape


def check_parallel_tangent():
    channel = Channel(nx=10, ny=6)
    error = tangent_error(channel, channel.residual(), 2e-3)
    assert error < 1e-6, error


@pytest.mark.skipif(MPI.COMM_WORLD.size > 1, reason="launches its own mpiexec")
def test_tangent_matches_finite_differences_in_parallel():
    # dolfinx-adjoint 0.4.2 by itself gets this wrong by about 1e-2.
    mpiexec = shutil.which("mpiexec")
    if mpiexec is None:
        pytest.skip("needs mpiexec")
    result = subprocess.run(
        [mpiexec, "-n", "3", sys.executable, __file__], capture_output=True, text=True, timeout=300, check=False
    )
    assert result.returncode == 0, result.stdout + result.stderr


if __name__ == "__main__":
    check_parallel_tangent()
