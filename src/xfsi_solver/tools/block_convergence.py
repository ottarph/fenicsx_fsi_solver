# Copyright (C) 2026 Ottar Hellan
#
# SPDX-License-Identifier: MIT

"""A Newton convergence test with separate absolute tolerances for momentum and mass conservation.

PETSc's default test compares the l2 norm of the whole residual with ``snes_atol``. The momentum rows of the
residual (forces, times dt) and the mass rows (volume fluxes, with the solid incompressibility constraint) are in
different units, so one norm of both weights them by an accident of the units and of dt. ``BlockConvergence``
holds each block of the residual to its own tolerance instead.
"""

from collections.abc import Mapping

import numpy as np
from mpi4py import MPI
from petsc4py import PETSc

from xfsi_solver.tools.newton_log import _owned_array, field_blocks


class BlockConvergence:
    """A SNES convergence test, set with ``snes.setConvergenceTest(test)``: Newton has converged when the l2 norm
    of the residual on the rows of every block is at most that block's absolute tolerance, or when the norm of the
    whole residual is at most ``snes_rtol`` times that of the initial guess, as in PETSc's default test. It has
    diverged when the norm is not finite, or after ``snes_max_it`` iterations. The other tolerances of the SNES, such
    as ``snes_atol`` and ``snes_stol``, are not used.

    Args:
        blocks: the owned rows of each block, as indices into the owned entries of the residual, keyed by name
            (``xfsi_solver.tools.newton_log.field_blocks``).
        atol: the absolute tolerance of each block, keyed as ``blocks``.
        comm: the communicator of the residual.
    """

    def __init__(self, blocks: Mapping[str, np.ndarray], atol: Mapping[str, float], comm: MPI.Comm):
        if set(atol) != set(blocks):
            raise ValueError(f"atol has the blocks {sorted(atol)}, the residual {sorted(blocks)}")
        if any(not np.isfinite(value) or value < 0 for value in atol.values()):
            raise ValueError(f"the tolerances must be finite and non-negative, not {dict(atol)}")
        self.blocks = dict(blocks)
        self.atol = dict(atol)
        self.comm = comm
        self.initial_norm = None
        #: The norm of each block at the last iterate tested, keyed as ``blocks``.
        self.norms: dict[str, float] = {}

    def block_norms(self, vec: PETSc.Vec) -> dict[str, float]:
        """The l2 norm of ``vec`` on the rows of each block, with one reduction over the ranks."""
        values = _owned_array(vec)
        local = np.array([np.dot(values[rows], values[rows]) for rows in self.blocks.values()])
        return dict(zip(self.blocks, np.sqrt(self.comm.allreduce(local, op=MPI.SUM)), strict=True))

    def __call__(self, snes: PETSc.SNES, it: int, norms: tuple[float, float, float]) -> int:
        fnorm = norms[2]
        rtol, _, _, max_it = snes.getTolerances()
        if it == 0:
            self.initial_norm = fnorm
        if not np.isfinite(fnorm):
            return PETSc.SNES.ConvergedReason.DIVERGED_FNORM_NAN
        self.norms = self.block_norms(snes.getFunction()[0])
        if all(self.norms[name] <= self.atol[name] for name in self.blocks):
            return PETSc.SNES.ConvergedReason.CONVERGED_FNORM_ABS
        if it > 0 and fnorm <= rtol * self.initial_norm:
            return PETSc.SNES.ConvergedReason.CONVERGED_FNORM_RELATIVE
        if it >= max_it:
            return PETSc.SNES.ConvergedReason.DIVERGED_MAX_IT
        return PETSc.SNES.ConvergedReason.CONVERGED_ITERATING

    def description(self) -> str:
        """The test, for the summary at the start of a run."""
        tolerances = ", ".join(f"{name} {value:g}" for name, value in self.atol.items())
        return f"per block, ||R_block|| <= atol ({tolerances}), or ||R|| <= snes_rtol ||R_0||"


def momentum_mass_convergence(
    problem,
    names: list[str],
    atol_momentum: float | None,
    atol_mass: float | None,
    comm: MPI.Comm,
) -> BlockConvergence | None:
    """Set a ``BlockConvergence`` on the SNES of ``problem``, with ``atol_momentum`` on its first unknown, the
    velocity, and ``atol_mass`` on all the others (the pressure, and the solid pressure of the incompressible
    solid), and return it. ``names`` are the names of the unknowns, in order. Return None and leave PETSc's test
    in place if both tolerances are None; give both or neither.
    """
    if atol_momentum is None and atol_mass is None:
        return None
    if atol_momentum is None or atol_mass is None:
        raise ValueError("snes_atol_momentum and snes_atol_mass must be given together")
    atol = {name: atol_momentum if k == 0 else atol_mass for k, name in enumerate(names)}
    test = BlockConvergence(field_blocks(problem, names), atol, comm)
    problem.solver.setConvergenceTest(test)
    return test
