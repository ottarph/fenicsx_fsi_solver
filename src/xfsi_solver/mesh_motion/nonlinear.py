# Copyright (C) 2026 Ottar Hellan
#
# SPDX-License-Identifier: MIT

"""Nonlinear mesh motion, solved by Newton's method with a Jacobian assembled anew in every step or reused
over time steps, and the stiffened harmonic mesh motion."""

from pathlib import Path
from time import perf_counter as timer

import dolfinx
import dolfinx.fem.petsc
import numpy as np
import ufl
from mpi4py import MPI
from petsc4py import PETSc

from xfsi_solver.tools.quadrature import cap_quadrature_degree

# MUMPS LU on the whole system. The Jacobian of a nonlinear mesh motion couples the displacement
# components and changes with the displacement, so neither the factorization of one component nor one
# factorization for the whole run applies.
_LU = {
    "ksp_type": "preonly",
    "pc_type": "lu",
    "pc_factor_mat_solver_type": "mumps",
}
_SILENT = {"snes_error_if_not_converged": False, "ksp_error_if_not_converged": False}

# Newton's method to convergence in every solve, with the Jacobian assembled in every step. The
# tolerances are tight, so that the solve is exact for the FSI problem, and the step length is 1.
NONLINEAR_EXACT_OPTIONS = {
    "snes_type": "newtonls",
    "snes_linesearch_type": "basic",
    "snes_rtol": 1e-10,
    "snes_atol": 1e-12,
    "snes_stol": 0.0,
    "snes_max_it": 25,
    **_SILENT,
    **_LU,
}

# One Newton step from the current displacement in every solve, with the Jacobian assembled there.
NONLINEAR_ONE_STEP_OPTIONS = {"snes_type": "ksponly", **_SILENT, **_LU}


class NonlinearMeshMotion:
    """A nonlinear mesh motion problem, with residual ``F`` in the displacement ``u``, solved from the
    current values of u by the SNES that ``solver_options`` set under ``petsc_options_prefix``: by default
    ``NONLINEAR_EXACT_OPTIONS``, Newton's method to convergence, or ``NONLINEAR_ONE_STEP_OPTIONS``, one
    Newton step (``ksponly``). Options passed replace the defaults.

    With ``log_path``, every :meth:`solve` appends a row to that file on rank 0, with the time set by
    :meth:`start_step`, the solve within the step (``call``, counting from 0), the Newton iterations, the l2
    norm of the residual before and after the solve, and the wall time of the solve. The residual after is
    assembled after the solve and its timing, only for the log.

    With ``jacobian_every = k``, the Jacobian is assembled and factorized only in the first solve of every k-th
    step started by :meth:`start_step` (counting from the first), and of the first solve before any step, and
    the later solves reuse it (a chord method). The matrix is then left unchanged, so PETSc keeps its
    factorization too. With ``None``, the default, it is assembled in every Newton step of every solve.
    ``jacobian_assemblies`` counts the assemblies.
    """

    def __init__(
        self,
        F: ufl.Form,
        u: dolfinx.fem.Function,
        bcs: list[dolfinx.fem.DirichletBC],
        *,
        solver_options: dict | None,
        petsc_options_prefix: str,
        log_path: str | Path | None = None,
        jacobian_every: int | None = None,
    ):
        if jacobian_every is not None and jacobian_every < 1:
            raise ValueError(f"jacobian_every must be None or at least 1, not {jacobian_every}")
        self.unknowns = [u]
        self.displacement = u
        if solver_options is None:
            solver_options = NONLINEAR_EXACT_OPTIONS
        self.solver_options = solver_options

        opts = PETSc.Options()
        for key in list(opts.getAll()):
            if key.startswith(petsc_options_prefix):
                del opts[key]

        self._problem = dolfinx.fem.petsc.NonlinearProblem(
            F,
            u,
            bcs=bcs,
            J=ufl.derivative(F, u, ufl.TrialFunction(u.function_space)),
            petsc_options_prefix=petsc_options_prefix,
            petsc_options=solver_options,
        )
        self._comm = u.function_space.mesh.comm
        self.log_path = log_path
        self.t = 0.0
        self._call = 0
        self.jacobian_every = jacobian_every
        self.jacobian_assemblies = 0
        self._steps = 0
        self._assemble_jacobian = True
        A, P, (assemble, args, kwargs) = self.solver.getJacobian()

        def jacobian(snes, x, J, P_, *_):
            if self.jacobian_every is None or self._assemble_jacobian:
                assemble(snes, x, J, P_, *(args or ()), **(kwargs or {}))
                self.jacobian_assemblies += 1
                self._assemble_jacobian = False

        self.solver.setJacobian(jacobian, A, P)
        if log_path is not None and self._comm.rank == 0:
            Path(log_path).parent.mkdir(parents=True, exist_ok=True)
            with open(log_path, "w") as f:
                f.write("# t\tcall\titerations\tresidual_before\tresidual_after\ttime\n")

    @property
    def solver(self) -> PETSc.SNES:
        return self._problem.solver

    def start_step(self, t: float) -> None:
        """Label the rows of the log of the next solves with the time ``t``, and, with ``jacobian_every``,
        assemble the Jacobian anew in the next solve if this step is one of every ``jacobian_every``."""
        self.t = t
        self._call = 0
        if self.jacobian_every is not None and self._steps % self.jacobian_every == 0:
            self._assemble_jacobian = True
        self._steps += 1

    def residual_norm(self) -> float:
        """The l2 norm of the residual at the current displacement, as SNES evaluates it: with x - g in the
        Dirichlet rows. Collective."""
        snes = self.solver
        x = self._problem.x
        dolfinx.fem.petsc.assign(self.displacement, x)
        b = self._problem.b
        snes.computeFunction(x, b)
        return b.norm()

    def solve(self) -> None:
        """Solve for the current Dirichlet values, and raise ``RuntimeError`` if the solve failed. With only
        one step taken (``ksponly``), the SNES reports success whatever the residual left."""
        before = self.residual_norm() if self.log_path is not None else np.nan
        start = timer()
        self._problem.solve()
        elapsed = timer() - start
        snes = self.solver
        if snes.getConvergedReason() < 0 or snes.getKSP().getConvergedReason() < 0:
            raise RuntimeError(
                f"The mesh motion solve {snes.getOptionsPrefix()} failed: SNES reason {snes.getConvergedReason()}, "
                f"KSP reason {snes.getKSP().getConvergedReason()}"
            )
        if self.log_path is not None:
            after = self.residual_norm()
            elapsed = self._comm.allreduce(elapsed, op=MPI.MAX)
            if self._comm.rank == 0:
                with open(self.log_path, "a") as f:
                    f.write(
                        f"{self.t:.6e}\t{self._call}\t{snes.getIterationNumber()}\t{before:.6e}\t{after:.6e}\t"
                        f"{elapsed:.6f}\n"
                    )
        self._call += 1

    def destroy(self) -> None:
        """Destroy the SNES, collectively: call on all ranks."""
        self._problem.solver.destroy()


def cell_volume_ratio(mesh: dolfinx.mesh.Mesh) -> dolfinx.fem.Function:
    """The volume (area in 2D) of each cell of ``mesh`` over the largest cell volume, as a DG0 function, in
    (0, 1]. The volumes are integrated over the cells as they are, so curved cells count with their true
    volume. Collective."""
    Q = dolfinx.fem.functionspace(mesh, ("DG", 0))
    volumes = dolfinx.fem.petsc.assemble_vector(dolfinx.fem.form(ufl.TestFunction(Q) * ufl.dx(domain=mesh)))
    volumes.ghostUpdate(addv=PETSc.InsertMode.ADD, mode=PETSc.ScatterMode.REVERSE)
    ratio = dolfinx.fem.Function(Q, name="cell_volume_ratio")
    num_owned = Q.dofmap.index_map.size_local
    local = volumes.getArray(readonly=True)[:num_owned]
    largest = mesh.comm.allreduce(local.max() if num_owned else 0.0, op=MPI.MAX)
    ratio.x.array[:num_owned] = local / largest
    ratio.x.scatter_forward()
    volumes.destroy()
    return ratio


def stiffened_harmonic_mesh_motion(
    u: dolfinx.fem.Function,
    bcs: list[dolfinx.fem.DirichletBC],
    *,
    solver_options: dict | None = None,
    petsc_options_prefix: str = "mesh_motion_",
    max_quadrature_degree: int | None = None,
    alpha: float = 1.0,
    beta: float = 0.0,
    log_path: str | Path | None = None,
    jacobian_every: int | None = None,
) -> NonlinearMeshMotion:
    """The displacement ``u`` of the mesh it lives on, solving -div((|K| / |K|_max)^(-beta) J^(-alpha) grad(u))
    = 0, with J = det(I + grad(u)), |K| the volume of a cell of the mesh, |K|_max the largest, and the Dirichlet
    conditions ``bcs``, which should hold on the whole boundary.

    The stiffness J^(-alpha) grows where the mesh is compressed by its displacement and tends to infinity as a
    cell degenerates, which resists inversion; it makes the problem nonlinear. The factor (|K| / |K|_max)^(-beta)
    makes the small cells, which a mesh usually has where the boundary moves most, such as at the corners of
    a structure, stiffer than the large ones, so that the larger cells further away take up more of the
    deformation; it is fixed, computed once on the mesh as it is. With ``alpha = beta = 0`` it is the harmonic
    mesh motion. ``solver_options``, ``petsc_options_prefix``, ``log_path`` and ``jacobian_every`` are those of
    :class:`NonlinearMeshMotion`; ``max_quadrature_degree`` caps the quadrature degree of the form, as
    ``tools.quadrature.cap_quadrature_degree`` does. J^(-alpha) is not polynomial, so UFL's estimate is that
    of J with the power rounded; give a cap to control it.
    """
    U = u.function_space
    mesh = U.mesh
    du = ufl.TestFunction(U)
    J = ufl.det(ufl.Identity(mesh.geometry.dim) + ufl.grad(u))
    stiffness = J ** (-alpha)
    if beta != 0.0:
        stiffness = cell_volume_ratio(mesh) ** (-beta) * stiffness
    F = stiffness * ufl.inner(ufl.grad(u), ufl.grad(du)) * ufl.Measure("dx", domain=mesh)
    F = cap_quadrature_degree(F, max_quadrature_degree)
    return NonlinearMeshMotion(
        F,
        u,
        bcs,
        solver_options=solver_options,
        petsc_options_prefix=petsc_options_prefix,
        log_path=log_path,
        jacobian_every=jacobian_every,
    )
