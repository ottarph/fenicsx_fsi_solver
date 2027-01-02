# Copyright (C) 2026 Ottar Hellan
#
# SPDX-License-Identifier: MIT

"""Newton's method for a residual that is itself computed by solving PDEs, with the tangent from dolfinx-adjoint.

Write the residual R(u) with ``dolfinx_adjoint`` solvers, for example R(u_s) = u_s - S(F(u_s)) for a fluid solver F
and a solid solver S, and ``newton_solver`` returns a PETSc SNES for R(u) = 0. The action of the exact tangent on a
vector, which GMRES needs, comes from the tangent linear model of the tape: one linear solve per solver call.

Importing this module extends ``dolfinx_adjoint`` (written against 0.4.2, see ``_extend_dolfinx_adjoint``):

- The matrices of the tangent linear (and adjoint) solves are assembled only when their forms' coefficients, their
  constants or their boundary conditions have changed. PETSc keeps the factorization of a matrix that has not
  changed, so the Krylov iterations of one Newton step share it. 0.4.2 assembles and factorizes in every solve. A
  change of the mesh geometry is not noticed.
- The tangent linear solve with perturbed Dirichlet values is correct in parallel. 0.4.2 counts right-hand side
  entries at the partition boundaries twice, which gave an 8% error in the fluid's tangent on 3 ranks.
- Interpolated expressions, which Dirichlet values are too, are compiled once. 0.4.2 compiles them in every evaluation.
- ``Function`` can be copied to and from PETSc vectors, which pyadjoint's PETSc matrices need.

``dolfinx_adjoint`` is not in ``fenicsx-env``. Install the packages of the ``adjoint`` extra of pyproject.toml into the
checkout's ``.venv``, by name, since ``--no-deps`` also skips extras:

    .venv/bin/pip install --no-deps dolfinx-adjoint==0.4.2 pyadjoint-ad checkpoint_schedules sympy mpmath
"""

import importlib

import dolfinx
import dolfinx.fem.petsc
import dolfinx_adjoint
import dolfinx_adjoint.blocks.interpolation
import dolfinx_adjoint.petsc_utils
import numpy as np
import pyadjoint
import ufl
from fenicsx_compat import bcs_by_block
from mpi4py import MPI
from petsc4py import PETSc
from pyadjoint.optimization.tao_solver import PETScVecInterface, ReducedFunctionalMat, RFOperation


class ReusedLinearProblem(dolfinx_adjoint.petsc_utils.HomogeneousBCLinearProblem):
    """The linear problem of the tangent linear and adjoint solves, which assembles its matrix only if it changed."""

    _assembled_state = None

    def _state(self):
        """Copies of everything that the matrix depends on, except the mesh geometry."""
        blocks = np.array(self._a, dtype=object).ravel()
        forms = [form for form in blocks if form is not None]
        arrays = [w.x.array.copy() for form in forms for w in form._cpp_object.coefficients]
        arrays += [dolfinx.fem.pack_constants(form) for form in forms]
        arrays += [bc.dof_indices()[0].copy() for bc in self.bcs or ()]
        return arrays

    def _is_assembled(self, state):
        old = self._assembled_state
        same = old is not None and len(old) == len(state) and all(map(np.array_equal, old, state))
        return self._A.getComm().tompi4py().allreduce(same, op=MPI.LAND)

    def solve(self):
        if self.tlm_bcs:
            # The caller has added the ghost entries of b to their owners. 0.4.2 does so again after the lifting, which
            # counts them twice in parallel, unless they are zero before it.
            with self._b.localForm() as b_local:
                b_local.array_w[self._b.getLocalSize() :] = 0.0
        state = self._state()
        # A separate preconditioner matrix is not tracked, so it is assembled every time.
        if self._P_mat is not None or not self._is_assembled(state):
            self._assembled_state = state
            return super().solve()

        # The right-hand side as in the base class: lift and set the perturbations of the Dirichlet values.
        blocked = isinstance(self._u, list)
        spaces = dolfinx.fem.extract_function_spaces(self._L) if blocked else None
        if self.tlm_bcs:
            a, bcs = (self._a, bcs_by_block(spaces, self.tlm_bcs)) if blocked else ([self._a], [self.tlm_bcs])
            dolfinx.fem.petsc.apply_lifting(self._b, a, bcs=bcs)
            self._b.ghostUpdate(addv=PETSc.InsertMode.ADD, mode=PETSc.ScatterMode.REVERSE)
        for bcs, alpha in ((self.bcs, 0.0), (self.tlm_bcs, 1.0)):
            if bcs:
                dolfinx.fem.petsc.set_bc(self._b, bcs_by_block(spaces, bcs) if blocked else bcs, alpha=alpha)
        self._b.ghostUpdate(addv=PETSc.InsertMode.INSERT, mode=PETSc.ScatterMode.FORWARD)

        self._solver.solve(self._b, self._x)
        self._x.ghostUpdate(addv=PETSc.InsertMode.INSERT, mode=PETSc.ScatterMode.FORWARD)
        dolfinx.fem.petsc.assign(self._x, self._u)
        return self._u


class CompiledExprInterpolationBlock(dolfinx_adjoint.blocks.interpolation.ExprInterpolationBlock):
    """Interpolation of an expression, with the expression and its tangent compiled once, on functions of its own."""

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self._values = [dolfinx.fem.Function(w.function_space) for w in self._deps]
        self._directions = [dolfinx.fem.Function(w.function_space) for w in self._deps]
        self._compiled = {}

    def _expression(self, inputs, directions=()):
        """The compiled expression at ``inputs``, or its derivative in the ``directions`` that are not None."""
        active = tuple(i for i, direction in enumerate(directions) if direction is not None)
        for own, value in zip(self._values, inputs, strict=True):
            own.x.array[:] = value.x.array
        for i in active:
            self._directions[i].x.array[:] = directions[i].x.array
        if active not in self._compiled:
            expr = ufl.replace(self.expr, dict(zip(self._deps, self._values, strict=True)))
            if active:
                expr = sum(ufl.derivative(expr, self._values[i], self._directions[i]) for i in active)
            self._compiled[active] = dolfinx.fem.Expression(expr, self.space_to.element.interpolation_points)
        return self._compiled[active]

    def prepare_evaluate_tlm(self, inputs, tlm_inputs, relevant_outputs):
        if all(direction is None for direction in tlm_inputs):
            return None
        return self._expression(inputs, tlm_inputs)

    def recompute_component(self, inputs, block_variable, idx, prepared):
        output = block_variable.saved_output
        with pyadjoint.stop_annotating():
            output.interpolate(self._expression(inputs))
            output.x.scatter_forward()
        return output


def _to_petsc(self, vec=None):
    if vec is None:
        vec = dolfinx.fem.petsc.create_vector(self.function_space)
    vec.array[:] = self.x.petsc_vec.array_r  # the owned dofs: pyadjoint's vectors have no ghosts
    return vec


def _from_petsc(self, vec):
    self.x.petsc_vec.array[:] = vec.array_r
    self.x.scatter_forward()


def _init_zero(self, dual=False):
    if dual:
        raise NotImplementedError("Only primal zeros, which the tangent needs, are implemented.")
    return self._ad_new_like()


def _extend_dolfinx_adjoint():
    """Put the classes and functions above in place of those that ``dolfinx_adjoint`` looks up."""
    for module_name, name, replacement in (
        ("solvers", "HomogeneousBCLinearProblem", ReusedLinearProblem),
        ("interpolation", "ExprInterpolationBlock", CompiledExprInterpolationBlock),
        ("types.dirichletbc", "ExprInterpolationBlock", CompiledExprInterpolationBlock),
    ):
        # Not by attribute access: dolfinx_adjoint.types.dirichletbc is the function of that name, not the module.
        module = importlib.import_module(f"dolfinx_adjoint.{module_name}")
        if not hasattr(module, name):
            raise ImportError(f"{module.__name__} has no {name}: this needs dolfinx-adjoint 0.4.2")
        setattr(module, name, replacement)
    dolfinx_adjoint.Function._ad_to_petsc = _to_petsc
    dolfinx_adjoint.Function._ad_from_petsc = _from_petsc
    dolfinx_adjoint.Function._ad_init_zero = _init_zero


_extend_dolfinx_adjoint()


def newton_solver(residual: pyadjoint.ReducedFunctional, petsc_options: dict, prefix: str) -> PETSc.SNES:
    """A SNES for ``residual`` = 0, where the residual is a function in the space of its one control.

    The Jacobian is a PETSc python matrix that applies the exact tangent at the last evaluated residual. This is the
    iterate that a Newton step is taken from, since the line searches evaluate the step they accept last. It has no
    entries, so the options must choose a Krylov method, and a preconditioner (``pc_type`` none, for example) that
    does not need them. Solve for a vector of ``snes.getJacobian()[0]``. ``prefix`` must be unique to this solver.
    """
    (control,) = residual.controls
    comm = control.control.function_space.mesh.comm
    J = ReducedFunctionalMat(residual, action=RFOperation.TLM, comm=comm)
    layout = PETScVecInterface(control.control, comm=comm)
    u = dolfinx_adjoint.Function(control.control.function_space)

    def evaluate(snes, x, f):
        layout.from_petsc(x, u)
        layout.to_petsc(f, residual(u))

    snes = PETSc.SNES().create(comm)
    snes.setFunction(evaluate, layout.new_petsc())
    snes.setJacobian(lambda snes, x, J, P: None, J)
    snes.setOptionsPrefix(prefix)
    options = PETSc.Options(prefix)
    for name, value in petsc_options.items():
        options[name] = value
    snes.setFromOptions()
    for name in petsc_options:
        del options[name]
    return snes


def taped_value(w: dolfinx_adjoint.Function) -> dolfinx_adjoint.Function:
    """A copy of ``w`` from the last evaluation of its tape. ``w`` itself keeps its value from the recording."""
    return w.block_variable.saved_output._ad_create_checkpoint()


def update_inputs(values: dict[dolfinx_adjoint.Function, dolfinx_adjoint.Function]) -> None:
    """Give inputs of the tape, such as the fields of the last time step, the values for its next evaluations."""
    for w, value in values.items():
        w.x.array[:] = value.x.array
        pyadjoint.Control(w).update(value)
