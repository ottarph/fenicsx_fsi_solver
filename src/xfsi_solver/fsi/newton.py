# Copyright (C) 2026 Ottar Hellan
#
# SPDX-License-Identifier: MIT

"""Newton's method for one time step of the FSI problem, on the velocity and the pressures only.

The displacements are not unknowns of the Newton system: after each linear solve, a post-solve hook of the
KSP updates v to the next iterate and sets the displacements from v by ``DisplacementUpdate``, before SNES
evaluates the residual there. The Jacobian is that of the residual with respect to (v, p, ...), J_0, which
leaves out the derivatives through the displacements, optionally with the interface ALE terms or the
interface pressure traction terms. :class:`FSINewtonSolver` sets up every hook of the SNES and the KSP from
:class:`NewtonOptions`.
"""

from dataclasses import dataclass

import dolfinx
import dolfinx.fem.petsc
import numpy as np
import ufl
from petsc4py import PETSc

from xfsi_solver.fsi.displacement import DisplacementUpdate
from xfsi_solver.fsi.domain import FSIDomain
from xfsi_solver.fsi.fields import FSIFields
from xfsi_solver.fsi.forms import FSIForms
from xfsi_solver.petsc_options import fsi2d, fsi3d
from xfsi_solver.tools import skip_dirichlet_lifting as dirichlet_lifting
from xfsi_solver.tools.block_convergence import momentum_mass_convergence
from xfsi_solver.tools.interface_ale import InterfaceALE, check_interface_ale_rows, interface_ale_description
from xfsi_solver.tools.interface_pressure_traction import (
    check_interface_pressure_traction_jacobian,
    interface_pressure_traction_description,
    interface_pressure_traction_form,
    jacobian_blocks,
)
from xfsi_solver.tools.newton_log import NewtonLog, field_blocks
from xfsi_solver.tools.quadrature import fix_quadrature_degree, quadrature_description
from xfsi_solver.tools.rigid_body_modes import rigid_body_modes

VELOCITY_SPLITS = (None, "solid_fluid")


@dataclass(frozen=True)
class NewtonOptions:
    """The options of :class:`FSINewtonSolver`.

    - ``gamma_reassemble``: the Jacobian is reassembled when the last Newton iteration reduced the residual
      norm by less than this factor, and otherwise reused, also across time steps; with None, it is
      reassembled in every Newton iteration.
    - ``max_quadrature_degree``: the cap of the quadrature degree of the residual; the Jacobian and the
      interface ALE terms are integrated with the quadrature of the residual, so that they are its exact
      derivatives. None keeps the degree UFL estimates for each integral.
    - ``velocity_split``: None, or ``"solid_fluid"`` for a fieldsplit of the velocity block into the velocity
      dofs on solid cells (with the interface) and the fluid dofs, as ``MUMPS_ON_SOLID`` of
      ``xfsi_solver.petsc_options`` needs, without the rigid body modes on the velocity block.
    - ``predict_displacements``: set the displacements before each Newton solve from the velocity of the
      previous step, u_s = u_s_old + dt * v_old, the same on the interface for u_f, and its mesh motion.
    - ``skip_dirichlet_lifting``: assemble the residual without lifting the Dirichlet conditions of v, and
      hold their values exactly in every Newton iterate (``xfsi_solver.tools.skip_dirichlet_lifting``).
    - ``snes_atol_momentum`` and ``snes_atol_mass``: both given, the Newton test of
      ``xfsi_solver.tools.block_convergence.BlockConvergence``, with these absolute tolerances on the momentum
      residual (v) and on the residuals of the mass equations and constraints (p, ...).
    - ``snes_converged_reason_on``: False drops ``snes_converged_reason`` from the PETSc options.
    - ``interface_ale``, ``interface_ale_quadrature_degree``, ``interface_ale_rows``: the interface ALE terms
      of ``xfsi_solver.tools.interface_ale.InterfaceALE``, added to every assembled Jacobian.
    - ``interface_pressure_traction_jacobian`` and its quadrature degree: the terms of
      ``xfsi_solver.tools.interface_pressure_traction``, which change only the Jacobian.
    - ``newton_log_path``: record every Newton iterate there, by ``xfsi_solver.tools.newton_log.NewtonLog``.

    The options are checked when they are created.
    """

    gamma_reassemble: float | None = 0.05
    max_quadrature_degree: int | None = None
    velocity_split: str | None = None
    predict_displacements: bool = True
    skip_dirichlet_lifting: bool = True
    snes_atol_momentum: float | None = None
    snes_atol_mass: float | None = None
    snes_converged_reason_on: bool = True
    interface_ale: bool = False
    interface_ale_quadrature_degree: int | None = None
    interface_ale_rows: tuple = ("momentum", "mass")
    interface_pressure_traction_jacobian: bool = False
    interface_pressure_traction_quadrature_degree: int | None = None
    newton_log_path: str | None = None

    def __post_init__(self):
        check_interface_ale_rows(self.interface_ale_rows)
        check_interface_pressure_traction_jacobian(
            self.interface_pressure_traction_jacobian,
            self.interface_ale,
            self.interface_pressure_traction_quadrature_degree,
        )
        if self.velocity_split not in VELOCITY_SPLITS:
            raise ValueError(f"velocity_split must be one of {VELOCITY_SPLITS}, not {self.velocity_split!r}")


# The option sets of xfsi_solver.petsc_options, which the summary describes in words; others are listed
_ITERATIVE = [fsi2d.DEFAULT_ITERATIVE_SOLVER_OPTIONS, fsi3d.DEFAULT_ITERATIVE_SOLVER_OPTIONS]
_MUMPS_ON_SOLID = [fsi2d.MUMPS_ON_SOLID, fsi3d.MUMPS_ON_SOLID]
_DIRECT = [fsi2d.DEFAULT_DIRECT_SOLVER_OPTIONS, fsi3d.DEFAULT_DIRECT_SOLVER_OPTIONS]


def linear_solve_description(options: dict, pressure_names: list[str]) -> str:
    """The linear solve of the PETSc options ``options``, for the summary at the end of a run: in words for
    the option sets of ``xfsi_solver.petsc_options``, listed for others. ``pressure_names`` are the unknowns
    of the pressure split. Reads the keys it needs, so call it before the time loop, to fail early."""
    if options in _ITERATIVE or options in _MUMPS_ON_SOLID:

        def smoothing_description(prefix):
            """The GAMG smoothing of the sub-KSP with the options prefix ``prefix``."""
            description = (
                f"{options[prefix + 'mg_levels_ksp_type']} with {options[prefix + 'mg_levels_pc_type']} smoothing"
            )
            details = []
            if prefix + "mg_levels_ksp_max_it" in options:
                details.append(f"{options[prefix + 'mg_levels_ksp_max_it']} steps")
            if prefix + "mg_levels_pc_sor_omega" in options:
                details.append(f"omega = {options[prefix + 'mg_levels_pc_sor_omega']}")
            return description + (f" ({', '.join(details)})" if details else "")

        if options in _ITERATIVE:
            v_pc_description = (
                "one V-cycle of GAMG built from A (rigid body modes as near-nullspace),\n"
                f"      {smoothing_description('fieldsplit_v_0_')}"
            )
        else:
            s_prefix, f_prefix = "fieldsplit_v_0_fieldsplit_s_", "fieldsplit_v_0_fieldsplit_f_"
            if options[f_prefix + "pc_type"] == "gamg":
                f_description = (
                    f"one V-cycle of GAMG\n      (translations as near-nullspace), {smoothing_description(f_prefix)}"
                )
            else:
                f_pc_name = {"bjacobi": "block Jacobi"}.get(
                    options[f_prefix + "pc_type"], options[f_prefix + "pc_type"]
                )
                f_description = f"{f_pc_name} with {options[f_prefix + 'sub_pc_type'].upper()} on each rank"
            v_pc_description = (
                f"a {options['fieldsplit_v_0_pc_fieldsplit_type']} fieldsplit of A into the velocity dofs on\n"
                f"      solid cells (with the interface), by {options[s_prefix + 'pc_factor_mat_solver_type'].upper()} "
                f"{options[s_prefix + 'pc_type'].upper()}, and the fluid dofs, by {f_description}"
            )
        p_pc_description = options["fieldsplit_p_1_pc_type"]
        if p_pc_description == "hypre":
            p_pc_description += f" {options.get('fieldsplit_p_1_pc_hypre_type', 'boomeramg')}"  # the default type
            if "fieldsplit_p_1_pc_hypre_boomeramg_strong_threshold" in options:
                p_pc_description += (
                    f" (strong threshold {options['fieldsplit_p_1_pc_hypre_boomeramg_strong_threshold']})"
                )
        if len(pressure_names) == 1:
            fact_type = options["pc_fieldsplit_schur_fact_type"]
            factor = f"on the nest Jacobian, preconditioned by the\n    {fact_type} Schur factor, "
        else:
            factor = (
                f"preconditioned by the\n    {options['pc_fieldsplit_schur_fact_type']} Schur factor over v and "
                f"({', '.join(pressure_names)}), "
            )
        return (
            f"{options['ksp_type'].upper()} (rtol {options['ksp_rtol']:g}, atol {options['ksp_atol']:g}) {factor}"
            f"{v_pc_description}, for A^{{-1}},\n"
            f"    one V-cycle of {p_pc_description} on -B diag(A)^{{-1}} G "
            f"({options['pc_fieldsplit_schur_precondition']}), for S^{{-1}}\n"
        )
    if options in _DIRECT:
        return f"{options['pc_factor_mat_solver_type'].upper()} {options['pc_type'].upper()}\n"
    return "custom PETSc options\n" + "".join(f"    {k}: {v}\n" for k, v in options.items())


class FSINewtonSolver:
    """Newton's method on (v, p, ...) for one time step, with the residual ``residual`` of ``forms`` (with
    any terms the application adds), the Dirichlet conditions ``bcs`` of v, and the displacements set from v
    by ``displacements`` after every linear solve.

    ``solver_options`` are the PETSc options of the SNES and its KSP. With a fieldsplit (``pc_type``
    ``fieldsplit``), the splits are v (``v_0``) and the pressures (``p_1``): p, and the further unknowns with
    ``pressure=True``. The Jacobian is then a nest matrix with one pressure, and a monolithic one with more,
    whose Schur complement approximation over both pressures a nest matrix cannot give; with the interface ALE
    terms it is a nest matrix too, with one pressure, with any options. MUMPS factorizes a nest matrix as it is.

    :meth:`solve_step` solves one time step. :meth:`attach_newton_log` sets the Newton log, which needs the
    time of the start state. :meth:`destroy` destroys the solvers, collectively.
    """

    def __init__(
        self,
        domain: FSIDomain,
        fields: FSIFields,
        forms: FSIForms,
        residual: ufl.Form,
        bcs: list[dolfinx.fem.DirichletBC],
        displacements: DisplacementUpdate,
        solver_options: dict,
        options: NewtonOptions,
    ):
        self.domain = domain
        self.fields = fields
        self.forms = forms
        self.bcs = bcs
        self.displacements = displacements
        self.solver_options = solver_options
        self.options = options
        self._jacobian_hooks = []
        self._destroy_hooks = []
        self._jacobian_operator = None
        self.newton_log = None
        f, o = fields, options
        comm = domain.mesh.comm

        # Set the quadrature degree before taking derivatives, so that the Jacobian blocks and the interface
        # ALE terms are integrated with the quadrature of the residual.
        residual_blocks = ufl.extract_blocks(residual)
        self.residual_blocks = [fix_quadrature_degree(form, o.max_quadrature_degree) for form in residual_blocks]

        # The interface pressure traction terms change only the Jacobian, so they are not in the residual.
        traction = None
        if o.interface_pressure_traction_jacobian:
            traction = interface_pressure_traction_form(
                f.test("v"),
                forms.dt,
                forms.theta,
                f.v,
                f.v_old,
                f.p,
                f.u_f,
                f.u_f_old,
                domain.ds_interface_fluid,
                o.interface_pressure_traction_quadrature_degree,
            )
        jacobian = jacobian_blocks(self.residual_blocks, f.unknowns, traction, o.max_quadrature_degree)

        pressure_blocks = f.pressure_blocks
        if sorted([0, *pressure_blocks]) != list(range(len(f.unknowns))):
            raise ValueError("Every unknown besides v must be a pressure, for the splits of the linear solve")
        self.pressure_names = [f.names[k] for k in pressure_blocks]
        self.use_fieldsplit = solver_options.get("pc_type") == "fieldsplit"
        if len(pressure_blocks) == 1:
            # The fieldsplit takes the (v, v) and (p, p) blocks of the Jacobian, which a nest matrix holds as
            # separate matrices, and the interface ALE terms are added to its (v, v) and (p, v) blocks.
            self.kind = "nest" if self.use_fieldsplit or o.interface_ale else None
        else:
            # One monolithic matrix, also for the fieldsplit, whose splits are set by index sets below: the
            # selfp approximation of the Schur complement over the pressures, a product of the off-diagonal
            # blocks, is not formed from the submatrices of a nest matrix over two pressures.
            self.kind = None
        petsc_options = solver_options
        if not o.snes_converged_reason_on:
            petsc_options = {key: value for key, value in solver_options.items() if key != "snes_converged_reason"}
        self.problem = dolfinx.fem.petsc.NonlinearProblem(
            self.residual_blocks,
            f.unknowns,
            J=jacobian,
            bcs=bcs,
            petsc_options_prefix="solver_",
            entity_maps=domain.entity_maps,
            kind=self.kind,
            petsc_options=petsc_options,
        )

        opts = PETSc.Options()
        opts["options_left"] = None

        if self.use_fieldsplit:
            self._set_up_fieldsplit(comm, opts)

        # The linear solve for the end-of-run summary, built here so that options without the keys it
        # reads fail before the time loop, not after it
        self._linear_solve_description = linear_solve_description(solver_options, self.pressure_names)

        # Add extra callbacks to change how residual and jacobian is assembled.
        solver = self.problem.solver
        J_mat, P_mat, (fem_jacobian, jac_args, jac_kargs) = solver.getJacobian()
        self._J_mat, self._P_mat = J_mat, P_mat
        self._fem_jacobian = (fem_jacobian, jac_args, jac_kargs)

        # State of the Jacobian reuse. previous_norm is the residual norm at the previous Newton iterate of
        # the current time step.
        self.jacobian_state = {"assembled": False, "previous_norm": None, "num_assemblies": 0, "inner_split_set": False}
        solver.setJacobian(self._wrapped_jacobian, J_mat, P_mat)

        self.num_v = f.V.dofmap.index_map.size_local * f.V.dofmap.index_map_bs

        self.interface_ale_terms = None
        if o.interface_ale:
            self.interface_ale_terms = InterfaceALE(
                # The momentum and mass residuals; a constraint of the solid does not depend on u_f.
                self.residual_blocks[:2],
                f.u_f,
                f.V,
                domain.cell_tags,
                domain.facet_tags,
                domain.fluid_tag,
                domain.interface_tag,
                domain.entity_maps,
                bcs,
                displacements.theta,
                displacements.dt,
                quadrature_degree=o.interface_ale_quadrature_degree,
                rows=o.interface_ale_rows,
                block_spaces=f.spaces if self.kind is None else None,
            )

        # A KSP has one post-solve hook, so KSPConvCheck, which sets its own, cannot be attached to this KSP. A
        # failed linear solve makes the SNES stop with DIVERGED_LINEAR_SOLVE, which check_converged reports.
        solver.getKSP().setPostSolve(self._post_velocity_solve_update)

        self.lifting_hooks = (
            dirichlet_lifting.skip_dirichlet_lifting(self.problem) if o.skip_dirichlet_lifting else None
        )
        if self.lifting_hooks is not None:
            solver.setFunction(self.lifting_hooks["residual"], self.problem.b)
            solver.setLineSearchPreCheck(self.lifting_hooks["set_dirichlet_update"])

        if self.lifting_hooks is not None or o.predict_displacements:
            solver.setInitialGuess(self._initial_guess)

        self.block_convergence = None

    # Set-up

    def _set_up_fieldsplit(self, comm, opts) -> None:
        f, problem, solver_options = self.fields, self.problem, self.solver_options
        V = f.V
        if self.kind == "nest":
            is_v, is_p = problem.A.getNestISs()[0]
        else:
            # Each rank holds its owned rows as [v | p | ...], from its first global row on, and offsets[k] is
            # where block k starts within them.
            offsets, _ = problem.b.getAttr("_blocks")
            first_row = problem.A.getOwnershipRange()[0]
            rows_v = first_row + np.arange(offsets[0], offsets[1])
            rows_p = first_row + np.concatenate([np.arange(offsets[k], offsets[k + 1]) for k in f.pressure_blocks])
            is_v = PETSc.IS().createGeneral(rows_v.astype(PETSc.IntType), comm=comm)
            is_p = PETSc.IS().createGeneral(rows_p.astype(PETSc.IntType), comm=comm)

        if self.options.velocity_split is None:
            is_v.setBlockSize(V.dofmap.index_map_bs)
            is_v.compose("nearnullspace", rigid_body_modes(V))

        problem.solver.getKSP().getPC().setFieldSplitIS(("v_0", is_v), ("p_1", is_p))

        # The fieldsplit calls setFromOptions on its sub-KSPs in PCSetUp, in the first solve, after dolfinx
        # means to have deleted the options in petsc_options. Its deletion, under a pushed prefix, has no
        # effect with petsc4py 3.25, so they stay; set those of the sub-KSPs again, so that this does not
        # depend on it.
        opts.prefixPush(problem.solver.getOptionsPrefix())
        for key, value in solver_options.items():
            if key.startswith("fieldsplit_"):
                opts[key] = value
        opts.prefixPop()

        if self.options.velocity_split == "solid_fluid":
            self._inner_split = solid_fluid_velocity_split(self.domain, V)

    def _wrapped_jacobian(self, snes: PETSc.SNES, x: PETSc.Vec, J: PETSc.Mat, P: PETSc.Mat) -> None:
        state, o = self.jacobian_state, self.options
        norm = snes.getFunctionNorm()  # residual norm at the current iterate x
        previous_norm = state["previous_norm"] if snes.getIterationNumber() > 0 else None
        state["previous_norm"] = norm
        # Reuse J if the last Newton iteration converged fast enough, or at the first iteration of a time step,
        # where there is no rate yet. Leaving J unchanged makes PETSc skip PCSetUp, so the fieldsplit
        # submatrices and the factorizations are reused too. With gamma_reassemble=None, J is never reused.
        reuse = o.gamma_reassemble is not None and state["assembled"]
        if reuse and (previous_norm is None or norm <= o.gamma_reassemble * previous_norm):
            return
        fem_jacobian, jac_args, jac_kargs = self._fem_jacobian
        if self._jacobian_operator is not None:
            # J is an operator; the matrix to assemble is P
            fem_jacobian(snes, x, P, P, *jac_args, **jac_kargs)
            assembled = P
        else:
            fem_jacobian(snes, x, J, P, *jac_args, **jac_kargs)
            assembled = J
        if self.interface_ale_terms is not None:
            self.interface_ale_terms.add(assembled)
        state["assembled"] = True
        state["num_assemblies"] += 1
        for hook in self._jacobian_hooks:
            hook(snes, assembled)

        if self.use_fieldsplit and o.velocity_split is not None and not state["inner_split_set"]:
            # The sub-KSPs of the outer split exist only after its PCSetUp, which needs the assembled J.
            # PCSetUp, not KSPSetUp, which here leaves FGMRES with nest work vectors that are not set up.
            ksp = snes.getKSP()
            ksp.setOperators(J, P)
            ksp.getPC().setUp()
            ksp_v, _ = ksp.getPC().getFieldSplitSubKSP()
            ksp_v.getPC().setFieldSplitIS(*self._inner_split)
            state["inner_split_set"] = True

    def _post_velocity_solve_update(self, ksp: PETSc.KSP, b: PETSc.Vec, x: PETSc.Vec) -> None:
        """Update the displacements to the next Newton iterate. Called at the end of the linear solve, where x
        is the Newton update Y of (v, p, ...) and v still holds the current iterate, before SNES sets the next
        iterate to v - Y and evaluates the residual there."""
        if self.lifting_hooks is not None:
            # Zero the update on the Dirichlet dofs before v is updated with it: the line-search pre-check that
            # does so comes after this hook.
            self.lifting_hooks["set_dirichlet_update"](self.problem.solver.getSolution(), x)
        # The owned v rows come first in x, or are its first block if x is a nest vector.
        x_v = x.getNestSubVecs()[0] if x.getType() == PETSc.Vec.Type.NEST else x
        v = self.fields.v
        v.x.array[: self.num_v] -= x_v.getArray(readonly=True)[: self.num_v]
        v.x.scatter_forward()
        self.displacements.update()

    def _initial_guess(self, snes: PETSc.SNES, x: PETSc.Vec) -> None:
        """SNES calls this once per solve, before it evaluates the residual of the initial guess x, when v is
        still v_old."""
        if self.lifting_hooks is not None:
            # The Dirichlet values of v of the new step, in x.
            self.lifting_hooks["set_dirichlet_values"](snes, x)
        if self.options.predict_displacements:
            # The displacements become u_s_old + dt * v_old, and the same on the interface.
            self.displacements.update()

    def attach_newton_log(self, restart: bool, t: float, dt: float) -> None:
        """Set the Newton log of ``options.newton_log_path``, if given, and the Newton test of the block
        tolerances, if given. ``t`` is the time of the start state, from which a restart drops the later
        rows of an existing log."""
        o, comm = self.options, self.domain.mesh.comm
        if o.newton_log_path is not None:
            self.newton_log = NewtonLog(
                o.newton_log_path, field_blocks(self.problem, self.fields.names), comm, restart, t, dt
            )
            self.problem.solver.setMonitor(self.newton_log)
        self.block_convergence = momentum_mass_convergence(
            self.problem, self.fields.names, o.snes_atol_momentum, o.snes_atol_mass, comm
        )

    # Research hooks: not part of the public interface

    def _add_jacobian_hook(self, hook) -> None:
        """Call ``hook(snes, assembled)`` after every assembly of the Jacobian, with the assembled matrix."""
        self._jacobian_hooks.append(hook)

    def _set_jacobian_operator(self, factory) -> PETSc.Mat:
        """Solve with the operator ``factory(P)`` as the Jacobian, with the assembled matrix P (with the
        interface ALE terms) as the preconditioner matrix. Returns the operator."""
        operator = factory(self._J_mat)
        self._jacobian_operator = operator
        self.problem.solver.setJacobian(self._wrapped_jacobian, operator, self._J_mat)
        return operator

    def _on_destroy(self, hook) -> None:
        self._destroy_hooks.append(hook)

    # Solving

    @property
    def solver(self) -> PETSc.SNES:
        return self.problem.solver

    def solve_step(self, t: float) -> dict:
        """Solve the time step to time ``t``. Return its Newton iterations, Jacobian assemblies and linear
        iterations. Convergence is checked by the caller."""
        if self.newton_log is not None:
            self.newton_log.start_step(t)
        num_assemblies_before = self.jacobian_state["num_assemblies"]
        self.problem.solve()
        solver = self.solver
        return {
            "iterations": solver.getIterationNumber(),
            "assemblies": self.jacobian_state["num_assemblies"] - num_assemblies_before,
            "linear_iterations": solver.getLinearSolveIterations(),
        }

    @property
    def num_assemblies(self) -> int:
        return self.jacobian_state["num_assemblies"]

    # Summary

    def description(self) -> dict:
        """The set-up of the solver, for the summary at the end of a run."""
        o = self.options
        if o.gamma_reassemble is None:
            reuse = "none, reassembled in every Newton iteration"
        else:
            reuse = (
                "reassembled when ||R_l|| > gamma_reassemble * ||R_(l-1)||, "
                f"with gamma_reassemble = {o.gamma_reassemble!r}"
            )
        if o.predict_displacements:
            initial_guess = "the previous step, with the displacements predicted from dt * v_old"
        else:
            initial_guess = "the previous step"
        if o.skip_dirichlet_lifting:
            initial_guess += ", with the Dirichlet values of the step set in it"
            dirichlet = "skipped, since every Newton iterate holds the values exactly"
        else:
            dirichlet = "in every residual evaluation (dolfinx's assemble_residual)"
        newton_test = (
            self.block_convergence.description()
            if self.block_convergence is not None
            else "PETSc's, ||R|| <= snes_atol or snes_rtol ||R_0||"
        )
        return {
            "quadrature": quadrature_description(o.max_quadrature_degree),
            "interface_ale": interface_ale_description(
                o.interface_ale, o.interface_ale_quadrature_degree, o.interface_ale_rows
            ),
            "traction": interface_pressure_traction_description(
                o.interface_pressure_traction_jacobian, o.interface_pressure_traction_quadrature_degree
            ),
            "unknowns": ", ".join(self.fields.names),
            "newton_test": newton_test,
            "linear_solve": self._linear_solve_description,
            "initial_guess": initial_guess,
            "dirichlet": dirichlet,
            "reuse": reuse,
        }

    def destroy(self) -> None:
        """Destroy the SNES, with the factorizations and AMG hierarchies of its linear solver, and whatever the
        research hooks set up. Collective: destroying them is, so call it on all ranks at the same point
        instead of leaving it to garbage collection, which can run at different points on different ranks."""
        self.problem.solver.destroy()
        for hook in self._destroy_hooks:
            hook()


def solid_fluid_velocity_split(domain: FSIDomain, V: dolfinx.fem.FunctionSpace) -> tuple:
    """The splits ``("s", is_v_s)`` and ``("f", is_v_f)`` of the velocity block into the velocity dofs on solid
    cells (with the interface) and the fluid dofs, in the numbering of the v block, which the outer fieldsplit
    takes from the Jacobian as is: V's own global numbering. GAMG on the fluid dofs aggregates per node, with
    the translations as near-nullspace."""
    comm = domain.mesh.comm
    bs = V.dofmap.index_map_bs
    num_owned_nodes = V.dofmap.index_map.size_local
    solid_nodes = dolfinx.fem.locate_dofs_topological(
        V, domain.mesh.topology.dim, domain.cell_tags.find(domain.solid_tag)
    )
    solid_nodes = solid_nodes[solid_nodes < num_owned_nodes]
    in_solid = np.zeros(bs * num_owned_nodes, dtype=bool)
    in_solid[(bs * solid_nodes[:, None] + np.arange(bs)).ravel()] = True
    offset = bs * V.dofmap.index_map.local_range[0]
    is_v_s = PETSc.IS().createGeneral((offset + np.flatnonzero(in_solid)).astype(PETSc.IntType), comm=comm)
    is_v_f = PETSc.IS().createGeneral((offset + np.flatnonzero(~in_solid)).astype(PETSc.IntType), comm=comm)
    is_v_f.setBlockSize(bs)
    return ("s", is_v_s), ("f", is_v_f)
