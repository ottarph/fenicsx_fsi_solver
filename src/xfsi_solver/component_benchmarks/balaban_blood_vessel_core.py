# Copyright (C) 2027 Ottar Hellan
#
# SPDX-License-Identifier: MIT

"""A blood vessel problem after ``xfsi_solver.component_benchmarks.balaban_blood_vessel`` on the FSI core of
``xfsi_solver.fsi``, with the Jacobians of the core: J_0, interface ALE, and the exact Jacobian.

The domain, the mesh and the materials are those of the thesis, but the problem is not: the velocity is continuous
over the interface, the displacements are condensed out, the mesh motion is harmonic, with the mesh fixed at the
ends, and the pressure pulse is a load on the walls in the reference configuration. The fluid pressure is an unknown
on the interface, where the mass equation holds, so the walls move the fluid, and the ends are free of traction.
"""

import argparse

import dolfinx
import dolfinx.fem.petsc
import numpy as np
import scipy.sparse
import ufl
from petsc4py import PETSc

from xfsi_solver.component_benchmarks.balaban_blood_vessel import MARKERS, create_domain, pulse
from xfsi_solver.fsi.displacement import DisplacementUpdate
from xfsi_solver.fsi.fields import FSIFields
from xfsi_solver.fsi.forms import FSIForms, NavierStokes, StVenantKirchhoff
from xfsi_solver.fsi.newton import FSINewtonSolver, NewtonOptions
from xfsi_solver.mesh_motion import harmonic_mesh_motion
from xfsi_solver.petsc_options.fsi2d import DEFAULT_DIRECT_SOLVER_OPTIONS
from xfsi_solver.research.exact_jacobian import fluid_ale_derivative

JACOBIANS = ("full", "interface_ale", "j0")


class _ExactJacobian:
    """The python context of the exact Jacobian x -> P x + C (E(S x) - S x) on nest vectors, in serial, with P the
    Jacobian with the interface ALE terms, C the derivative of the residual with respect to u_f, S the map from the
    Newton system to the interface values of u_f and E the mesh motion."""

    def __init__(self, P, fluid_ale, displacements):
        self.P, self.data, self.displacements = P, fluid_ale["data"], displacements
        self.S = self._csr(self.data["S"])

    @staticmethod
    def _csr(A):
        indptr, indices, values = A.getValuesCSR()
        return scipy.sparse.csr_matrix((values, indices, indptr), shape=A.getSize())

    def update(self):
        self.C = self._csr(self.data["C"])

    def mult(self, mat, x, y):
        interface = self.S @ np.concatenate([sub.getArray(readonly=True) for sub in x.getNestSubVecs()])
        self.P.mult(x, y)
        interior = self.C @ (self.displacements.extend(interface) - interface)
        start = 0
        for sub in y.getNestSubVecs():
            sub.array[:] += interior[start : start + sub.getLocalSize()]
            start += sub.getLocalSize()


def solve(
    jacobian="interface_ale",
    dt=0.5,
    num_steps=1,
    rho_s=4.0,
    amplitude=0.05,
    atol=1e-10,
    max_it=50,
    diagonal="crossed",
    refinement=1,
):
    """Solve ``num_steps`` steps from rest with the Jacobian ``jacobian``, one of ``JACOBIANS``, assembled in every
    iteration, without line search, from the state of the previous step. Return the residual norms of each step; the
    last is of the step that failed, if one did."""
    if jacobian not in JACOBIANS:
        raise ValueError(f"jacobian must be one of {JACOBIANS}, not {jacobian!r}")
    domain = create_domain(diagonal, refinement)
    forms = FSIForms(
        domain.mesh,
        fluid=NavierStokes(rho=1.0, nu=0.002),
        solid=StVenantKirchhoff(rho=rho_s, mu=5.0, lambda_=2.0),
        dt=dt,
        theta=0.5,
    )
    fields = FSIFields.create(domain, {"U": ("P", 2, (2,)), "V": ("P", 2, (2,)), "P": ("P", 1)})
    clamped = dolfinx.fem.locate_dofs_topological(fields.V, 1, domain.facet_tags.find(MARKERS["solid_end"]))
    bcs = [dolfinx.fem.dirichletbc(np.zeros(2), clamped, fields.V)]
    clamped = dolfinx.fem.locate_dofs_topological(fields.U_s, 1, domain.solid.facet_tags.find(MARKERS["solid_end"]))
    solid_bcs = [dolfinx.fem.dirichletbc(np.zeros(2), clamped, fields.U_s)]
    displacements = DisplacementUpdate(domain, fields, solid_bcs, 0.5, dt, mesh_motion_type=harmonic_mesh_motion)

    load = dolfinx.fem.Function(fields.P)
    residual = forms.build_residual(fields, domain)
    # The pulse pushes the walls out of the fluid, along the outer normal of the fluid.
    normal = ufl.FacetNormal(domain.mesh)
    residual -= forms.dt * load * ufl.inner(normal, fields.test("v")) * domain.ds_interface_fluid

    linear_solver = DEFAULT_DIRECT_SOLVER_OPTIONS | {
        "snes_atol": atol,
        "snes_rtol": 0.0,
        "snes_stol": 0.0,
        "snes_max_it": max_it,
        "snes_divergence_tolerance": 1e30,
        "snes_error_if_not_converged": False,
    }
    if jacobian == "full":
        linear_solver |= {"ksp_type": "fgmres", "ksp_rtol": 1e-12, "ksp_atol": 1e-50, "ksp_max_it": 200}
    options = NewtonOptions(
        gamma_reassemble=None,
        max_quadrature_degree=6,
        predict_displacements=False,
        interface_ale=jacobian != "j0",
        snes_converged_reason_on=False,
    )
    newton = FSINewtonSolver(domain, fields, forms, residual, bcs, displacements, linear_solver, options)
    if jacobian == "full":
        fluid_ale = fluid_ale_derivative(
            residual_blocks=newton.residual_blocks,
            u_f=fields.u_f,
            spaces=fields.spaces,
            entity_maps=domain.entity_maps,
            bcs=bcs,
            problem=newton.problem,
            num_v=newton.num_v,
            v=fields.v,
            interface_u_f=displacements.interface_u_f,
            interface_v=displacements.interface_v,
            scale=0.5 * dt,
        )
        context = _ExactJacobian(newton._J_mat, fluid_ale, displacements)

        def assemble(snes, assembled):
            fluid_ale["assemble"]()
            context.update()

        newton._add_jacobian_hook(assemble)
        newton._on_destroy(fluid_ale["destroy"])
        operator = newton._set_jacobian_operator(
            lambda P: PETSc.Mat().createPython(P.getSizes(), context, comm=P.getComm())
        )
        operator.setUp()
        newton._on_destroy(operator.destroy)

    steps = []
    newton.solver.setMonitor(lambda snes, iteration, norm: steps[-1].append(float(norm)))
    try:
        for n in range(1, num_steps + 1):
            steps.append([])
            load.interpolate(lambda x, n=n: pulse(x[0], n * dt, amplitude))
            newton.solve_step(n * dt)
            if newton.solver.getConvergedReason() <= 0:
                break
            for new, old in ((fields.v, fields.v_old), (fields.u_s, fields.u_s_old), (fields.u_f, fields.u_f_old)):
                old.x.array[:] = new.x.array
    finally:
        newton.destroy()
        displacements.destroy()
    return steps


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--jacobian", choices=JACOBIANS, nargs="+", default=list(JACOBIANS))
    parser.add_argument("--num-steps", type=int, default=1)
    parser.add_argument("--dt", type=float, default=0.5)
    parser.add_argument("--rho-s", type=float, default=4.0)
    parser.add_argument("--amplitude", type=float, default=0.05)
    parser.add_argument("--atol", type=float, default=1e-10)
    parser.add_argument("--refinement", type=int, default=1)
    args = vars(parser.parse_args())
    for jacobian in args.pop("jacobian"):
        steps = solve(jacobian, **args)
        iterations = [len(norms) - 1 for norms in steps]
        converged = len(steps) - (not steps[-1][-1] <= args["atol"])
        print(
            f"{jacobian}: {converged} of {args['num_steps']} steps, {sum(iterations)} iterations, {iterations[:12]}, "
            f"|R| {' '.join(f'{norm:.1e}' for norm in steps[-1][:12])}",
            flush=True,
        )


if __name__ == "__main__":
    main()
