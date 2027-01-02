# Copyright (C) 2026 Ottar Hellan
#
# SPDX-License-Identifier: MIT

"""Partitioned Newton for ALE fluid-structure interaction, with the tangent by automatic differentiation.

The problem is a pressure pulse in a 2D channel with an elastic wall, after M. A. Fernandez and M. Moubachir, "A
Newton method using exact Jacobians for solving fluid-structure coupling", INRIA RR-5085 (2004). As there, each time
step solves u_s - S(F(u_s)) = 0 for the displacement u_s of the solid, with the fluid solver F (mesh motion, then
Navier-Stokes) and the solid solver S. The paper derives the tangent, with its shape derivatives, by hand. Here
``Channel.residual`` only calls the two solvers, and ``xfsi_solver.tools.taped_newton`` gets the tangent from them.

The fluid form is pulled back to the reference domain, so the mesh displacement is a coefficient like any other. The
scheme is the paper's for the fluid, implicit Euler with semi-implicit convection, which makes the fluid solver
linear. With implicit convection, the fluid's own Newton iteration failed after a few time steps. The solid is
St. Venant-Kirchhoff or linearly elastic, with a backward difference in time. The inlet pressure lasts for 3 ms, as
in the paper. CGS units.

The default viscosity is ten times that of blood. At 0.035 the flow is unstable at the open inlet, where nothing
stabilises it: the largest velocity, there, grows without bound after about 5 ms and the solvers then fail.

All fields live on one mesh, and each solver pins the dofs that it does not use. The solid's form holds the fluid's
momentum residual, whose test functions are continuous over the interface: this is the fluid's load on the solid.

    python -m xfsi_solver.scripts.partitioned_newton_taped --nx 40 --steps 10
"""

import argparse
import time

import dolfinx
import dolfinx.fem.petsc
import dolfinx_adjoint
import numpy as np
import pyadjoint
import ufl
from mpi4py import MPI
from petsc4py import PETSc

from xfsi_solver.tools.taped_newton import newton_solver, taped_value, update_inputs

LENGTH, RADIUS, THICKNESS = 5.0, 0.5, 0.1
RHO_F, RHO_S, E_S, NU_S = 1.0, 1.2, 3e6, 0.3
MU_S, LAMBDA_S = E_S / 2 / (1 + NU_S), E_S * NU_S / (1 + NU_S) / (1 - 2 * NU_S)
INLET_PRESSURE, PULSE_DURATION = 1.3332e4, 3e-3
FLUID, SOLID, INLET = 1, 2, 1

LU = {
    "ksp_type": "preonly",
    "pc_type": "lu",
    "pc_factor_mat_solver_type": "mumps",
    "ksp_error_if_not_converged": True,
}
LINEAR = LU | {"snes_type": "ksponly"}
# The solver starts from its last solution, so close to convergence the absolute tolerance is the one that is met.
NONLINEAR = LU | {
    "snes_type": "newtonls",
    "snes_linesearch_type": "none",
    "snes_rtol": 1e-11,
    "snes_atol": 1e-8,
    "snes_stol": 1e-13,
    "snes_error_if_not_converged": True,
}
COUPLED = {
    "snes_type": "newtonls",
    "snes_linesearch_type": "none",
    "snes_rtol": 0.0,
    "snes_stol": 0.0,
    "snes_atol": 1e-9,
    "snes_max_it": 10,
    "snes_error_if_not_converged": True,
    "ksp_type": "gmres",
    "ksp_rtol": 1e-8,
    "ksp_gmres_restart": 100,
    "pc_type": "none",
}


class Channel:
    """The upper half of the channel and its wall, with the fluid and the solid solver of one time step."""

    def __init__(self, nx=40, ny=12, dt=1e-3, solid="stvk", mu_f=0.35, comm=MPI.COMM_WORLD):
        self.dt, self.linear_solid, self.t = dt, solid == "linear", 0.0
        self.mu_f = mu_f
        height = RADIUS + THICKNESS
        mesh = dolfinx.mesh.create_rectangle(comm, [(0.0, 0.0), (LENGTH, height)], (nx, ny))
        tdim, eps = mesh.topology.dim, 1e-9
        for dim in (tdim - 1, tdim):
            mesh.topology.create_connectivity(dim, tdim)
        cell_map = mesh.topology.index_map(tdim)
        cells = np.arange(cell_map.size_local + cell_map.num_ghosts, dtype=np.int32)
        markers = np.full_like(cells, FLUID)
        markers[dolfinx.mesh.locate_entities(mesh, tdim, lambda x: x[1] > RADIUS - eps)] = SOLID
        cell_tags = dolfinx.mesh.meshtags(mesh, tdim, cells, markers)
        if not np.isclose(ny * RADIUS / height, round(ny * RADIUS / height)):
            raise ValueError(f"ny = {ny} puts no mesh line on the interface: use a multiple of 6")
        inlet = dolfinx.mesh.locate_entities_boundary(
            mesh, tdim - 1, lambda x: np.isclose(x[0], 0.0) & (x[1] < RADIUS + eps)
        )
        facet_tags = dolfinx.mesh.meshtags(mesh, tdim - 1, np.sort(inlet), np.full(len(inlet), INLET, np.int32))
        dx = ufl.Measure("dx", mesh, subdomain_data=cell_tags, metadata={"quadrature_degree": 6})
        self.dx_f, self.dx_s = dx(FLUID), dx(SOLID)
        self.ds_inlet = ufl.Measure("ds", mesh, subdomain_data=facet_tags)(INLET)
        self.mesh = mesh

        self.V = V = dolfinx.fem.functionspace(mesh, ("Lagrange", 2, (mesh.geometry.dim,)))
        self.Q = Q = dolfinx.fem.functionspace(mesh, ("Lagrange", 1))

        def dofs(space, tag):
            return dolfinx.fem.locate_dofs_topological(space, tdim, cell_tags.find(tag))

        def others(space, used):
            index_map = space.dofmap.index_map
            return np.setdiff1d(np.arange(index_map.size_local + index_map.num_ghosts, dtype=np.int32), used)

        def pin(dofs_):
            return dolfinx.fem.dirichletbc(np.zeros(mesh.geometry.dim), dofs_, V)

        fluid, self.solid_dofs = dofs(V, FLUID), dofs(V, SOLID)
        self.interface = np.intersect1d(fluid, self.solid_dofs)
        ends = dolfinx.fem.locate_dofs_geometrical(V, lambda x: np.isclose(x[0], 0.0) | np.isclose(x[0], LENGTH))
        axis = dolfinx.fem.locate_dofs_geometrical(V, lambda x: np.isclose(x[1], 0.0))
        V_y, _ = V.sub(1).collapse()
        axis_y = dolfinx.fem.locate_dofs_geometrical((V.sub(1), V_y), lambda x: np.isclose(x[1], 0.0))
        self.bcs_mesh = [pin(np.setdiff1d(np.union1d(ends, axis), self.solid_dofs))]
        self.bcs_fluid = [
            pin(others(V, fluid)),
            dolfinx.fem.dirichletbc(dolfinx.fem.Function(V_y), axis_y, V.sub(1)),
            dolfinx.fem.dirichletbc(0.0, others(Q, dofs(Q, FLUID)), Q),
        ]
        self.bcs_solid = [pin(others(V, self.solid_dofs)), pin(np.intersect1d(ends, self.solid_dofs))]

        # The last time step: fluid velocity and mesh displacement, and the last two solid displacements.
        self.v_n, self.d_n, self.u_n, self.u_nn = (dolfinx_adjoint.Function(V) for _ in range(4))
        self.inlet_pressure = dolfinx.fem.Constant(mesh, INLET_PRESSURE)
        # Adds no value, but the diagonal entries of the pinned dofs to the sparsity pattern.
        self.zero = dolfinx.fem.Constant(mesh, 0.0)
        # The tape has only weak references to the problems, and builds those that are gone again.
        self.problems = []

    def solve(self, problem):
        self.problems.append(problem)
        return problem.solve()

    def fluid_momentum(self, v, p, d, dv):
        """The fluid's momentum residual, pulled back to the reference domain by the mesh displacement d."""
        Id = ufl.Identity(self.mesh.geometry.dim)
        F, F_n = Id + ufl.grad(d), Id + ufl.grad(self.d_n)
        J, J_n = ufl.det(F), ufl.det(F_n)

        def grad(w):
            return ufl.grad(w) * ufl.inv(F)

        advection = self.v_n - (d - self.d_n) / self.dt
        sigma = -p * Id + self.mu_f * (grad(v) + grad(v).T)
        n = ufl.FacetNormal(self.mesh)
        return (
            RHO_F / self.dt * ufl.inner(J * v - J_n * self.v_n, dv)
            + RHO_F * J * ufl.inner(grad(v) * advection + v * ufl.tr(grad(advection)), dv)
            + J * ufl.inner(sigma, grad(dv))
        ) * self.dx_f + self.inlet_pressure * ufl.inner(n, dv) * self.ds_inlet

    def solve_fluid(self, u_s):
        """The fluid velocity, the pressure and the mesh displacement for the solid displacement u_s."""
        V, options = self.V, {"petsc_options": LU, "tlm_petsc_options": LU}
        u, v = ufl.TrialFunction(V), ufl.TestFunction(V)
        d_f = self.solve(
            dolfinx_adjoint.LinearProblem(
                ufl.inner(ufl.grad(u), ufl.grad(v)) * self.dx_f + self.zero * ufl.inner(u, v) * self.dx_s,
                self.zero * v[0] * self.dx_f,
                u=dolfinx_adjoint.Function(V),
                bcs=[dolfinx_adjoint.dirichletbc(u_s, self.solid_dofs), *self.bcs_mesh],
                **options,
            )
        )

        v_f, p = dolfinx_adjoint.Function(V), dolfinx_adjoint.Function(self.Q)
        q = ufl.TestFunction(self.Q)
        F = ufl.Identity(self.mesh.geometry.dim) + ufl.grad(d_f)
        divergence = ufl.det(F) * ufl.tr(ufl.grad(v_f) * ufl.inv(F))
        residual = [
            self.fluid_momentum(v_f, p, d_f, v) + self.zero * ufl.inner(v_f, v) * self.dx_s,
            -q * divergence * self.dx_f + self.zero * p * q * self.dx_s,
        ]
        no_slip = dolfinx_adjoint.dirichletbc((d_f - self.d_n) / self.dt, self.interface, V)
        bcs = [no_slip, *self.bcs_fluid]
        options["petsc_options"] = LINEAR
        self.solve(dolfinx_adjoint.NonlinearProblem(residual, [v_f, p], bcs=bcs, kind="mpi", **options))
        return v_f, p, d_f

    def solve_solid(self, v_f, p, d_f):
        """The solid displacement under the load of the fluid."""
        u, v = dolfinx_adjoint.Function(self.V), ufl.TestFunction(self.V)
        Id = ufl.Identity(self.mesh.geometry.dim)
        F = Id + ufl.grad(u)
        strain = ufl.sym(ufl.grad(u)) if self.linear_solid else (F.T * F - Id) / 2
        stress = 2 * MU_S * strain + LAMBDA_S * ufl.tr(strain) * Id
        P = stress if self.linear_solid else F * stress
        acceleration = (u - 2 * self.u_n + self.u_nn) / self.dt**2
        residual = (
            (RHO_S * ufl.inner(acceleration, v) + ufl.inner(P, ufl.grad(v))) * self.dx_s
            + self.fluid_momentum(v_f, p, d_f, v)
            + self.zero * ufl.inner(u, v) * self.dx_f
        )
        options = {"petsc_options": LINEAR if self.linear_solid else NONLINEAR, "tlm_petsc_options": LU}
        return self.solve(dolfinx_adjoint.NonlinearProblem(residual, u, bcs=self.bcs_solid, **options))

    def residual(self):
        """u_s - S(F(u_s)) as a pyadjoint reduced functional of u_s, which the Newton solver differentiates."""
        with pyadjoint.set_working_tape(pyadjoint.Tape()) as tape:
            self.u_s = dolfinx_adjoint.Function(self.V)
            self.v_f, p, self.d_f = self.solve_fluid(self.u_s)
            u_s_hat = self.solve_solid(self.v_f, p, self.d_f)
            residual = dolfinx_adjoint.interpolate(self.u_s - u_s_hat, self.V)
            return pyadjoint.ReducedFunctional(residual, pyadjoint.Control(self.u_s), tape=tape)

    def begin_step(self):
        """Set the inlet pressure of the next time step, and return the displacement extrapolated to it."""
        self.t += self.dt
        self.inlet_pressure.value = INLET_PRESSURE if self.t < PULSE_DURATION + 1e-12 else 0.0
        u_nnn = getattr(self, "u_nnn", self.u_nn)
        u_n, u_nn = self.u_n.x.array, self.u_nn.x.array
        guess = dolfinx_adjoint.Function(self.V)
        guess.x.array[:] = u_n + 1.5 * (u_n - u_nn) - 0.5 * (u_nn - u_nnn.x.array)
        return guess

    def end_step(self):
        """Make the last evaluated state the start of the next time step."""
        self.u_nnn = self.u_nn.copy()
        update_inputs(
            {
                self.v_n: taped_value(self.v_f),
                self.d_n: taped_value(self.d_f),
                self.u_nn: self.u_n.copy(),
                self.u_n: taped_value(self.u_s),
            }
        )


def run(channel, steps, petsc_options=None):
    """Take ``steps`` time steps. Returns the residual norms and the Krylov iterations of each step."""
    residual = channel.residual()
    snes = newton_solver(residual, COUPLED | (petsc_options or {}), "coupled_")
    snes.setConvergenceHistory(reset=True)
    x = snes.getJacobian()[0].createVecRight()
    history = []
    for step in range(steps):
        start = time.perf_counter()
        channel.begin_step()._ad_to_petsc(x)
        snes.solve(None, x)
        channel.end_step()
        norms, iterations = snes.getConvergenceHistory()
        history.append((norms, snes.getLinearSolveIterations()))
        displacement = x.norm(PETSc.NormType.INFINITY)
        PETSc.Sys.Print(
            f"step {step + 1}: {len(norms) - 1} Newton, {history[-1][1]} Krylov iterations, residuals "
            f"{' '.join(f'{r:.1e}' for r in norms)}, displacement {displacement:.9e}, "
            f"{time.perf_counter() - start:.1f} s",
            comm=channel.mesh.comm,
        )
    snes.destroy()
    return history


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--nx", type=int, default=40, help="cells along the channel")
    parser.add_argument("--ny", type=int, default=12, help="cells over its half height and the wall, a multiple of 6")
    parser.add_argument("--dt", type=float, default=1e-3, help="time step (s)")
    parser.add_argument("--steps", type=int, default=10)
    parser.add_argument("--solid", choices=("stvk", "linear"), default="stvk")
    parser.add_argument("--viscosity", type=float, default=0.35, help="of the fluid (poise)")
    args = parser.parse_args()
    run(Channel(args.nx, args.ny, args.dt, args.solid, args.viscosity), args.steps)


if __name__ == "__main__":
    main()
