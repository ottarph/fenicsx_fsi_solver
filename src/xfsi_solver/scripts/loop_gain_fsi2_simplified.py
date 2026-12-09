"""The loop gain of Newton's method in fsi2_simplified: the eigenvalues of largest modulus of B^-1 (J - B) on (v, p),
for its Jacobian approximations B, at the state after one time step, with any of its mesh motions.

    python -m xfsi_solver.scripts.loop_gain_fsi2_simplified --mesh MESH --initial-state-dir DIR --dt DT \\
        --mesh-motion biharmonic_mixed --out-dir OUT

fsi2_simplified solves Newton's method on (v, p) only: after each linear solve, the interface values of the fluid
displacement u_f follow from v by the kinematic relation, u_f = u_f_old + dt (theta v + (1 - theta) v_old), and its
interior from them by the mesh motion, which is linear. The residual R(v, p) depends on v also through u_f, so its
exact Jacobian is

    J = J_0 + theta dt C E K,

with J_0 the derivative with u_f held fixed, C the derivative of the momentum and mass residuals with respect to
u_f, K the map from v to the interface dofs of u_f, at the same nodes, and E the extension of interface values into
the fluid by the mesh motion (the identity on the interface dofs). The approximations B leave out a part D = J - B:

- "J_0": the Jacobian of fsi2_simplified by default, D = theta dt C E K;
- "traction": J_0 + T, with ``interface_pressure_traction_jacobian`` (the derivative T of the pressure's
  interface traction through the interface's motion), D = theta dt C E K - T;
- "interface_ale": with ``interface_ale``, which adds C on the interface columns, D = theta dt C (E - I_i) K,
  where I_i keeps the interface dofs: only the derivatives through the interior mesh nodes are left out.

Near the solution, Newton's error with B obeys e_(k+1) = -B^-1 D e_k, so the modulus of the dominant eigenvalue of
B^-1 D, the loop gain, is its asymptotic contraction factor. B is assembled from the solver's own forms at the
converged state and factorized by MUMPS LU; D is applied as an operator, each product with a solve of the
solver's mesh motion for the interface values theta dt K x (which reuses its factorization; see
``MissingDerivative.extend`` for why from zero and refined), and products with C and T. The eigenvalues come from
SLEPc's Krylov-Schur. The Dirichlet dofs of v are zeroed in x, as the Newton
updates are, and D has no rows there.

fsi2_simplified's forms (``xfsi_solver.fsi.forms.FSIForms``) are the theta-weighted, second-order ones. Writes
``analysis.json`` to ``--out-dir``, with the eigenvalues of each approximation by decreasing modulus.
"""

import argparse
import json
from pathlib import Path

import dolfinx
import dolfinx.fem.petsc
import numpy as np
import ufl
import ufl.algorithms
from mpi4py import MPI
from petsc4py import PETSc

from xfsi_solver import mesh_motion as mesh_motions
from xfsi_solver.solvers.fsi2_simplified import PHYSICAL_MARKERS, solve
from xfsi_solver.tools.interface_ale import InterfaceALE
from xfsi_solver.tools.interface_pressure_traction import interface_pressure_traction_form, jacobian_blocks

APPROXIMATIONS = ("J_0", "traction", "interface_ale")
MESH_MOTIONS = {
    "harmonic": mesh_motions.harmonic_mesh_motion,
    "biharmonic_mixed": mesh_motions.biharmonic_mixed_mesh_motion,
    "biharmonic_c0ip": mesh_motions.biharmonic_c0ip_mesh_motion,
}


class MissingDerivative:
    """The shell context of D = J - B on (v, p) at the state ``state`` of fsi2_simplified's ``step_callback``:
    theta dt C E K x, with the interface dofs of E K x dropped if ``drop_interface``, minus ``T`` x if given.
    ``C_v`` and ``C_p`` are the derivatives of the momentum and mass residuals with respect to u_f, with the
    Dirichlet rows of v zeroed. The state's u_f, its mesh motion unknowns and the Dirichlet values of the mesh
    motion are used as work space in each product and restored after it."""

    def __init__(
        self,
        state,
        C_v: PETSc.Mat,
        C_p: PETSc.Mat,
        drop_interface: bool,
        T: PETSc.Mat | None = None,
        mesh_motion_solves: int = 4,
    ):
        self.state = state
        self.mesh_motion_solves = mesh_motion_solves
        self.C_v, self.C_p, self.T = C_v, C_p, T
        self.drop_interface = drop_interface
        V = state.V
        self.num_v = V.dofmap.index_map.size_local * V.dofmap.index_map_bs
        self.x_v = dolfinx.fem.Function(V)
        self.w = dolfinx.fem.Function(state.U_f)
        self.y_v = C_v.createVecs()[1]
        self.y_p = C_p.createVecs()[1]
        self.bc_dofs = np.unique(np.concatenate([bc.dof_indices()[0] for bc in state.bcs]))
        self.work = None if T is None else T.createVecs()[1]

    def extend(self) -> None:
        """self.w <- E (theta dt K x_v): the mesh motion of the interface values theta dt x_v.

        ``MeshMotion.solve`` takes one Newton step from the current values x, x - A~^-1 (A x - b), with A~^-1 the
        factorization, which is exact only if A~ = A: from the state's u_f it would add (I - A~^-1 A) u_f, a
        constant, to every product. The mixed biharmonic mesh motion leaves a relative residual of 1e-6 to 1e-4
        with its default MUMPS options on FSI2 meshes (harmonic and C0IP: 1e-15). The solve therefore starts
        from zero, which makes it linear in x_v, and is repeated, iterative refinement towards A^-1 b; a fixed
        number of times, the same on every rank."""
        state = self.state
        saved = [u.x.array.copy() for u in state.mesh_motion.unknowns] + [state.u_f_bc.x.array.copy()]
        state.u_f_bc.x.array[:] = 0.0
        state.u_f_bc.x.array[state.interface_u_f] = state.theta * state.dt * self.x_v.x.array[state.interface_v]
        for u in state.mesh_motion.unknowns:
            u.x.array[:] = 0.0
        for _ in range(self.mesh_motion_solves):
            state.mesh_motion.solve()
        self.w.x.array[:] = state.u_f.x.array
        for u, array in zip([*state.mesh_motion.unknowns, state.u_f_bc], saved, strict=True):
            u.x.array[:] = array

    def mult(self, mat, x, y):
        num_v = self.num_v
        self.x_v.x.array[:num_v] = x.getArray(readonly=True)[:num_v]
        self.x_v.x.scatter_forward()
        self.x_v.x.array[self.bc_dofs] = 0.0
        self.extend()
        if self.drop_interface:
            self.w.x.array[self.state.interface_u_f] = 0.0
        self.C_v.mult(self.w.x.petsc_vec, self.y_v)
        self.C_p.mult(self.w.x.petsc_vec, self.y_p)
        y.setArray(np.concatenate([self.y_v.getArray(readonly=True), self.y_p.getArray(readonly=True)]))
        if self.T is not None:
            self.T.mult(x, self.work)
            y.axpy(-1.0, self.work)

    def release(self):
        # not ``destroy``, which petsc4py calls with the shell matrix when that is destroyed
        for obj in (self.y_v, self.y_p, self.work):
            if obj is not None:
                obj.destroy()


class _InverseTimes:
    """The shell context of B^-1 D, with B factorized by MUMPS LU."""

    def __init__(self, B: PETSc.Mat, D: PETSc.Mat):
        self.D = D
        self.ksp = PETSc.KSP().create(B.getComm())
        self.ksp.setOperators(B)
        self.ksp.setType("preonly")
        self.ksp.getPC().setType("lu")
        self.ksp.getPC().setFactorSolverType("mumps")
        self.ksp.setUp()
        self.work = B.createVecs()[1]

    def mult(self, mat, x, y):
        self.D.mult(x, self.work)
        self.ksp.solve(self.work, y)

    def release(self):
        for obj in (self.ksp, self.work):
            obj.destroy()


def dominant_eigenvalues(B: PETSc.Mat, D: PETSc.Mat, nev: int, tol: float = 1e-10) -> dict:
    """The ``nev`` eigenvalues of largest modulus of B^-1 D by Krylov-Schur (SLEPc), as [re, im] by decreasing
    modulus, with their residuals |M x - lambda x| / |lambda| and the number of restarts. Collective."""
    from slepc4py import SLEPc

    context = _InverseTimes(B, D)
    M = PETSc.Mat().createPython(B.getSizes(), context, comm=B.getComm())
    M.setUp()
    eps = SLEPc.EPS().create(B.getComm())
    eps.setOperators(M)
    eps.setProblemType(SLEPc.EPS.ProblemType.NHEP)
    eps.setType(SLEPc.EPS.Type.KRYLOVSCHUR)
    eps.setWhichEigenpairs(SLEPc.EPS.Which.LARGEST_MAGNITUDE)
    eps.setDimensions(nev=nev)
    eps.setTolerances(tol=tol, max_it=1000)
    eps.solve()
    values, errors = [], []
    for k in range(eps.getConverged()):
        values.append(complex(eps.getEigenvalue(k)))
        errors.append(float(eps.computeError(k, SLEPc.EPS.ErrorType.RELATIVE)))
    order = np.argsort(-np.abs(values), kind="stable")
    result = {
        "eigenvalues": [[values[k].real, values[k].imag] for k in order],
        "relative_errors": [errors[k] for k in order],
        "iterations": eps.getIterationNumber(),
    }
    for obj in (eps, M):
        obj.destroy()
    context.release()
    return result


class Analysis:
    """The ``step_callback`` of fsi2_simplified: the dominant eigenvalues of B^-1 (J - B) at the state after the
    step, for each of ``approximations``, into ``self.result``."""

    def __init__(self, nev: int, approximations=APPROXIMATIONS):
        self.nev = nev
        self.approximations = tuple(approximations)
        self.result = None

    def __call__(self, state) -> None:
        if self.result is not None:
            return  # only the first step
        operators, work = loop_gain_operators(state, self.approximations)
        self.result = {"t": state.t, "theta": state.theta, "dt": state.dt, "iteration_spectrum": {}}
        for name, (B, D) in operators.items():
            spectrum = dominant_eigenvalues(B, D, self.nev)
            self.result["iteration_spectrum"][name] = spectrum
            PETSc.Sys.Print(
                f"{name}: rho(B^-1 D) = {abs(complex(*spectrum['eigenvalues'][0])):.4e} "
                f"({spectrum['iterations']} Krylov-Schur restarts)"
            )
        release(operators, work)


def loop_gain_operators(state, approximations=APPROXIMATIONS) -> tuple[dict, list]:
    """The approximations B of fsi2_simplified's Jacobian named in ``approximations``, at the state ``state`` of
    its ``step_callback``, each with the shell matrix of what it leaves out, D = J - B: a dict of name: (B, D),
    and a list of the other objects to destroy, both for :func:`release`. Collective."""
    v, p, u_f = state.v, state.p, state.u_f
    residual_blocks, entity_maps, bcs = state.residual_blocks, state.entity_maps, state.bcs
    max_degree = state.max_quadrature_degree

    def assemble(forms) -> PETSc.Mat:
        matrix = dolfinx.fem.petsc.assemble_matrix(dolfinx.fem.form(forms, entity_maps=entity_maps), bcs=bcs)
        matrix.assemble()
        return matrix

    def shell(B: PETSc.Mat, context: MissingDerivative) -> PETSc.Mat:
        D = PETSc.Mat().createPython(B.getSizes(), context, comm=B.getComm())
        D.setUp()
        return D

    # C: the derivatives of the momentum and mass residuals with respect to u_f; expanding them drops the
    # integrals that do not depend on u_f, those of the solid. The Dirichlet conditions of v zero the rows
    # of their dofs in C_v; they are on V, not on the column space U_f.
    du_f = ufl.TrialFunction(state.U_f)
    C_v, C_p = (
        assemble(ufl.algorithms.expand_derivatives(ufl.derivative(form, u_f, du_f))) for form in residual_blocks
    )
    work = [C_v, C_p]
    operators = {}
    if "J_0" in approximations:
        B = assemble(jacobian_blocks(residual_blocks, (v, p), None, max_degree))
        operators["J_0"] = (B, shell(B, MissingDerivative(state, C_v, C_p, drop_interface=False)))
    if "traction" in approximations:
        forms = state.forms
        traction = interface_pressure_traction_form(
            forms.dv, forms.dt, forms.theta, v, state.v_old, p, u_f, state.u_f_old, state.ds_interface_fluid, None
        )
        B = assemble(jacobian_blocks(residual_blocks, (v, p), traction, max_degree))
        T = B.duplicate(copy=True)
        J_0 = assemble(jacobian_blocks(residual_blocks, (v, p), None, max_degree))
        T.axpy(-1.0, J_0, structure=PETSc.Mat.Structure.DIFFERENT_NONZERO_PATTERN)
        J_0.destroy()
        work.append(T)
        operators["traction"] = (B, shell(B, MissingDerivative(state, C_v, C_p, drop_interface=False, T=T)))
    if "interface_ale" in approximations:
        B = assemble(jacobian_blocks(residual_blocks, (v, p), None, max_degree))
        InterfaceALE(
            residual_blocks,
            u_f,
            state.V,
            state.cell_tags,
            state.facet_tags,
            PHYSICAL_MARKERS["ALE_fluid"],
            PHYSICAL_MARKERS["solid_fluid_interface"],
            entity_maps,
            bcs,
            state.theta,
            state.dt,
            block_spaces=[state.V, state.P],
        ).add(B)
        operators["interface_ale"] = (B, shell(B, MissingDerivative(state, C_v, C_p, drop_interface=True)))
    return operators, work


def release(operators: dict, work: list) -> None:
    """Destroy what :func:`loop_gain_operators` returned. Collective."""
    for B, D in operators.values():
        context = D.getPythonContext()
        D.destroy()
        context.release()
        B.destroy()
    for obj in work:
        obj.destroy()


def run(args) -> None:
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    analysis = Analysis(args.nev, args.approximations)
    solve(
        mesh_path=args.mesh,
        T=args.t0 + args.dt,
        dt_val=args.dt,
        output_path=str(out_dir / "run.vtkhdf"),
        qoi_path=str(out_dir / "qoi.txt"),
        newton_log_path=str(out_dir / "newton.txt"),
        initial_state_dir=args.initial_state_dir,
        mesh_motion_type=MESH_MOTIONS[args.mesh_motion],
        gamma_reassemble=None,
        absolute_theta_shift=args.absolute_theta_shift,
        mass_geometry_weight=args.mass_geometry_weight,
        step_callback=analysis,
    )
    if MPI.COMM_WORLD.rank == 0:
        result = {
            "mesh": args.mesh,
            "initial_state_dir": args.initial_state_dir,
            "mesh_motion": args.mesh_motion,
            "nev": args.nev,
            "absolute_theta_shift": args.absolute_theta_shift,
            "mass_geometry_weight": args.mass_geometry_weight,
            "ranks": MPI.COMM_WORLD.size,
            **analysis.result,
        }
        (out_dir / "analysis.json").write_text(json.dumps(result, indent=1))


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--mesh", required=True, help="the FSI2 mesh (XDMF)")
    parser.add_argument("--initial-state-dir", required=True, help="the checkpoint directory of the start state")
    parser.add_argument("--t0", type=float, required=True, help="the time of the start state")
    parser.add_argument("--dt", type=float, default=0.0025, help="the time step")
    parser.add_argument("--mesh-motion", choices=sorted(MESH_MOTIONS), default="biharmonic_mixed")
    parser.add_argument(
        "--absolute-theta-shift",
        type=float,
        default=None,
        help="theta = 0.5 + this (0.5 for backward Euler); by default fsi2_simplified's theta = 0.5 + dt",
    )
    parser.add_argument(
        "--mass-geometry-weight",
        type=float,
        default=0.5,
        help="a in the time derivative's geometric factor a J + (1 - a) J_old (1 for backward Euler with J)",
    )
    parser.add_argument("--nev", type=int, default=10, help="the number of eigenvalues of each approximation")
    parser.add_argument(
        "--approximations", nargs="+", choices=APPROXIMATIONS, default=list(APPROXIMATIONS), help="the B to analyse"
    )
    parser.add_argument("--out-dir", required=True)
    run(parser.parse_args())


if __name__ == "__main__":
    main()
