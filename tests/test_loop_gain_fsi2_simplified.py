import dolfinx
import dolfinx.fem.petsc
import numpy as np
import pytest
from petsc4py import PETSc

from xfsi_solver.mesh_motion import biharmonic_c0ip_mesh_motion, biharmonic_mixed_mesh_motion, harmonic_mesh_motion
from xfsi_solver.scripts.loop_gain_fsi2_simplified import APPROXIMATIONS, loop_gain_operators, release
from xfsi_solver.solvers.fsi2_simplified import solve

MESH = "data/meshes/fsi2/mesh_sec_coarse.xdmf"


def residual(state) -> np.ndarray:
    """The momentum and mass residuals at the current values of the state's functions: their owned entries, in
    the layout of the monolithic Jacobian, v then p."""
    parts = []
    for form in dolfinx.fem.form(state.residual_blocks, entity_maps=state.entity_maps):
        b = dolfinx.fem.petsc.assemble_vector(form)
        b.ghostUpdate(addv=PETSc.InsertMode.ADD, mode=PETSc.ScatterMode.REVERSE)
        parts.append(b.getArray().copy())
        b.destroy()
    return np.concatenate(parts)


def move(state, x_v: np.ndarray, x_p: np.ndarray, eps: float) -> None:
    """(v, p) <- (v + eps x_v, p + eps x_p), with u_f moved as fsi2_simplified moves it: its interface values by
    the kinematic relation and its interior by the mesh motion."""
    for f, x in ((state.v, x_v), (state.p, x_p)):
        f.x.array[: len(x)] += eps * x
        f.x.scatter_forward()
    theta, dt = state.theta, state.dt
    state.u_f_bc.x.array[state.interface_u_f] = state.u_f_old.x.array[state.interface_u_f] + dt * (
        theta * state.v.x.array[state.interface_v] + (1.0 - theta) * state.v_old.x.array[state.interface_v]
    )
    state.mesh_motion.solve()


def perturbed_residual(state, x_v: np.ndarray, x_p: np.ndarray, eps: float) -> np.ndarray:
    """The residual at (v + eps x_v, p + eps x_p), with u_f following v (``move``). Restores the state."""
    functions = [state.v, state.p, *state.mesh_motion.unknowns, state.u_f_bc]
    saved = [f.x.array.copy() for f in functions]
    move(state, x_v, x_p, eps)
    r = residual(state)
    for f, array in zip(functions, saved, strict=True):
        f.x.array[:] = array
    return r


class JacobianCheck:
    """A ``step_callback`` that compares, at a state moved from that after the third step, B x + D x of each
    approximation with the exact Jacobian's product J x by central differences of the residual, for a random x.
    Three steps from rest leave so little flow that B misses only 1e-9 of J x, so the state is moved first to
    v + 0.5 a and p + 500 b, with a and b random in [-1, 1] (0 at the Dirichlet dofs of v) and u_f following v;
    J = B + D holds at any state, not only at a solution. The state is restored after the check."""

    def __init__(self):
        self.calls = 0
        self.errors = None

    def __call__(self, state):
        self.calls += 1
        if self.calls != 3:
            return
        num_v = state.V.dofmap.index_map.size_local * state.V.dofmap.index_map_bs
        num_p = state.P.dofmap.index_map.size_local
        bc_dofs = np.concatenate([bc.dof_indices()[0] for bc in state.bcs])
        bc_dofs = bc_dofs[bc_dofs < num_v]
        rng = np.random.default_rng(0)
        shift_v, shift_p = 0.5 * rng.uniform(-1.0, 1.0, num_v), 500.0 * rng.uniform(-1.0, 1.0, num_p)
        shift_v[bc_dofs] = 0.0
        functions = [state.v, state.p, *state.mesh_motion.unknowns, state.u_f_bc]
        saved = [f.x.array.copy() for f in functions]
        move(state, shift_v, shift_p, 1.0)

        operators, work = loop_gain_operators(state, APPROXIMATIONS)
        B_0 = operators["J_0"][0]
        x, y = B_0.createVecs()
        values = rng.uniform(-1.0, 1.0, x.getLocalSize())
        values[bc_dofs] = 0.0  # as in the Newton updates
        x.setArray(values)
        eps = 1e-5
        J_x = (
            perturbed_residual(state, values[:num_v], values[num_v:], eps)
            - perturbed_residual(state, values[:num_v], values[num_v:], -eps)
        ) / (2 * eps)
        rows = np.ones(len(J_x), dtype=bool)
        rows[bc_dofs] = False  # the Dirichlet rows, where the residual is not that of the Jacobian
        self.errors = {}
        for name, (B, D) in operators.items():
            B.mult(x, y)
            B_x = y.getArray().copy()
            D.mult(x, y)
            D_x = y.getArray().copy()
            norm = np.linalg.norm(J_x[rows])
            self.errors[name] = {
                "with D": np.linalg.norm((B_x + D_x - J_x)[rows]) / norm,
                "B alone": np.linalg.norm((B_x - J_x)[rows]) / norm,
            }
        for obj in (x, y):
            obj.destroy()
        release(operators, work)
        for f, array in zip(functions, saved, strict=True):
            f.x.array[:] = array


@pytest.mark.parametrize(
    "mesh_motion_type", [harmonic_mesh_motion, biharmonic_mixed_mesh_motion, biharmonic_c0ip_mesh_motion]
)
def test_loop_gain_operators_complete_the_jacobian(output_dirs, mesh_motion_type):
    # B + D is the exact Jacobian of fsi2_simplified's residual in (v, p), with u_f following v through the
    # kinematic relation and the mesh motion, for each approximation B and mesh motion.
    check = JacobianCheck()
    name = f"loop_gain_{mesh_motion_type.__name__}"
    solve(
        mesh_path=MESH,
        T=3 * 0.0025,
        dt_val=0.0025,
        output_path=str(output_dirs["pv"] / f"{name}.vtkhdf"),
        qoi_path=str(output_dirs["qoi"] / f"{name}.txt"),
        mesh_motion_type=mesh_motion_type,
        gamma_reassemble=None,
        step_callback=check,
    )
    assert check.calls == 3
    for name, errors in check.errors.items():
        assert errors["with D"] < 1e-7, (name, errors)
        # what D adds is far above the finite difference error, so the check tests it
        assert errors["B alone"] > 1e3 * errors["with D"], (name, errors)
