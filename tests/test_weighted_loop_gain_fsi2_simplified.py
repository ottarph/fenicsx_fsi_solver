import dolfinx
import dolfinx.fem.petsc
import numpy as np
import pytest
import scipy.linalg
import scipy.sparse
import scipy.sparse.linalg

from xfsi_solver.mesh_motion import harmonic_mesh_motion
from xfsi_solver.scripts.loop_gain_fsi2_simplified import _InverseTimes, loop_gain_operators, release
from xfsi_solver.scripts.weighted_loop_gain_fsi2_simplified import (
    TIP_CORNERS,
    Analysis,
    _to_scipy,
    corner_patch_dofs,
    extension_gram,
    interface_columns,
    interface_gram,
    interface_measure,
    loop_gain_with_patches,
    operator_norm,
)
from xfsi_solver.solvers.fsi2_simplified import solve

MESH = "data/meshes/fsi2/mesh_sec_coarse.xdmf"


def test_operator_norm_is_the_induced_norm():
    rng = np.random.default_rng(1)
    K = rng.standard_normal((30, 30))
    A = rng.standard_normal((30, 30))
    G = A @ A.T + 0.1 * np.eye(30)
    # ||K||_G^2 is the largest eigenvalue of K^T G K x = mu G x
    expected = np.sqrt(scipy.linalg.eigh(K.T @ G @ K, G, eigvals_only=True)[-1])
    assert operator_norm(K, G) == pytest.approx(expected, rel=1e-10)
    assert operator_norm(K, np.eye(30)) == pytest.approx(np.linalg.norm(K, 2), rel=1e-12)


class Check(Analysis):
    """Analysis, and the Gram matrices' checks on the state it sees."""

    def __call__(self, state):
        if self.result is None:
            interface = np.unique(state.interface_v)
            bs = state.V.dofmap.index_map_bs
            length = 0.02
            ones = np.zeros(len(interface))
            ones[interface % bs == 0] = 1.0  # v = (1, 0) on the interface
            area = dolfinx.fem.assemble_scalar(
                dolfinx.fem.form(dolfinx.fem.Constant(state.V.mesh, 1.0) * interface_measure(state, 2))
            )
            self.gram_checks = {
                "L2_0 of (1, 0)": ones @ interface_gram(state, interface, 0.0, length) @ ones,
                "interface length / L": area / length,
                "H1 of (1, 0)": ones @ extension_gram(state, interface, 0.0, length) @ ones,
                "H1_0.4 of (1, 0)": ones @ extension_gram(state, interface, 0.4, length) @ ones,
            }
        super().__call__(state)


def test_weighted_loop_gain(output_dirs):
    analysis = Check(["J_0", "interface_ale"], betas=(-0.2, 0.0, 0.4), length=0.02, nev=2)
    solve(
        mesh_path=MESH,
        T=2 * 0.0025,
        dt_val=0.0025,
        output_path=str(output_dirs["pv"] / "weighted_loop_gain.vtkhdf"),
        qoi_path=str(output_dirs["qoi"] / "weighted_loop_gain.txt"),
        mesh_motion_type=harmonic_mesh_motion,
        gamma_reassemble=None,
        step_callback=analysis,
    )
    checks = analysis.gram_checks
    # The weighted L2 norm at beta = 0 of a constant is the interface length; a constant extends with no
    # gradient, so its weighted H1 trace norm is the same for every beta.
    assert checks["L2_0 of (1, 0)"] == pytest.approx(checks["interface length / L"], rel=1e-10)
    assert checks["H1 of (1, 0)"] == pytest.approx(checks["interface length / L"], rel=1e-8)
    assert checks["H1_0.4 of (1, 0)"] == pytest.approx(checks["interface length / L"], rel=1e-8)
    for name in ("J_0", "interface_ale"):
        result = analysis.result[name]
        # the dense K has the spectral radius of B^-1 D on the whole system
        assert result["rho"] == pytest.approx(result["rho_slepc"], rel=1e-6), name
        assert result["rho"] > 0
        for key, value in result["norms"].items():
            assert value >= result["rho"] * (1 - 1e-9), (name, key)
            assert result["norm_of_K2_root"][key] >= result["rho"] * (1 - 1e-9), (name, key)
    assert analysis.matrices["interface_ale"].shape == (analysis.result["interface_dofs"],) * 2


def test_extension_of_the_same_type_gives_the_same_loop_gain(output_dirs):
    # D applied through a new mesh motion of the run's own type, on its own u_f, gives the same K
    analyses = []
    for extension in (None, harmonic_mesh_motion):
        analysis = Analysis(["interface_ale"], betas=(), length=0.02, nev=1, extension=extension)
        solve(
            mesh_path=MESH,
            T=2 * 0.0025,
            dt_val=0.0025,
            output_path=str(output_dirs["pv"] / "weighted_loop_gain_extension.vtkhdf"),
            qoi_path=str(output_dirs["qoi"] / "weighted_loop_gain_extension.txt"),
            mesh_motion_type=harmonic_mesh_motion,
            gamma_reassemble=None,
            step_callback=analysis,
        )
        analyses.append(analysis)
    K_own, K_new = (a.matrices["interface_ale"] for a in analyses)
    assert np.abs(K_own).max() > 0
    np.testing.assert_allclose(K_new, K_own, rtol=0, atol=1e-10 * np.abs(K_own).max())


def _patched_columns_directly(B, D, columns, dofs, picks):
    """Columns ``picks`` of P_i B_P^-1 D_P R_i, B_P = B + U S, D_P = D - U S, by GMRES on B_P with B^-1 as the
    preconditioner (exact after rank(U S) + 1 iterations)."""
    context = D.getPythonContext()
    inverse = _InverseTimes(B, D)
    U = scipy.sparse.vstack([_to_scipy(context.C_v)[:, dofs], _to_scipy(context.C_p)[:, dofs]]).tocsr()
    x, y = B.createVecs()

    def apply_D(array):  # (D x, (theta dt E K x)[dofs])
        x.setArray(array)
        D.mult(x, y)
        return y.getArray().copy(), context.w.x.array[dofs].copy()

    def apply_B_P(array):
        x.setArray(array)
        B.mult(x, y)
        return y.getArray().copy() + U @ apply_D(array)[1]

    def apply_B_inverse(array):
        x.setArray(array)
        inverse.ksp.solve(x, y)
        return y.getArray().copy()

    n = B.getSize()[0]
    result = []
    for j in picks:
        e = np.zeros(n)
        e[columns[j]] = 1.0
        Dx, Sx = apply_D(e)
        rhs = Dx - U @ Sx
        z, info = scipy.sparse.linalg.gmres(
            scipy.sparse.linalg.LinearOperator((n, n), matvec=apply_B_P),
            rhs,
            M=scipy.sparse.linalg.LinearOperator((n, n), matvec=apply_B_inverse),
            rtol=1e-13,
            atol=0.0,
            restart=len(dofs) + 10,
            maxiter=5,
        )
        assert info == 0
        result.append(z[columns])
    for obj in (x, y):
        obj.destroy()
    inverse.release()
    return np.array(result).T


def test_corner_patch_loop_gain(output_dirs):
    results = {}

    def check(state):
        if results:
            return
        columns = interface_columns(state)
        operators, work = loop_gain_operators(state, ["J_0", "interface_ale"])
        for name, (B, D) in operators.items():
            patches = {
                "everywhere": corner_patch_dofs(D, TIP_CORNERS, 10.0),
                "corners": corner_patch_dofs(D, TIP_CORNERS, 0.012),
            }
            K, patched = loop_gain_with_patches(B, D, columns, patches)
            xy = state.V.tabulate_dof_coordinates()[columns // state.V.dofmap.index_map_bs, :2]
            r = np.min(np.linalg.norm(xy[:, None, :] - np.array(TIP_CORNERS)[None], axis=2), axis=1)
            picks = [int(np.argmin(r)), int(np.argmax(r)), len(columns) // 3]
            direct = _patched_columns_directly(B, D, columns, patches["corners"], picks)
            results[name] = (K, patched, patches, picks, direct)
        release(operators, work)

    solve(
        mesh_path=MESH,
        T=2 * 0.0025,
        dt_val=0.0025,
        output_path=str(output_dirs["pv"] / "weighted_loop_gain_patch.vtkhdf"),
        qoi_path=str(output_dirs["qoi"] / "weighted_loop_gain_patch.txt"),
        mesh_motion_type=harmonic_mesh_motion,
        gamma_reassemble=None,
        step_callback=check,
    )
    assert set(results) == {"J_0", "interface_ale"}
    for name, (K, patched, patches, picks, direct) in results.items():
        scale = np.abs(K).max()
        assert scale > 0
        assert 0 < len(patches["corners"]) < len(patches["everywhere"])
        # with C kept on every dof of u_f that D uses, B is the exact Jacobian and nothing is left out
        assert np.abs(patched["everywhere"]).max() < 1e-9 * scale, name
        # the Woodbury form agrees with solving with B + U S directly
        np.testing.assert_allclose(patched["corners"][:, picks], direct, rtol=0, atol=1e-9 * scale, err_msg=name)
        assert not np.allclose(patched["corners"], K, rtol=0, atol=1e-6 * scale), name
