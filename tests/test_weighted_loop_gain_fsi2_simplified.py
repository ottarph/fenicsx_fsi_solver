import dolfinx
import dolfinx.fem.petsc
import numpy as np
import pytest
import scipy.linalg

from xfsi_solver.mesh_motion import harmonic_mesh_motion
from xfsi_solver.scripts.weighted_loop_gain_fsi2_simplified import (
    Analysis,
    extension_gram,
    interface_gram,
    interface_measure,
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
