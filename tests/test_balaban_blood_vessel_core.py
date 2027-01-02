import numpy as np
import pytest

from xfsi_solver.component_benchmarks import balaban_blood_vessel_core as core


def test_rejects_unknown_jacobian():
    with pytest.raises(ValueError, match="jacobian"):
        core.solve("picard")


def test_core_jacobians_give_the_same_residual_and_order():
    norms = {jacobian: core.solve(jacobian)[0] for jacobian in core.JACOBIANS}
    for history in norms.values():
        assert history[-1] < 1e-10
        # The residual of the initial guess does not depend on the Jacobian.
        np.testing.assert_allclose(history[0], norms["full"][0], rtol=1e-12)
    # The exact Jacobian converges quadratically.
    assert norms["full"][3] < 1e-3 * norms["interface_ale"][3]
    assert norms["interface_ale"][3] < norms["j0"][3]
