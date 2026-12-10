import numpy as np
import pytest

from xfsi_solver.scripts.corner_exponents import (
    FLUID_ANGLE,
    STOKES_CORNER_EXPONENT,
    bonded_determinant,
    clamped_determinant,
    count_zeros,
    find_roots,
    free_determinant,
    fsi_sectors,
    solid_gradient_share,
)
from xfsi_solver.tools.parameters import lame_lambda

BOX = dict(im_range=(-0.5, 0.5), n_im=5)


def inv_lambda(nu):
    return 0.0 if nu == 0.5 else 1 / lame_lambda(1.0, nu, None)


@pytest.mark.parametrize("nu", [0.5, 0.4, 0.3])
def test_single_sector_matches_williams(nu):
    """Clamped: kappa sin(lam w) = +-lam sin(w); free: sin(lam w) = +-lam sin(w); kappa = 3 - 4 nu."""
    kappa, w = 3 - 4 * nu, FLUID_ANGLE
    clamped = find_roots(lambda s: clamped_determinant(s, 1.0, inv_lambda(nu), w), **BOX)
    williams_clamped = find_roots(lambda s: (kappa * np.sin(s * w)) ** 2 - (s * np.sin(w)) ** 2, **BOX)
    free = find_roots(lambda s: free_determinant(s, 1.0, inv_lambda(nu), w), **BOX)
    williams_free = find_roots(lambda s: np.sin(s * w) ** 2 - (s * np.sin(w)) ** 2, **BOX)
    assert len(clamped) == len(williams_clamped) >= 3
    assert len(free) == len(williams_free) >= 3
    key = lambda z: (round(z.real, 6), round(abs(z.imag), 6))  # noqa: E731
    np.testing.assert_allclose(sorted(map(key, clamped)), sorted(map(key, williams_clamped)), atol=1e-6)
    np.testing.assert_allclose(sorted(map(key, free)), sorted(map(key, williams_free)), atol=1e-6)


def test_stokes_corner_exponent():
    roots = find_roots(lambda s: clamped_determinant(s, 1.0, 0.0, FLUID_ANGLE), **BOX)
    assert roots[0].real == pytest.approx(STOKES_CORNER_EXPONENT, abs=1e-9)


@pytest.mark.parametrize("gamma", [1e-9, 1e9])
def test_rigid_and_free_solid_limits(gamma):
    """A rigid solid gives the no-slip Stokes corner, a solid without stiffness the free one: the same exponent."""
    roots = find_roots(lambda s: bonded_determinant(s, fsi_sectors(gamma, 0.4)), **BOX)
    assert roots[0].real == pytest.approx(STOKES_CORNER_EXPONENT, abs=1e-6)


def test_fsi2_exponent_and_linear_shift():
    """At FSI2's Gamma the leading exponent moves up from the Stokes one by about 2.83 Gamma."""
    gamma = 1 / (0.5025 * 0.0025 * 0.5e6)
    sectors = fsi_sectors(gamma, 0.4)
    f = lambda s: bonded_determinant(s, sectors)  # noqa: E731
    roots = find_roots(f)
    assert round(count_zeros(f)) == 6
    assert roots[0].real == pytest.approx(0.548983, abs=1e-6)
    assert (roots[0].real - STOKES_CORNER_EXPONENT) / gamma == pytest.approx(2.83, abs=0.01)
    assert solid_gradient_share(roots[0].real, sectors) == pytest.approx(1.4 * gamma, rel=0.05)


def test_rotation_is_always_an_exponent():
    assert abs(bonded_determinant(1.0, fsi_sectors(1e-3, 0.4))) < 1e-10
