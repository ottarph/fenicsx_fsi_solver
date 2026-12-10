# Copyright (C) 2026 Ottar Hellan
#
# SPDX-License-Identifier: MIT

"""Singular exponents at the beam's tip corners, where Stokes flow is bonded to an elastic solid.

    python -m xfsi_solver.scripts.corner_exponents [--benchmark FSI1 FSI2 FSI3] [--dt 0.0025 ...] [--sweep]

Near a tip corner of the FSI benchmarks the fluid fills a 270-degree sector and the solid a 90-degree sector, bonded
along the two rays from the corner. The exponents of the linearised monolithic step there are set by the highest-order
terms alone: Stokes, -div(2 mu_f eps(v)) + grad p and div v, in the fluid, and elasticity in velocity form,
-div(theta dt (2 mu_s eps(v) + lambda_s div(v) I)), in the solid (u_s = theta dt v_s within a step), with velocity and
traction continuous across the rays. Mass, convection and mesh transport are lower order: they leave the exponents
unchanged and only bound the region, about sqrt(nu_f theta dt) in the fluid, in which the singular terms dominate.

Steady Stokes is incompressible plane-strain elasticity with shear modulus mu_f, so this is the classical problem of two
bonded elastic wedges filling the plane. Its exponents depend only on the two angles, on nu_s and on
Gamma = mu_f / (theta dt mu_s). With v = r^lam U(theta) and sigma = r^(lam - 1) S(theta), the state
y = (U_r, U_theta, S_rtheta, S_thetatheta) satisfies y' = A(lam) y in each sector and is continuous across the rays, so
lam is an exponent if det(T_solid(lam) T_fluid(lam) - I) = 0 with T = expm(A * angle). grad v and p then go as
r^(lam - 1). lam = 1 is always a root (rigid rotation and constant pressure).

Limits: as Gamma -> 0 the solid is rigid and the fluid sees a no-slip corner; as Gamma -> infinity the solid carries no
traction and the fluid sees a free corner. For incompressible Stokes (kappa = 1) both are Williams' equation
sin(lam omega) = +-lam sin(omega), whose first root for omega = 3 pi / 2 is 0.544484. The same equation with the clamped
conditions gives the biharmonic mesh extension's exponents (u ~ r^(1 + lam)); the harmonic extension with Dirichlet
conditions has u - u(0) ~ r^(2/3).

The solid is taken as isotropic Lame in the reference configuration, not the incremental St. Venant-Kirchhoff tensor
at the deformed state.
"""

import argparse
import functools

import numpy as np
import scipy.linalg

from xfsi_solver.component_benchmarks.benchmark_parameters import FSI_parameters
from xfsi_solver.tools.parameters import lame_lambda, theta_value

FLUID_ANGLE = 3 * np.pi / 2
STOKES_CORNER_EXPONENT = 0.5444837367


def state_matrix(lam, mu, inv_lambda):
    """A(lam) in y' = A y, y = (U_r, U_theta, S_rtheta, S_thetatheta), for shear modulus ``mu`` and 1 / lambda_L
    ``inv_lambda`` (0 for an incompressible material)."""
    d = 1 + 2 * mu * inv_lambda  # s = lambda_L tr(eps) = (S_thetatheta + 2 mu lam U_r) / d
    s_ur, s_stt = 2 * mu * lam / d, 1 / d
    A = np.zeros((4, 4), dtype=complex)
    A[0, 1] = -(lam - 1)  # U_r' = S_rtheta / mu - (lam - 1) U_theta
    A[0, 2] = 1 / mu
    A[1, 0] = inv_lambda * s_ur - (lam + 1)  # U_theta' = s / lambda_L - (lam + 1) U_r
    A[1, 3] = inv_lambda * s_stt
    A[2, 0] = -lam * (2 * mu * lam + s_ur)  # S_rtheta' = S_thetatheta - lam S_rr, S_rr = 2 mu lam U_r + s
    A[2, 3] = 1 - lam * s_stt
    A[3, 2] = -(lam + 1)  # S_thetatheta' = -(lam + 1) S_rtheta
    return A


def transfer(lam, mu, inv_lambda, angle):
    """y(angle) = T y(0) across one sector."""
    # Integrate in (U, S / mu), which keeps the exponential balanced for very stiff or very soft materials.
    scale = np.diag([1.0, 1.0, mu, mu]).astype(complex)
    unscale = np.diag([1.0, 1.0, 1 / mu, 1 / mu]).astype(complex)
    return scale @ scipy.linalg.expm(unscale @ state_matrix(lam, mu, inv_lambda) @ scale * angle) @ unscale


def around_corner(lam, sectors):
    """T over ``sectors``, a list of (mu, inv_lambda, angle) in order around the corner."""
    T = np.eye(4, dtype=complex)
    for mu, inv_lambda, angle in sectors:
        T = transfer(lam, mu, inv_lambda, angle) @ T
    return T


def bonded_determinant(lam, sectors):
    """Zero where lam is an exponent of bonded sectors filling the plane."""
    return np.linalg.det(around_corner(lam, sectors) - np.eye(4))


def clamped_determinant(lam, mu, inv_lambda, angle):
    """Zero where lam is an exponent of one sector with zero displacement on both rays."""
    return np.linalg.det(transfer(lam, mu, inv_lambda, angle)[0:2, 2:4])


def free_determinant(lam, mu, inv_lambda, angle):
    """Zero where lam is an exponent of one sector with zero traction on both rays."""
    return np.linalg.det(transfer(lam, mu, inv_lambda, angle)[2:4, 0:2])


def fsi_sectors(gamma, nu_s, fluid_angle=FLUID_ANGLE):
    """Fluid (mu = 1, incompressible) then solid (mu = 1 / gamma, plane strain with Poisson ratio nu_s)."""
    mu = 1 / gamma
    return [(1.0, 0.0, fluid_angle), (mu, 1 / lame_lambda(mu, nu_s, None), 2 * np.pi - fluid_angle)]


def _newton(f, z, tol=1e-13, maxit=80, h=1e-7):
    for _ in range(maxit):
        df = (f(z + h) - f(z - h)) / (2 * h)
        if df == 0 or not np.isfinite(df):
            return None
        dz = f(z) / df
        z -= dz
        if abs(dz) > 5:
            return None
        if abs(dz) < tol * (1 + abs(z)):
            return z
    return None


def find_roots(f, re_range=(0.02, 1.98), im_range=(-1.0, 1.0), n_re=40, n_im=11):
    """Roots of the analytic ``f`` in a rectangle, by Newton's method from a grid of starts, sorted by real part.

    Roots of high multiplicity (every root at Gamma = 1, where the two shear moduli are equal) are not found."""
    found = []
    for x in np.linspace(*re_range, n_re):
        for y in np.linspace(*im_range, n_im):
            z = _newton(f, complex(x, y))
            if z is None:
                continue
            inside = (
                re_range[0] - 0.01 < z.real < re_range[1] + 0.01 and im_range[0] - 1e-9 <= z.imag <= im_range[1] + 1e-9
            )
            nearby = max(abs(f(z + 1e-2)), abs(f(z - 1e-2)), 1e-300)
            if not inside or abs(f(z)) > 1e-8 * nearby:
                continue
            if abs(z.imag) < 1e-9:
                z = complex(z.real, 0.0)
            if all(abs(z - w) > 1e-6 for w in found):
                found.append(z)
    return sorted(found, key=lambda z: (z.real, z.imag))


def count_zeros(f, re_range=(0.02, 1.98), im_range=(-1.0, 1.0), n=4000):
    """Number of zeros of the analytic ``f`` in a rectangle, with multiplicity (argument principle)."""
    a, b = re_range
    c, d = im_range
    t = np.linspace(0, 1, n, endpoint=False)
    path = np.concatenate(
        [a + (b - a) * t + 1j * c, b + 1j * (c + (d - c) * t), b - (b - a) * t + 1j * d, a + 1j * (d - (d - c) * t)]
    )
    phase = np.unwrap(np.angle([f(z) for z in np.append(path, path[0])]))
    return (phase[-1] - phase[0]) / (2 * np.pi)


def solid_gradient_share(lam, sectors):
    """Largest |S| / mu over the solid over that over the fluid, for the mode of the real exponent ``lam``: the
    velocity gradient amplitude of the solid relative to the fluid's."""
    y = np.linalg.svd(around_corner(lam, sectors) - np.eye(4))[2][-1].conj()
    amplitudes = []
    for mu, inv_lambda, angle in sectors:
        states = [transfer(lam, mu, inv_lambda, t) @ y for t in np.linspace(0, angle, 200)]
        amplitudes.append(max(np.hypot(abs(s[2]), abs(s[3])) for s in states) / mu)
        y = states[-1]
    return amplitudes[1] / amplitudes[0]


def benchmark_gamma(benchmark, dt, theta):
    p = FSI_parameters[benchmark]
    return p["rho_f"] * p["nu_f"] / (theta * dt * p["mu_s"])


def _fmt(z):
    return f"{z.real:.6f}" if z.imag == 0 else f"{z.real:.6f}{z.imag:+.6f}i"


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--benchmark", nargs="+", choices=sorted(FSI_parameters), default=["FSI1", "FSI2", "FSI3"])
    parser.add_argument("--dt", nargs="+", type=float, default=[0.0005, 0.001, 0.00125, 0.0025, 0.005])
    parser.add_argument("--relative-theta-shift", type=float, default=1.0, help="theta = 0.5 + shift * dt")
    parser.add_argument("--sweep", action="store_true", help="also the leading exponents over Gamma = 1e-6 to 1e6")
    args = parser.parse_args()

    rigid = find_roots(functools.partial(clamped_determinant, mu=1.0, inv_lambda=0.0, angle=FLUID_ANGLE))
    print(f"Rigid limit (no-slip Stokes corner): {[_fmt(z) for z in rigid]}")
    print(f"Mesh extension: harmonic u - u(0) ~ r^(2/3); biharmonic (clamped) u ~ r^(1 + {STOKES_CORNER_EXPONENT})")
    print("benchmark  dt  theta dt  Gamma  zeros in box  exponents (grad v, p ~ r^(lam - 1))  lam_1 - 0.544484", end="")
    print("  solid share")
    for benchmark in args.benchmark:
        nu_s = FSI_parameters[benchmark]["nu_s"]
        for dt in args.dt:
            theta = theta_value(dt, None, args.relative_theta_shift, 1.0)
            gamma = benchmark_gamma(benchmark, dt, theta)
            sectors = fsi_sectors(gamma, nu_s)
            f = functools.partial(bonded_determinant, sectors=sectors)
            roots = find_roots(f)
            share = solid_gradient_share(roots[0].real, sectors)
            print(
                f"{benchmark} {dt:<8g} {theta * dt:.3e} {gamma:.3e} {count_zeros(f):5.2f}  "
                f"{[_fmt(z) for z in roots]}  {roots[0].real - STOKES_CORNER_EXPONENT:+.3e}  {share:.2e}"
            )
    if args.sweep:
        nu_s = FSI_parameters[args.benchmark[0]]["nu_s"]
        print(f"Leading exponents over Gamma (nu_s = {nu_s})")
        for gamma in np.logspace(-6, 6, 25):
            f = functools.partial(bonded_determinant, sectors=fsi_sectors(gamma, nu_s))
            roots = find_roots(f, (0.02, 0.995), (-0.3, 0.3), 20, 3)
            print(f"  Gamma = {gamma:.2e}: {[_fmt(z) for z in roots]}")


if __name__ == "__main__":
    main()
