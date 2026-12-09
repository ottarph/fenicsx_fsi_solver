# Copyright (C) 2025 Ottar Hellan
#
# SPDX-License-Identifier: MIT

"""Variational forms of the monolithic ALE FSI problem in velocity-pressure form.

The unknowns are the velocity v on the whole mesh and the pressure p on the fluid. The solid
displacement is condensed out through the theta-scheme, u_s = u_s_old + dt * ((1 - theta) * v_old +
theta * v), and the fluid displacement u_f, which moves the mesh, is a coefficient of the forms that
the caller updates by a mesh motion solve.

Every term that depends on the time level is theta-weighted, including the mesh transport term and the
geometric factor J F^-T = cof(F) of the pressure term, so that the scheme is second order in time for theta =
1/2 + O(dt) on a moving mesh as well. The pressure is the implicit multiplier of the step (it
approximates the pressure at t^{n+theta}), and the mass equation A_I is imposed at t^{n+1}, following
Wick (2011).
"""

from dataclasses import dataclass

import dolfinx
import dolfinx.fem.petsc
import ufl

from xfsi_solver.fsi.materials import Solid
from xfsi_solver.tools.parameters import SOLID_MATERIALS


def _determinant(u):
    """Return the determinant J of the deformation gradient F = I + grad(u)."""
    return ufl.det(ufl.Identity(u.ufl_shape[0]) + ufl.grad(u))


def _cofactor(u):
    """Return the cofactor J F^-T of the deformation gradient F = I + grad(u).

    UFL forms it from the entries of F, with no division by J, so the forms that use it in place of J and
    F^-1 are polynomial in grad(u) and need a lower quadrature degree.
    """
    return ufl.cofac(ufl.Identity(u.ufl_shape[0]) + ufl.grad(u))


@dataclass(frozen=True)
class FSIForms:
    """The groups of terms of the FSI residual, tested with ``dv`` (momentum) and ``dp`` (mass).

    ``dx_fluid`` and ``dx_solid`` are the cell measures of the fluid and solid on the parent mesh. The
    material parameters, ``dt`` and ``theta`` are constants, so changing their values needs no new forms.

    ``mass_geometry_weight`` a sets the fluid's geometric factor in the time derivative,
    rho_f (a J + (1 - a) J_old) (v - v_old) / dt. The default 1/2, the midpoint J_mid, suits theta near 1/2. The
    mesh transport is weighted by theta (``A_convection``), and moving the interior mesh nodes with the
    interface held changes both terms at order 1/dt; with a = theta the two weights match, as they do with
    a = 1/2 at theta = 1/2, and the 1/dt parts cancel to order dt. With a = 1/2 at theta = 1 (backward Euler)
    they do not.
    """

    dv: ufl.Argument
    dp: ufl.Argument
    dx_fluid: ufl.Measure
    dx_solid: ufl.Measure
    rho_f: dolfinx.fem.Constant
    nu_f: dolfinx.fem.Constant
    rho_s: dolfinx.fem.Constant
    mu_s: dolfinx.fem.Constant
    lambda_s: dolfinx.fem.Constant
    dt: dolfinx.fem.Constant
    theta: dolfinx.fem.Constant
    solid_material: str = "stvk"
    mooney_rivlin_3: dict | None = None
    mass_geometry_weight: float = 0.5

    def __post_init__(self):
        if self.solid_material not in SOLID_MATERIALS:
            raise ValueError(f"solid_material must be one of {SOLID_MATERIALS}, not {self.solid_material!r}")
        if self.solid_material == "mooney_rivlin_3":
            if self.mooney_rivlin_3 is None or set(self.mooney_rivlin_3) != {"C10", "C01", "C11", "D1"}:
                raise ValueError("solid_material='mooney_rivlin_3' needs mooney_rivlin_3 with C10, C01, C11 and D1")
        elif self.mooney_rivlin_3 is not None:
            raise ValueError(f"mooney_rivlin_3 is given, but solid_material is {self.solid_material!r}")

    def _convection(self, v, u_f, w):
        """The convection relative to the mesh velocity w at one time level, rho_f J grad(v) F^-1 (v - w) =
        rho_f grad(v) cof(F)^T (v - w): the fluid transport and the ALE mesh transport in one term."""
        return self.rho_f * ufl.inner(ufl.grad(v) * _cofactor(u_f).T * (v - w), self.dv) * self.dx_fluid

    def A_convection(self, v, v_old, u_f, u_f_old):
        """The convection relative to the mesh, theta-weighted between the new and old time levels, with the
        mesh velocity w = (u_f - u_f_old) / dt of the step in both. With the mesh transport evaluated at the
        new time level only, the scheme would be first order in time on a moving mesh."""
        w = (u_f - u_f_old) / self.dt
        return self.theta * self._convection(v, u_f, w) + (1.0 - self.theta) * self._convection(v_old, u_f_old, w)

    def A_T_mass(self, v, v_old, u_f, u_f_old):
        J = _determinant(u_f)
        J_old = _determinant(u_f_old)
        a = self.mass_geometry_weight
        J_a = a * J + (1.0 - a) * J_old

        residual = self.rho_f * J_a * ufl.inner((v - v_old) / self.dt, self.dv) * self.dx_fluid
        residual += self.rho_s * ufl.inner((v - v_old) / self.dt, self.dv) * self.dx_solid
        return residual

    def A_I(self, v, u_f):
        """The mass equation div(J F^-1 v) = cof(F) : grad(v), by the Piola identity div(cof(F)^T) = 0, which
        holds exactly on each cell; this form needs no second derivatives of u_f."""
        return ufl.inner(_cofactor(u_f), ufl.grad(v)) * self.dp * self.dx_fluid

    def A_E_fluid_viscous(self, v, u_f):
        """The viscous term J sigma F^-T : grad(dv), with sigma = rho_f nu_f (G(v) + G(v)^T) for the
        spatial velocity gradient G(v) = grad(v) F^-1 = grad(v) cof(F)^T / J. Since sigma is symmetric,
        this is (2 rho_f nu_f / J) sym(grad(v) cof(F)^T) : sym(grad(dv) cof(F)^T), with one division by J
        in place of the three inverses of F."""
        J = _determinant(u_f)
        cofactor = _cofactor(u_f)
        strain_rate = ufl.sym(ufl.grad(v) * cofactor.T)
        test_strain = ufl.sym(ufl.grad(self.dv) * cofactor.T)
        return 2.0 * self.rho_f * self.nu_f / J * ufl.inner(strain_rate, test_strain) * self.dx_fluid

    def solid_piola(self, u_s):
        """The first Piola-Kirchhoff stress of the solid at the displacement u_s.

        Both laws give the first Piola stress directly: F S for St. Venant-Kirchhoff, and dW/dF for
        Mooney-Rivlin.
        """
        if self.solid_material == "mooney_rivlin_3":
            return Solid.MR3_piola(u_s, **self.mooney_rivlin_3)
        return Solid.STVK_piola(u_s, self.lambda_s, self.mu_s)

    def A_E_solid(self, u_s):
        return ufl.inner(self.solid_piola(u_s), ufl.grad(self.dv)) * self.dx_solid

    def A_P(self, p, u_f, u_f_old):
        """The pressure term with the implicit pressure p and the geometric factor J F^-T theta-weighted
        between the new and old time levels. With J F^-T at the new level only, the scheme is first
        order in time on a moving mesh."""
        geometry = self.theta * _cofactor(u_f) + (1.0 - self.theta) * _cofactor(u_f_old)
        return -p * ufl.inner(geometry, ufl.grad(self.dv)) * self.dx_fluid

    def build_residual(self, v, v_old, p, u_f, u_f_old, u_s_old):
        """Return the residual of one theta-scheme time step, with u_s condensed out.

        The momentum equation is multiplied by dt; the mass equation A_I is not.
        """
        dt, theta = self.dt, self.theta

        residual = dt * self.A_T_mass(v, v_old, u_f, u_f_old)
        residual += dt * self.A_convection(v, v_old, u_f, u_f_old)
        residual += self.A_I(v, u_f)
        residual += dt * self.A_P(p, u_f, u_f_old)
        residual += dt * theta * self.A_E_fluid_viscous(v, u_f)
        residual += dt * (1.0 - theta) * self.A_E_fluid_viscous(v_old, u_f_old)

        u_s_condensed = u_s_old + dt * ((1.0 - theta) * v_old + theta * v)
        residual += dt * theta * self.A_E_solid(u_s_condensed)
        residual += dt * (1.0 - theta) * self.A_E_solid(u_s_old)

        return residual
