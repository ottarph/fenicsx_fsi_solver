# Copyright (C) 2025 Ottar Hellan
#
# SPDX-License-Identifier: MIT

"""Variational forms of the monolithic ALE FSI problem in velocity-pressure form.

The unknowns are the velocity v on the whole mesh, the pressure p on the fluid, and any further unknowns the
solid model needs, such as the solid pressure of an incompressible solid. The solid displacement is condensed
out through the theta-scheme, u_s = u_s_old + dt * ((1 - theta) * v_old + theta * v), and the fluid
displacement u_f, which moves the mesh, is a coefficient of the forms that the caller updates by a mesh motion
solve.

Every term that depends on the time level is theta-weighted, including the mesh transport term and the
geometric factor J F^-T = cof(F) of the pressure term, so that the scheme is second order in time for theta =
1/2 + O(dt) on a moving mesh as well. The pressure is the implicit multiplier of the step (it approximates the
pressure at t^{n+theta}), and the mass equation A_I is imposed at t^{n+1}, following Wick (2011).

The fluid and the solid are models of ``xfsi_solver.fsi.models``: :class:`NavierStokes` or :class:`Stokes`,
and :class:`StVenantKirchhoff`, :class:`MooneyRivlin3` or :class:`IncompressibleMooneyRivlin`.
"""

from dataclasses import dataclass

import dolfinx
import dolfinx.fem.petsc
import ufl

from xfsi_solver.fsi.models import (
    IncompressibleMooneyRivlin,
    MooneyRivlin3,
    NavierStokes,
    Stokes,
    StVenantKirchhoff,
    cofactor,
    determinant,
)

__all__ = [
    "FSIForms",
    "IncompressibleMooneyRivlin",
    "MooneyRivlin3",
    "NavierStokes",
    "StVenantKirchhoff",
    "Stokes",
]


@dataclass(frozen=True)
class Terms:
    """The groups of terms of the residual, with the test functions ``tests`` (by the name of the unknown,
    "v", "p", ...) and the cell measures of the fluid and the solid on the parent mesh."""

    forms: "FSIForms"
    tests: dict
    dx_fluid: ufl.Measure
    dx_solid: ufl.Measure

    @property
    def dt(self):
        return self.forms.dt

    @property
    def theta(self):
        return self.forms.theta

    @property
    def c(self) -> dict:
        """The constants of the parameters of both models."""
        return self.forms.constants

    def _convection(self, v, u_f, w):
        """The convection relative to the mesh velocity w at one time level, rho_f J grad(v) F^-1 (v - w) =
        rho_f grad(v) cof(F)^T (v - w): the fluid transport and the ALE mesh transport in one term. Without
        the convection of the fluid (Stokes), only the mesh transport, with -w."""
        relative = v - w if self.forms.fluid.convection else -w
        return self.c["rho_f"] * ufl.inner(ufl.grad(v) * cofactor(u_f).T * relative, self.tests["v"]) * self.dx_fluid

    def A_convection(self, v, v_old, u_f, u_f_old):
        """The convection relative to the mesh, theta-weighted between the new and old time levels, with the
        mesh velocity w = (u_f - u_f_old) / dt of the step in both. With the mesh transport evaluated at the
        new time level only, the scheme would be first order in time on a moving mesh."""
        w = (u_f - u_f_old) / self.dt
        return self.theta * self._convection(v, u_f, w) + (1.0 - self.theta) * self._convection(v_old, u_f_old, w)

    def A_T_mass(self, v, v_old, u_f, u_f_old):
        dv = self.tests["v"]
        J_mid = 0.5 * (determinant(u_f) + determinant(u_f_old))
        residual = self.c["rho_f"] * J_mid * ufl.inner((v - v_old) / self.dt, dv) * self.dx_fluid
        residual += self.c["rho_s"] * ufl.inner((v - v_old) / self.dt, dv) * self.dx_solid
        return residual

    def A_I(self, v, u_f):
        """The mass equation div(J F^-1 v) = cof(F) : grad(v), by the Piola identity div(cof(F)^T) = 0, which
        holds exactly on each cell; this form needs no second derivatives of u_f."""
        return ufl.inner(cofactor(u_f), ufl.grad(v)) * self.tests["p"] * self.dx_fluid

    def A_E_fluid_viscous(self, v, u_f):
        """The viscous term J sigma F^-T : grad(dv), with sigma = rho_f nu_f (G(v) + G(v)^T) for the
        spatial velocity gradient G(v) = grad(v) F^-1 = grad(v) cof(F)^T / J. Since sigma is symmetric,
        this is (2 rho_f nu_f / J) sym(grad(v) cof(F)^T) : sym(grad(dv) cof(F)^T), with one division by J
        in place of the three inverses of F."""
        J = determinant(u_f)
        cof = cofactor(u_f)
        strain_rate = ufl.sym(ufl.grad(v) * cof.T)
        test_strain = ufl.sym(ufl.grad(self.tests["v"]) * cof.T)
        return 2.0 * self.c["rho_f"] * self.c["nu_f"] / J * ufl.inner(strain_rate, test_strain) * self.dx_fluid

    def A_E_solid(self, u_s):
        """The solid stress term P(u_s) : grad(dv), with the first Piola stress of the solid model."""
        return ufl.inner(self.forms.solid.piola(u_s, self.c), ufl.grad(self.tests["v"])) * self.dx_solid

    def A_P(self, p, u_f, u_f_old):
        """The pressure term with the implicit pressure p and the geometric factor J F^-T theta-weighted
        between the new and old time levels. With J F^-T at the new level only, the scheme is first
        order in time on a moving mesh."""
        geometry = self.theta * cofactor(u_f) + (1.0 - self.theta) * cofactor(u_f_old)
        return -p * ufl.inner(geometry, ufl.grad(self.tests["v"])) * self.dx_fluid


class FSIForms:
    """The residual of one theta-scheme time step of the FSI problem, with the ``fluid`` and ``solid`` models,
    on ``mesh``, the parent mesh.

    The parameters of the models, ``dt`` and ``theta`` are constants on the mesh (``constants``, ``dt`` and
    ``theta``), so changing their values needs no new forms. ``unknowns`` are the unknowns the models need
    besides v and p (``xfsi_solver.fsi.fields.Unknown``), which the fields are created with::

        forms = FSIForms(domain.mesh, fluid=NavierStokes(rho=1e3, nu=1e-3),
                         solid=StVenantKirchhoff(rho=1e4, mu=5e5, lambda_=2e6), dt=dt, theta=theta)
        fields = FSIFields.create(domain, elements, forms.unknowns)
        residual = forms.build_residual(fields, domain)
    """

    def __init__(self, mesh: dolfinx.mesh.Mesh, *, fluid, solid, dt: float, theta: float):
        self.fluid = fluid
        self.solid = solid
        self.constants = {
            name: dolfinx.fem.Constant(mesh, float(value))
            for name, value in (fluid.parameters() | solid.parameters()).items()
        }
        self.dt = dolfinx.fem.Constant(mesh, float(dt))
        self.theta = dolfinx.fem.Constant(mesh, float(theta))

    @property
    def unknowns(self) -> tuple:
        """The unknowns of the models besides v and p."""
        return tuple(self.solid.unknowns)

    def terms(self, tests: dict, dx_fluid: ufl.Measure, dx_solid: ufl.Measure) -> Terms:
        """The groups of terms with the test functions ``tests``, by the name of the unknown."""
        return Terms(self, tests, dx_fluid, dx_solid)

    def residual(self, terms: Terms, v, v_old, p, u_f, u_f_old, u_s_old, extra: dict | None = None) -> ufl.Form:
        """The residual of one time step, with u_s condensed out, and the terms of the further unknowns
        ``extra`` (by name). The momentum equation is multiplied by dt; the mass equation A_I, and any
        constraint of the solid model, are not."""
        dt, theta = self.dt, self.theta

        residual = dt * terms.A_T_mass(v, v_old, u_f, u_f_old)
        residual += dt * terms.A_convection(v, v_old, u_f, u_f_old)
        residual += terms.A_I(v, u_f)
        residual += dt * terms.A_P(p, u_f, u_f_old)
        residual += dt * theta * terms.A_E_fluid_viscous(v, u_f)
        residual += dt * (1.0 - theta) * terms.A_E_fluid_viscous(v_old, u_f_old)

        u_s = self.condensed_displacement(v, v_old, u_s_old)
        residual += dt * theta * terms.A_E_solid(u_s)
        residual += dt * (1.0 - theta) * terms.A_E_solid(u_s_old)
        extra_residual = self.solid.extra_residual(terms, u_s, u_s_old, extra or {})
        if extra_residual is not None:
            residual += extra_residual
        return residual

    def condensed_displacement(self, v, v_old, u_s_old):
        """The solid displacement u_s_old + dt ((1 - theta) v_old + theta v) of the step."""
        return u_s_old + self.dt * ((1.0 - self.theta) * v_old + self.theta * v)

    def build_residual(self, fields, domain) -> ufl.Form:
        """The residual of the ``fields`` (``xfsi_solver.fsi.fields.FSIFields``) on the ``domain``
        (``xfsi_solver.fsi.domain.FSIDomain``)."""
        f = fields
        terms = self.terms(dict(zip(f.names, f.tests, strict=True)), domain.dx_fluid, domain.dx_solid)
        return self.residual(terms, f.v, f.v_old, f.p, f.u_f, f.u_f_old, f.u_s_old, f.extra)

    def reference_pressure_load(self, fields, pressure, ds: ufl.Measure) -> ufl.Form:
        """The momentum term dt * pressure * n . dv of the traction -pressure n on the boundary of ``ds``, with
        n the normal of the reference configuration, for a boundary that does not move, such as an outlet.
        ``ds`` is the measure of that boundary, which the caller gives."""
        return self.dt * pressure * ufl.inner(ufl.FacetNormal(fields.v.function_space.mesh), fields.test("v")) * ds

    def description(self, gdim: int) -> dict:
        """The descriptions of the fluid and the solid model."""
        return {"fluid": self.fluid.description(), "solid": self.solid.description(gdim)}
