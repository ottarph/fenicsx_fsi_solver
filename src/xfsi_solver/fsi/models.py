# Copyright (C) 2026 Ottar Hellan
#
# SPDX-License-Identifier: MIT

"""The fluid and solid models of ``xfsi_solver.fsi.forms.FSIForms``.

A model holds its parameters as numbers; the forms turn them into constants on the mesh, so changing their
values needs no new forms. A solid model gives its first Piola-Kirchhoff stress at a displacement, and may need
further unknowns, such as the pressure of an incompressible solid, with the terms of the residual they enter.
A new model only needs these methods.
"""

import math
from dataclasses import dataclass, field

import ufl

from xfsi_solver.fsi.fields import Unknown
from xfsi_solver.fsi.materials import Solid


def cofactor(u):
    """The cofactor J F^-T of the deformation gradient F = I + grad(u).

    UFL forms it from the entries of F, with no division by J, so the forms that use it in place of J and
    F^-1 are polynomial in grad(u) and need a lower quadrature degree.
    """
    return ufl.cofac(ufl.Identity(u.ufl_shape[0]) + ufl.grad(u))


def determinant(u):
    """The determinant J of the deformation gradient F = I + grad(u)."""
    return ufl.det(ufl.Identity(u.ufl_shape[0]) + ufl.grad(u))


# Fluids


@dataclass(frozen=True)
class NavierStokes:
    """An incompressible Newtonian fluid of density ``rho`` and kinematic viscosity ``nu``."""

    rho: float
    nu: float
    convection = True  # the convection by the fluid velocity, rho grad(v) v

    def parameters(self) -> dict:
        return {"rho_f": self.rho, "nu_f": self.nu}

    def description(self) -> str:
        return f"Navier-Stokes, rho_f = {self.rho:g}, nu_f = {self.nu:g}"


@dataclass(frozen=True)
class Stokes(NavierStokes):
    """The fluid of :class:`NavierStokes` without the convection by the fluid velocity. The transport by the
    mesh velocity w stays: it is the difference between the time derivative at a point of the moving mesh and
    at a point in space, -rho grad(v) w."""

    convection = False

    def description(self) -> str:
        return f"Stokes, rho_f = {self.rho:g}, nu_f = {self.nu:g}"


# Solids


@dataclass(frozen=True)
class StVenantKirchhoff:
    """The St. Venant-Kirchhoff solid of density ``rho`` with the Lame parameters ``mu`` and ``lambda_``."""

    rho: float
    mu: float
    lambda_: float
    unknowns = ()

    def parameters(self) -> dict:
        return {"rho_s": self.rho, "mu_s": self.mu, "lambda_s": self.lambda_}

    def piola(self, u, c: dict):
        """The first Piola-Kirchhoff stress F S at the displacement ``u``, with the constants ``c`` of
        :meth:`parameters`."""
        return Solid.STVK_piola(u, c["lambda_s"], c["mu_s"])

    def extra_residual(self, terms, u_s, u_s_old, extra: dict):
        return None

    def description(self, gdim: int) -> str:
        return f"St. Venant-Kirchhoff, mu_s = {self.mu:g}, lambda_s = {self.lambda_:g}"


MOONEY_RIVLIN_3_COEFFICIENTS = ("C10", "C01", "C11", "D1")


@dataclass(frozen=True)
class MooneyRivlin3:
    """The compressible three-term Mooney-Rivlin solid of ``xfsi_solver.fsi.materials.Solid.MR3_piola``, in
    plane strain in 2D, of density ``rho`` with the coefficients C10, C01 and C11 in Pa and D1 in 1/Pa. Its
    stress is P = dW/dF, differentiated by UFL. ``xfsi_solver.tools.parameters.mooney_rivlin_3_coefficients``
    gives D1 from the bulk modulus of a St. Venant-Kirchhoff solid."""

    rho: float
    C10: float
    C01: float
    C11: float
    D1: float
    unknowns = ()

    def __post_init__(self):
        if not (math.isfinite(self.D1) and self.D1 > 0.0):
            raise ValueError(f"D1 must be a finite positive number, not {self.D1!r}")

    @classmethod
    def from_coefficients(cls, rho: float, coefficients: dict) -> "MooneyRivlin3":
        """The solid of the dict ``coefficients`` of C10, C01, C11 and D1; raises ``ValueError`` if it has
        other keys or misses one."""
        if set(coefficients) != set(MOONEY_RIVLIN_3_COEFFICIENTS):
            raise ValueError(f"The Mooney-Rivlin solid needs C10, C01, C11 and D1, not {sorted(coefficients)}")
        return cls(rho, **coefficients)

    def parameters(self) -> dict:
        return {"rho_s": self.rho} | {name: getattr(self, name) for name in MOONEY_RIVLIN_3_COEFFICIENTS}

    def piola(self, u, c: dict):
        return Solid.MR3_piola(u, **{name: c[name] for name in MOONEY_RIVLIN_3_COEFFICIENTS})

    def extra_residual(self, terms, u_s, u_s_old, extra: dict):
        return None

    def description(self, gdim: int) -> str:
        plane_strain = "plane strain, " if gdim == 2 else ""
        return f"compressible three-term Mooney-Rivlin, P = dW/dF by UFL, {plane_strain}" + ", ".join(
            f"{name} = {getattr(self, name):g}" for name in MOONEY_RIVLIN_3_COEFFICIENTS
        )


@dataclass(frozen=True)
class IncompressibleMooneyRivlin:
    """The incompressible Mooney-Rivlin solid of density ``rho``, W = c1 (I1 - 3) + c2 (I2 - 3) with det(F) =
    1, of shear modulus 2 (c1 + c2); c2 = 0 is neo-Hookean. In 2D it is plane strain.

    The constraint det(F) = 1 is imposed by the solid pressure p_S, an unknown on the solid submesh with the
    element ``elements[element]`` (by default ``"P_S"``) of the fields. The elastic Cauchy stress 2 c1 B - 2 c2
    B^-1 (``xfsi_solver.fsi.materials.Solid.IMR_elastic``) is shifted by its value 2 (c1 - c2) I in the
    reference configuration, so that the solid is stress free at rest with p_S = 0, and is theta-averaged in
    time like the rest of the momentum equation. The solid pressure is the implicit multiplier of the step,
    with its geometric factor J F^-T theta-averaged as that of the fluid pressure, and the constraint is
    imposed at the new time level.
    """

    rho: float
    c1: float
    c2: float
    element: str = "P_S"
    unknowns: tuple = field(init=False)

    def __post_init__(self):
        object.__setattr__(self, "unknowns", (Unknown("p_S", self.element, "solid", pressure=True),))

    def parameters(self) -> dict:
        return {"rho_s": self.rho, "c1": self.c1, "c2": self.c2}

    def piola(self, u, c: dict):
        """J (sigma(u) - sigma_ref) F^-T, with the cofactor in place of J F^-T."""
        sigma_ref = 2.0 * (c["c1"] - c["c2"]) * ufl.Identity(u.ufl_shape[0])
        return (Solid.IMR_elastic(u, c["c1"], c["c2"]) - sigma_ref) * cofactor(u)

    def extra_residual(self, terms, u_s, u_s_old, extra: dict):
        """The solid pressure term, with the geometric factor theta-averaged, and the constraint at the new
        time level. The momentum term is multiplied by dt, the constraint is not."""
        p_S = extra["p_S"]
        dv, dp_S = terms.tests["v"], terms.tests["p_S"]
        theta, dt = terms.theta, terms.dt
        geometry = theta * cofactor(u_s) + (1.0 - theta) * cofactor(u_s_old)
        residual = dt * -p_S * ufl.inner(geometry, ufl.grad(dv)) * terms.dx_solid
        residual += (determinant(u_s) - 1.0) * dp_S * terms.dx_solid
        return residual

    def description(self, gdim: int) -> str:
        return (
            f"incompressible Mooney-Rivlin, c1 = {self.c1:g}, c2 = {self.c2:g}, with solid pressure p_S\n"
            "    for det(F) = 1, elastic stress theta-averaged, pressure and constraint fully implicit"
        )
