# Copyright (C) 2026 Ottar Hellan
#
# SPDX-License-Identifier: MIT

"""The function spaces and functions of a monolithic ALE FSI problem in velocity-pressure form.

The unknowns of the Newton system are the velocity v on the parent mesh, the fluid pressure p on the fluid
submesh, and any further unknowns the models of the forms need, such as the solid pressure p_S of an
incompressible solid. The solid displacement u_s, on the solid submesh, and the fluid displacement u_f, on
the fluid submesh, are not unknowns: they follow from v (``xfsi_solver.fsi.displacement``).
"""

from dataclasses import dataclass

import dolfinx
import dolfinx.fem.petsc
import ufl

from xfsi_solver.fsi.domain import FSIDomain
from xfsi_solver.tools.submesh import SubmeshComposite


@dataclass(frozen=True)
class Unknown:
    """An unknown of the Newton system besides v and p, which a model of the forms needs.

    ``element`` is the key of its element in the ``elements`` of :meth:`FSIFields.create`, and ``subdomain``
    the submesh it lives on, ``"fluid"`` or ``"solid"``. With ``pressure=True`` it is a multiplier of a
    constraint, as p is of the mass equation: the linear solvers put it in the pressure block.
    """

    name: str
    element: str
    subdomain: str
    pressure: bool = True


@dataclass(frozen=True)
class FSIFields:
    """The spaces and functions of the problem. Build it with :meth:`create`.

    ``unknowns`` are the functions of the Newton system, (v, p, *extra), and ``tests`` their test functions,
    in the same order. ``u`` is the displacement on the parent mesh, u_s on the solid cells and u_f on the
    fluid cells, which the checkpoints and the output hold in place of u_s and u_f, with ``displacement``
    moving the values between them.
    """

    V: dolfinx.fem.FunctionSpace
    P: dolfinx.fem.FunctionSpace
    U_s: dolfinx.fem.FunctionSpace
    U_f: dolfinx.fem.FunctionSpace
    v: dolfinx.fem.Function
    p: dolfinx.fem.Function
    u_s: dolfinx.fem.Function
    u_f: dolfinx.fem.Function
    v_old: dolfinx.fem.Function
    u_s_old: dolfinx.fem.Function
    u_f_old: dolfinx.fem.Function
    extra: dict  # name -> Function of each further unknown
    extra_unknowns: tuple  # the Unknown of each
    tests: tuple
    u: dolfinx.fem.Function
    displacement: SubmeshComposite
    checkpoint_submeshes: list  # (submesh, cell map) of each submesh that a checkpointed function lives on

    @classmethod
    def create(cls, domain: FSIDomain, elements: dict, extra_unknowns=()) -> "FSIFields":
        """The spaces of the elements ``elements["V"]`` (v), ``elements["P"]`` (p) and ``elements["U"]``
        (u_s, u_f and u), and of ``elements[unknown.element]`` for each of ``extra_unknowns``, a sequence
        of :class:`Unknown`."""
        V = dolfinx.fem.functionspace(domain.mesh, elements["V"])
        P = dolfinx.fem.functionspace(domain.fluid.mesh, elements["P"])
        U_s = dolfinx.fem.functionspace(domain.solid.mesh, elements["U"])
        U_f = dolfinx.fem.functionspace(domain.fluid.mesh, elements["U"])
        extra_spaces = [
            dolfinx.fem.functionspace(domain.subdomain(unknown.subdomain).mesh, elements[unknown.element])
            for unknown in extra_unknowns
        ]
        W = ufl.MixedFunctionSpace(V, P, *extra_spaces)

        v = dolfinx.fem.Function(V, name="v")
        p = dolfinx.fem.Function(P, name="p")
        extra = {
            unknown.name: dolfinx.fem.Function(space, name=unknown.name)
            for unknown, space in zip(extra_unknowns, extra_spaces, strict=True)
        }
        u_s = dolfinx.fem.Function(U_s, name="u_s")
        u_f = dolfinx.fem.Function(U_f, name="u_f")
        v_old, u_s_old, u_f_old = dolfinx.fem.Function(V), dolfinx.fem.Function(U_s), dolfinx.fem.Function(U_f)
        tests = ufl.TestFunctions(W)

        # The checkpoints hold no field of the mesh motion, such as z of the mixed biharmonic form: every
        # mesh motion solve computes those again from u_s, so the state is (u, v, p, ...) whichever mesh
        # motion is used.
        u = dolfinx.fem.Function(dolfinx.fem.functionspace(domain.mesh, elements["U"]), name="u")
        displacement = SubmeshComposite(u, [(u_s, domain.solid.cell_map), (u_f, domain.fluid.cell_map)])

        checkpoint_submeshes = [(domain.fluid.mesh, domain.fluid.cell_map)]
        if any(unknown.subdomain == "solid" for unknown in extra_unknowns):
            checkpoint_submeshes.append((domain.solid.mesh, domain.solid.cell_map))

        return cls(
            V=V,
            P=P,
            U_s=U_s,
            U_f=U_f,
            v=v,
            p=p,
            u_s=u_s,
            u_f=u_f,
            v_old=v_old,
            u_s_old=u_s_old,
            u_f_old=u_f_old,
            extra=extra,
            extra_unknowns=tuple(extra_unknowns),
            tests=tuple(tests),
            u=u,
            displacement=displacement,
            checkpoint_submeshes=checkpoint_submeshes,
        )

    @property
    def unknowns(self) -> tuple:
        """The functions of the Newton system, (v, p, *extra)."""
        return (self.v, self.p, *self.extra.values())

    @property
    def names(self) -> list[str]:
        """The names of ``unknowns``, for the blocks of the Newton log."""
        return ["v", "p", *self.extra]

    @property
    def spaces(self) -> tuple:
        return tuple(f.function_space for f in self.unknowns)

    @property
    def pressure_blocks(self) -> list[int]:
        """The blocks of ``unknowns`` that are multipliers: p and every further unknown with
        ``pressure=True``."""
        return [1] + [2 + i for i, unknown in enumerate(self.extra_unknowns) if unknown.pressure]

    @property
    def checkpoint_fields(self) -> tuple:
        """The functions of the state, which the checkpoints and the output hold: (u, v, p, *extra)."""
        return (self.u, self.v, self.p, *self.extra.values())

    def test(self, name: str) -> ufl.Argument:
        """The test function of the unknown ``name``."""
        return self.tests[self.names.index(name)]
