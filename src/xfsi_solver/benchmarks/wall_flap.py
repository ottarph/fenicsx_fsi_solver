# Copyright (C) 2026 Ottar Hellan
#
# SPDX-License-Identifier: MIT

"""The flexible flap behind a square head of Wall and Ramm (1998), in the set-up of Schott, Ager and Wall
(arXiv:1808.00343, Sect. 4.3): a thin elastic tail clamped to the back of a fixed square head, in a uniform
flow that is ramped up over 0 <= t < 0.1.

The meshes of ``xfsi_solver.scripts.create_mesh_wall_flap`` carry the markers ``PHYSICAL_MARKERS``. The fluid
has a uniform inflow on the left, slip walls (v_y = 0, no tangential traction) at the top and the bottom, no
traction on the outflow on the right, and no-slip on the head; the tail is clamped where it is attached to
the head.

The parameters, in the units of the source (cm, g, s): rho_f = 1.18e-3, mu_f = 1.82e-4, so Re = rho_f U D /
mu_f = 333 with U = 51.3 and the head's edge D = 1; rho_s = 2.0, E_s = 2.0e6, nu_s = 0.35 (the source prints
E_s = 2.0e-6, which would leave the tail without stiffness; ``SCHOTT_2018`` takes 2.0e6).
"""

from functools import reduce

import dolfinx
import dolfinx.fem.petsc
import numpy as np

from xfsi_solver.benchmarks import channel
from xfsi_solver.fsi.domain import FSIDomain, check_markers, read_xdmf_mesh

PHYSICAL_MARKERS = {
    "solid": 1,
    "ALE_fluid": 2,
    #
    "solid_fluid_interface": 11,
    #
    "obstacle": 21,  # the head: no-slip for fluid
    "inflow": 22,  # uniform inflow for fluid
    "outflow": 23,  # no traction for fluid
    "slip_wall": 24,  # v_y = 0 for fluid
    "solid_obstacle_interface": 25,  # the tail clamped to the head: homogeneous Dirichlet BC for solid
}

# The markers that the set-up shares with ``channel``, whose solid conditions and QoIs it uses
for _name in ("solid", "ALE_fluid", "solid_fluid_interface", "obstacle", "solid_obstacle_interface"):
    assert PHYSICAL_MARKERS[_name] == channel.PHYSICAL_MARKERS[_name]

# The shift of the head and the tail in y, the imperfection of the set-up
EPSILON = 1.0e-3
# The point of the displacement QoI: the middle of the right end of the tail
TIP_POINT = np.array([4.0, EPSILON, 0.0], dtype=np.float64)


def _parameters(rho_f, mu_f, U, rho_s, E_s, nu_s) -> dict:
    return {
        "rho_f": rho_f,
        "nu_f": mu_f / rho_f,
        "U": U,
        "rho_s": rho_s,
        "mu_s": E_s / (2.0 * (1.0 + nu_s)),
        "nu_s": nu_s,
    }


# The parameters of Schott et al. (2018), in cm, g and s, with E_s = 2.0e6 (see the module docstring)
SCHOTT_2018 = _parameters(rho_f=1.18e-3, mu_f=1.82e-4, U=51.3, rho_s=2.0, E_s=2.0e6, nu_s=0.35)


def read_domain(mesh_path) -> FSIDomain:
    """The domain of the mesh in the XDMF file ``mesh_path``, with the markers ``PHYSICAL_MARKERS``."""
    mesh, cell_tags, facet_tags = read_xdmf_mesh(mesh_path)
    check_markers(cell_tags, facet_tags, PHYSICAL_MARKERS)
    return FSIDomain.from_meshtags(
        mesh,
        cell_tags,
        facet_tags,
        fluid_tag=PHYSICAL_MARKERS["ALE_fluid"],
        solid_tag=PHYSICAL_MARKERS["solid"],
        interface_tag=PHYSICAL_MARKERS["solid_fluid_interface"],
    )


class UniformInflow:
    """The uniform inflow (U, 0), ramped up by (1 - cos(pi t / t_ramp)) / 2 over 0 <= t < ``t_ramp``."""

    def __init__(self, U: float, t_ramp: float = 0.1, t: float = 0.0):
        self.U, self.t_ramp, self.t = U, t_ramp, t

    def __call__(self, x: np.ndarray) -> np.ndarray:
        values = np.zeros((2, x.shape[1]), dtype=x.dtype)
        values[0] = self.U
        if self.t < self.t_ramp:
            values[0] *= 0.5 * (1.0 - np.cos(np.pi * self.t / self.t_ramp))
        return values


class VelocityBCs:
    """The Dirichlet conditions of v: the inflow ``profile`` on the inflow boundary, no-slip on the head, where
    the tail is attached to it as well, and v_y = 0 on the slip walls. :meth:`update` sets the inflow of time t.

    The slip condition holds on the y component only, so the slip wall nodes have a condition on one
    component; the interface ALE terms, which need whole nodes, accept it since no slip wall node is on the
    interface."""

    def __init__(self, domain: FSIDomain, V: dolfinx.fem.FunctionSpace, profile):
        facet_tags, fdim = domain.facet_tags, domain.mesh.topology.dim - 1
        self.profile = profile
        self.inflow_func = dolfinx.fem.Function(V)
        self.inflow_func.x.array[:] = 0.0
        inflow_dofs = dolfinx.fem.locate_dofs_topological(V, fdim, facet_tags.find(PHYSICAL_MARKERS["inflow"]))
        inflow_bc = dolfinx.fem.dirichletbc(self.inflow_func, inflow_dofs)
        noslip_func = dolfinx.fem.Function(V)
        noslip_func.x.array[:] = 0.0
        noslip_facets = reduce(
            np.union1d,
            [
                facet_tags.find(PHYSICAL_MARKERS["obstacle"]),
                facet_tags.find(PHYSICAL_MARKERS["solid_obstacle_interface"]),
            ],
        )
        noslip_bc = dolfinx.fem.dirichletbc(noslip_func, dolfinx.fem.locate_dofs_topological(V, fdim, noslip_facets))
        V_y = V.sub(1)
        slip_dofs = dolfinx.fem.locate_dofs_topological(V_y, fdim, facet_tags.find(PHYSICAL_MARKERS["slip_wall"]))
        slip_bc = dolfinx.fem.dirichletbc(dolfinx.default_scalar_type(0.0), slip_dofs, V_y)
        self.bcs = [inflow_bc, noslip_bc, slip_bc]

    def update(self, t: float) -> None:
        self.profile.t = t
        self.inflow_func.interpolate(self.profile)
        self.inflow_func.x.scatter_forward()
