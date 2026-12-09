# Copyright (C) 2026 Ottar Hellan
#
# SPDX-License-Identifier: MIT

"""The channel benchmarks of an elastic structure attached to a rigid cylinder: FSI2 of Turek and Hron (2006)
in 2D, with the incompressible solid of FSI2i, and the 3d benchmark of Failer and Richter (J. Sci. Comput.
82:28, 2020, Sect. 5.1.2), an elastic beam in a channel of square cross section.

The meshes of ``xfsi_solver.scripts.create_mesh_FSI2`` and ``create_mesh_FSI3D`` carry the same markers.
The fluid has an inflow on the left, no-slip on the channel walls and the cylinder, and does nothing on the
outflow; the solid is clamped where it is attached to the cylinder.
"""

from functools import reduce

import dolfinx
import dolfinx.fem.petsc
import numpy as np

from xfsi_solver.fsi.domain import FSIDomain, check_markers, read_xdmf_mesh
from xfsi_solver.fsi.time_loop import QoIs
from xfsi_solver.tools import qoi

PHYSICAL_MARKERS = {
    "solid": 1,
    "ALE_fluid": 2,
    #
    "solid_fluid_interface": 11,
    #
    "obstacle": 21,  # no-slip for fluid
    "inflow": 22,  # parabolic inflow for fluid
    "outflow": 23,  # do-nothing for fluid
    "channel_side": 24,  # no-slip for fluid
    "solid_obstacle_interface": 25,  # homogeneous Dirichlet BC for solid
}

# The point of the displacement QoI: the tip A of the FSI2 beam, and the point B on the back face of the 3d beam
FSI2_POINT = np.array([0.6, 0.2, 0.0], dtype=np.float64)
FSI3D_POINT = np.array([0.9, 0.2, 0.3], dtype=np.float64)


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


class FSI2Inflow:
    """The parabolic inflow of FSI2 with mean ``U_bar`` in a channel of height ``H``, ramped up over 0 <= t < 2."""

    def __init__(self, U_bar: float, H: float, t: float = 0.0):
        self.U_bar, self.H, self.t = U_bar, H, t

    def __call__(self, x: np.ndarray) -> np.ndarray:
        U_bar, H = self.U_bar, self.H
        values = np.zeros((2, x.shape[1]), dtype=x.dtype)
        values[0] = 1.5 * U_bar * 4 * x[1] * (H - x[1]) / H**2
        if self.t < 2.0:
            values[0] *= 0.5 * (1.0 - np.cos(0.5 * np.pi * self.t))
        return values


class FSI3DInflow:
    """The bi-parabolic inflow of the 3d benchmark with mean ``U_bar`` in a channel of height and width ``H``,
    ramped up over 0 <= t < 1."""

    def __init__(self, U_bar: float, H: float, t: float = 0.0):
        self.U_bar, self.H, self.t = U_bar, H, t

    def __call__(self, x: np.ndarray) -> np.ndarray:
        U_bar, H = self.U_bar, self.H
        values = np.zeros((3, x.shape[1]), dtype=x.dtype)
        values[0] = U_bar * 36 * x[1] * (H - x[1]) * x[2] * (H - x[2]) / H**4
        if self.t < 1.0:
            values[0] *= 0.5 * (1.0 - np.cos(np.pi * self.t))
        return values


class VelocityBCs:
    """The Dirichlet conditions of v: the inflow ``profile`` (an ``FSI2Inflow`` or ``FSI3DInflow``) on the
    inflow boundary, and no-slip on the cylinder, where the solid is attached to it, and on the channel walls.
    :meth:`update` sets the inflow of time t."""

    def __init__(self, domain: FSIDomain, V: dolfinx.fem.FunctionSpace, profile):
        facet_tags, fdim = domain.facet_tags, domain.mesh.topology.dim - 1
        self.profile = profile
        self.inflow_func = dolfinx.fem.Function(V)
        self.inflow_func.x.array[:] = 0.0
        inflow_facets = reduce(np.union1d, [facet_tags.find(PHYSICAL_MARKERS["inflow"])])
        inflow_bc = dolfinx.fem.dirichletbc(
            self.inflow_func, dolfinx.fem.locate_dofs_topological(V, fdim, inflow_facets)
        )
        noslip_func = dolfinx.fem.Function(V)
        noslip_func.x.array[:] = 0.0
        noslip_facets = reduce(
            np.union1d,
            [
                facet_tags.find(PHYSICAL_MARKERS["obstacle"]),
                facet_tags.find(PHYSICAL_MARKERS["solid_obstacle_interface"]),
                facet_tags.find(PHYSICAL_MARKERS["channel_side"]),
            ],
        )
        noslip_bc = dolfinx.fem.dirichletbc(noslip_func, dolfinx.fem.locate_dofs_topological(V, fdim, noslip_facets))
        self.bcs = [inflow_bc, noslip_bc]

    def update(self, t: float) -> None:
        self.profile.t = t
        self.inflow_func.interpolate(self.profile)
        self.inflow_func.x.scatter_forward()


def solid_bcs(domain: FSIDomain, U_s: dolfinx.fem.FunctionSpace) -> list[dolfinx.fem.DirichletBC]:
    """The solid clamped where it is attached to the cylinder."""
    u_s_bc_func = dolfinx.fem.Function(U_s)
    u_s_bc_func.x.array[:] = 0.0
    facets = reduce(np.union1d, [domain.solid.facet_tags.find(PHYSICAL_MARKERS["solid_obstacle_interface"])])
    dofs = dolfinx.fem.locate_dofs_topological(U_s, domain.solid.mesh.geometry.dim - 1, facets)
    return [dolfinx.fem.dirichletbc(u_s_bc_func, dofs)]


class ChannelQoIs(QoIs):
    """The drag and the lift on the cylinder and the solid, the displacement of the solid at ``point``, with an
    incompressible solid the violation of det(F) = 1 in it (``xfsi_solver.tools.qoi.incompressibility_violation``),
    and the smallest and largest J = det(F) of the solid and of the fluid mesh, at the points of a lattice of
    degree ``det_F_lattice_degree`` on each cell.

    The drag and lift are those at t^{n+theta} = t - (1 - theta) dt: the pressure of a step is that of
    t^{n+theta}, and they are computed with the theta averages of v and u_f (see
    ``xfsi_solver.tools.qoi.drag_lift_forms``), which makes them second order in time; from v and u_f of
    t^{n+1} they would be first order. In the row of a start state they are those of the state, with the old
    values set to it. Their quadrature degree is capped at ``max_quadrature_degree``.
    """

    def __init__(
        self,
        domain: FSIDomain,
        fields,
        forms,
        point: np.ndarray,
        max_quadrature_degree: int | None = None,
        det_F_lattice_degree: int = 4,
    ):
        f, theta = fields, forms.theta
        self.comm = domain.mesh.comm
        self.u_s = f.u_s
        gdim = domain.gdim
        incompressible = any(unknown.name == "p_S" for unknown in f.extra_unknowns)
        if gdim == 3:
            self.header = qoi.DET_F_QOI_HEADER_3D
        elif incompressible:
            self.header = qoi.DET_F_INCOMPRESSIBLE_QOI_HEADER
        else:
            self.header = qoi.DET_F_QOI_HEADER
        self.spot_dof = qoi.find_point_dof(f.U_s, point)
        # The theta averages of v and u_f; v_old and u_f_old hold the previous step when a row is written.
        self.drag_forms, self.lift_forms = qoi.drag_lift_forms(
            domain.mesh,
            theta * f.u_f + (1.0 - theta) * f.u_f_old,
            theta * f.v + (1.0 - theta) * f.v_old,
            f.p,
            forms.constants["nu_f"],
            forms.constants["rho_f"],
            [domain.ds(PHYSICAL_MARKERS["obstacle"]), domain.ds_interface_fluid],
            domain.entity_maps,
            max_quadrature_degree=max_quadrature_degree,
        )
        self.incompressibility = None
        if incompressible:
            # At convergence, u_s is the displacement that the constraint is imposed on.
            import ufl

            self.incompressibility = qoi.incompressibility_violation(
                f.u_s, ufl.dx(domain=domain.solid.mesh), domain.solid.cells
            )
        self.solid_J_range = qoi.deformation_jacobian_range(f.u_s, domain.solid.cells, det_F_lattice_degree)
        self.fluid_J_range = qoi.deformation_jacobian_range(f.u_f, domain.fluid.cells, det_F_lattice_degree)

    def row(self):
        u_spot = qoi.point_value(self.u_s, self.spot_dof)
        drag = qoi.assemble_force(self.drag_forms, self.comm)
        lift = qoi.assemble_force(self.lift_forms, self.comm)
        values = [drag, lift, u_spot]
        if self.incompressibility is not None:
            values += [*self.incompressibility()]
        J_solid, J_fluid = self.solid_J_range(), self.fluid_J_range()
        return values + [*J_solid, *J_fluid], (J_solid, J_fluid)
