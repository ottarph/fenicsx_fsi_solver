# Copyright (C) 2026 Ottar Hellan
#
# SPDX-License-Identifier: MIT

"""The domain of a monolithic ALE FSI problem: a parent mesh with tagged fluid and solid cells and the
interface between them, the submeshes of the fluid and the solid, and the measures of the forms.

The application reads or builds the mesh and its tags; :class:`FSIDomain` only needs the cell tags of the
fluid and the solid and the facet tag of the interface. Every other marker stays with the application,
which passes the measures of its boundaries to the forms itself.
"""

from dataclasses import dataclass

import dolfinx
import dolfinx.fem.petsc
import numpy as np
import ufl
from mpi4py import MPI

from xfsi_solver.tools.submesh import all_cells

# The subdomain id of the fluid side of the interface in ``FSIDomain.ds_interface_fluid``, which holds only
# these facets
INTERFACE_FLUID_TAG = 101


def read_xdmf_mesh(path, comm: MPI.Comm = MPI.COMM_WORLD):
    """Read a mesh with its cell tags ("Cell tags") and facet tags ("Facet tags") from the XDMF file
    ``path``, as the meshes of ``xfsi_solver.scripts.create_mesh_FSI2`` and ``create_mesh_FSI3D`` hold them.
    Return ``(mesh, cell_tags, facet_tags)``."""
    with dolfinx.io.XDMFFile(comm, path, "r") as infile:
        mesh = infile.read_mesh()
        cell_tags = infile.read_meshtags(mesh, name="Cell tags")
        mesh.topology.create_connectivity(mesh.topology.dim - 1, mesh.topology.dim)
        facet_tags = infile.read_meshtags(mesh, name="Facet tags")
    return mesh, cell_tags, facet_tags


def check_markers(cell_tags: dolfinx.mesh.MeshTags, facet_tags: dolfinx.mesh.MeshTags, markers: dict) -> None:
    """Raise ``ValueError`` if the cell or facet tags hold a value that is not one of ``markers``."""
    unknown = np.setdiff1d(np.union1d(cell_tags.values, facet_tags.values), list(markers.values()))
    if len(unknown) > 0:
        raise ValueError(f"The mesh tags hold values that are not physical markers: {unknown}")


@dataclass(frozen=True)
class Subdomain:
    """A submesh of the parent mesh: the fluid or the solid."""

    mesh: dolfinx.mesh.Mesh
    cell_map: dolfinx.mesh.EntityMap
    vertex_map: np.ndarray
    facet_tags: dolfinx.mesh.MeshTags  # the facet tags of the parent mesh on the submesh
    cells: np.ndarray  # all local cells of the submesh, owned and ghost

    @property
    def parent_cells(self) -> np.ndarray:
        """The cells of the parent mesh of ``cells``."""
        return self.cell_map.sub_topology_to_topology(self.cells, inverse=False)


@dataclass(frozen=True)
class FSIDomain:
    """The parent mesh, its fluid and solid submeshes, and the measures of the FSI forms.

    Build it with :meth:`from_meshtags`. ``dx_fluid`` and ``dx_solid`` are the cell measures of the fluid and
    the solid on the parent mesh, ``ds`` the exterior facet measure with the facet tags, and
    ``ds_interface_fluid`` the measure of the interface facets, integrated from the fluid cell of each, on
    which a fluid quantity such as the traction of the fluid is evaluated.
    """

    mesh: dolfinx.mesh.Mesh
    cell_tags: dolfinx.mesh.MeshTags
    facet_tags: dolfinx.mesh.MeshTags
    fluid_tag: int
    solid_tag: int
    interface_tag: int
    fluid: Subdomain
    solid: Subdomain
    interface_facets: np.ndarray  # the local interface facets of the parent mesh
    dx: ufl.Measure
    ds: ufl.Measure
    dx_fluid: ufl.Measure
    dx_solid: ufl.Measure
    ds_interface_fluid: ufl.Measure

    @classmethod
    def from_meshtags(
        cls,
        mesh: dolfinx.mesh.Mesh,
        cell_tags: dolfinx.mesh.MeshTags,
        facet_tags: dolfinx.mesh.MeshTags,
        *,
        fluid_tag: int,
        solid_tag: int,
        interface_tag: int,
    ) -> "FSIDomain":
        """The domain of the parent ``mesh``, with the fluid cells tagged ``fluid_tag`` and the solid cells
        ``solid_tag`` in ``cell_tags``, and the interface facets ``interface_tag`` in ``facet_tags``. Raises
        ``ValueError`` if there are no interface facets on any rank."""
        tdim = mesh.topology.dim
        mesh.topology.create_connectivity(tdim - 1, tdim)

        def subdomain(tag):
            submesh, cell_map, vertex_map, _ = dolfinx.mesh.create_submesh(mesh, tdim, cell_tags.find(tag))
            return submesh, cell_map, vertex_map

        fluid_mesh, fluid_cell_map, fluid_vertex_map = subdomain(fluid_tag)
        solid_mesh, solid_cell_map, solid_vertex_map = subdomain(solid_tag)
        parts = {}
        for name, (submesh, cell_map, vertex_map) in {
            "solid": (solid_mesh, solid_cell_map, solid_vertex_map),
            "fluid": (fluid_mesh, fluid_cell_map, fluid_vertex_map),
        }.items():
            sub_facet_tags = dolfinx.mesh.transfer_meshtags_to_submesh(facet_tags, submesh, vertex_map, cell_map)
            submesh.topology.create_connectivity(tdim - 1, tdim)
            parts[name] = Subdomain(submesh, cell_map, vertex_map, sub_facet_tags, all_cells(submesh))

        dx = ufl.Measure("dx", domain=mesh, subdomain_data=cell_tags)
        ds = ufl.Measure("ds", domain=mesh, subdomain_data=facet_tags)

        # The interface facets with the fluid cell of each, so that a form on them is integrated from the
        # fluid side.
        import scifem

        interface_facets = facet_tags.find(interface_tag)
        if mesh.comm.allreduce(interface_facets.size, op=MPI.SUM) == 0:
            raise ValueError(f"No interface facets, tagged {interface_tag}, in the facet tags")
        idata = scifem.compute_interface_data(cell_tags, interface_facets)
        if idata.shape[0] > 0 and cell_tags.values[idata[0, 0]] == fluid_tag:
            fluid_entities = idata[:, :2]
        else:
            fluid_entities = idata[:, 2:]
        interface_measure = ufl.Measure(
            "ds", domain=mesh, subdomain_data=[(INTERFACE_FLUID_TAG, fluid_entities.flatten())]
        )

        return cls(
            mesh=mesh,
            cell_tags=cell_tags,
            facet_tags=facet_tags,
            fluid_tag=fluid_tag,
            solid_tag=solid_tag,
            interface_tag=interface_tag,
            fluid=parts["fluid"],
            solid=parts["solid"],
            interface_facets=interface_facets,
            dx=dx,
            ds=ds,
            dx_fluid=dx(fluid_tag),
            dx_solid=dx(solid_tag),
            ds_interface_fluid=interface_measure(INTERFACE_FLUID_TAG),
        )

    @property
    def entity_maps(self) -> list[dolfinx.mesh.EntityMap]:
        """The entity maps of forms that mix the parent mesh and the submeshes."""
        return [self.fluid.cell_map, self.solid.cell_map]

    @property
    def gdim(self) -> int:
        return self.mesh.geometry.dim

    def subdomain(self, name: str) -> Subdomain:
        """The subdomain ``"fluid"`` or ``"solid"``."""
        if name not in ("fluid", "solid"):
            raise ValueError(f"No subdomain {name!r}: the subdomains are 'fluid' and 'solid'")
        return getattr(self, name)
