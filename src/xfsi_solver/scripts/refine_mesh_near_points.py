# Copyright (C) 2026 Ottar Hellan
#
# SPDX-License-Identifier: MIT

"""Nested refinement of a triangle mesh near given points, with its cell and facet tags, by dolfinx's refinement.

    python -m xfsi_solver.scripts.refine_mesh_near_points MESH OUT_DIR --levels 8 --radius 0.02 \\
        --points 0.6 0.19 0.6 0.21

The mesh is first made affine (degree 1, the mesh of its cells' vertices; a second-order mesh loses its curved
edges, which in the FSI2 meshes lie on the cylinder, far from the beam's corners) and written as
``OUT_DIR/<mesh stem>_near0.xdmf``. Level k (k = 1, ..., levels) then marks every edge of the cells with a vertex
within radius / 2^(k-1) of one of the points, refines with ``dolfinx.mesh.refine`` (Plaza's algorithm, which adds the
cells needed to keep the mesh conforming), carries the tags over with ``dolfinx.mesh.transfer_meshtag`` and writes
``OUT_DIR/<mesh stem>_near{k}.xdmf``. Each mesh is nested in the one before, and the cells at the points halve in
size at each level. Serial only.
"""

import argparse
from pathlib import Path

import basix.ufl
import dolfinx
import dolfinx.io
import dolfinx.mesh
import numpy as np
import scipy.spatial
import ufl
from mpi4py import MPI


def read_mesh(path):
    with dolfinx.io.XDMFFile(MPI.COMM_WORLD, str(path), "r") as infile:
        mesh = infile.read_mesh()
        cell_tags = infile.read_meshtags(mesh, name="Cell tags")
        mesh.topology.create_connectivity(mesh.topology.dim - 1, mesh.topology.dim)
        facet_tags = infile.read_meshtags(mesh, name="Facet tags")
    return mesh, cell_tags, facet_tags


def write_mesh(path, mesh, cell_tags, facet_tags):
    cell_tags.name, facet_tags.name = "Cell tags", "Facet tags"
    with dolfinx.io.XDMFFile(MPI.COMM_WORLD, str(path), "w") as xdmf:
        xdmf.write_mesh(mesh)
        xdmf.write_meshtags(cell_tags, mesh.geometry)
        xdmf.write_meshtags(facet_tags, mesh.geometry)


def cell_vertices(mesh) -> np.ndarray:
    """(num_cells, 3, gdim): the coordinates of each cell's three vertices."""
    return mesh.geometry.x[mesh.geometry.dofmaps[0][:, :3], : mesh.geometry.dim]


def _facet_midpoints(mesh, facets) -> np.ndarray:
    nodes = dolfinx.mesh.entities_to_geometry(mesh, mesh.topology.dim - 1, facets)
    return mesh.geometry.x[nodes[:, :2], : mesh.geometry.dim].mean(axis=1)


def _tags(mesh, dim, entities, values):
    order = np.argsort(entities)
    return dolfinx.mesh.meshtags(mesh, dim, entities[order].astype(np.int32), values[order].astype(np.int32))


def affine_mesh(mesh, cell_tags, facet_tags):
    """The degree 1 mesh of the vertices of ``mesh`` (triangles), with its cell and facet tags."""
    if MPI.COMM_WORLD.size != 1:
        raise RuntimeError("affine_mesh runs on one rank only")
    tdim, gdim = mesh.topology.dim, mesh.geometry.dim
    dofmap = mesh.geometry.dofmaps[0]
    nodes, cells = np.unique(dofmap[:, :3], return_inverse=True)
    element = basix.ufl.element("Lagrange", "triangle", 1, shape=(gdim,))
    affine = dolfinx.mesh.create_mesh(
        MPI.COMM_WORLD, cells.reshape(-1, 3).astype(np.int64), ufl.Mesh(element), mesh.geometry.x[nodes, :gdim]
    )
    affine.topology.create_connectivity(tdim - 1, tdim)
    tol = 1e-8 * np.linalg.norm(np.ptp(mesh.geometry.x, axis=0))

    # cells and facets are matched by their centroids and midpoints
    values = np.zeros(len(dofmap), dtype=np.int32)
    values[cell_tags.indices] = cell_tags.values
    distance, index = scipy.spatial.cKDTree(cell_vertices(mesh).mean(axis=1)).query(cell_vertices(affine).mean(axis=1))
    assert distance.max() < tol
    num_cells = affine.topology.index_map(tdim).size_local
    new_cell_tags = _tags(affine, tdim, np.arange(num_cells), values[index])

    facets = np.arange(affine.topology.index_map(tdim - 1).size_local, dtype=np.int32)
    tree = scipy.spatial.cKDTree(_facet_midpoints(affine, facets))
    distance, index = tree.query(_facet_midpoints(mesh, facet_tags.indices))
    assert len(distance) == 0 or distance.max() < tol
    new_facet_tags = _tags(affine, tdim - 1, facets[index], facet_tags.values)
    return affine, new_cell_tags, new_facet_tags


def refine_near_points(mesh, cell_tags, facet_tags, points, radius):
    """The affine triangle ``mesh`` with all edges of the cells that have a vertex within ``radius`` of one of
    ``points`` refined, and the tags carried over."""
    tdim, gdim = mesh.topology.dim, mesh.geometry.dim
    points = np.asarray(points, dtype=float).reshape(-1, gdim)
    vertices = cell_vertices(mesh)
    near = np.min(np.linalg.norm(vertices[:, :, None, :] - points[None, None], axis=3), axis=(1, 2)) < radius
    mesh.topology.create_connectivity(tdim, 1)
    edges = dolfinx.mesh.compute_incident_entities(mesh.topology, np.flatnonzero(near).astype(np.int32), tdim, 1)
    refined, parent_cell, parent_facet = dolfinx.mesh.refine(
        mesh, edges, option=dolfinx.mesh.RefinementOption.parent_cell_and_facet
    )
    refined.topology.create_connectivity(tdim - 1, tdim)
    new_cell_tags = dolfinx.mesh.transfer_meshtag(cell_tags, refined, parent_cell)
    new_facet_tags = dolfinx.mesh.transfer_meshtag(facet_tags, refined, parent_cell, parent_facet)
    return refined, new_cell_tags, new_facet_tags


def refine_levels(mesh_path, out_dir, points, radius, levels) -> list[Path]:
    """Write the affine mesh of the mesh in ``mesh_path`` (level 0) and ``levels`` nested refinements of it near
    ``points``, level k with the radius radius / 2^(k-1), to ``out_dir``; return their paths."""
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    mesh, cell_tags, facet_tags = affine_mesh(*read_mesh(mesh_path))
    paths = []
    for k in range(levels + 1):
        if k > 0:
            mesh, cell_tags, facet_tags = refine_near_points(mesh, cell_tags, facet_tags, points, radius / 2 ** (k - 1))
        path = out_dir / f"{Path(mesh_path).stem}_near{k}.xdmf"
        write_mesh(path, mesh, cell_tags, facet_tags)
        print(f"level {k}: {mesh.topology.index_map(2).size_global} cells, written to {path}", flush=True)
        paths.append(path)
    return paths


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("mesh", help="the triangle mesh (XDMF, with 'Cell tags' and 'Facet tags')")
    parser.add_argument("out_dir")
    parser.add_argument("--points", nargs="+", type=float, default=[0.6, 0.19, 0.6, 0.21], help="x y x y ...")
    parser.add_argument("--radius", type=float, default=0.02, help="the radius of the first level")
    parser.add_argument("--levels", type=int, default=8)
    args = parser.parse_args()
    refine_levels(args.mesh, args.out_dir, args.points, args.radius, args.levels)


if __name__ == "__main__":
    main()
