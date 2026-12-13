# Copyright (C) 2026 Ottar Hellan
#
# SPDX-License-Identifier: MIT

"""The quadrilateral mesh of the flexible flap behind a square head (Wall and Ramm, 1998), in the set-up of
Schott, Ager and Wall (arXiv:1808.00343, Sect. 4.3).

A flexible tail of 4.0 x 0.06 is clamped at its front end to the back of a fixed square head of edge 1.0. The
origin is the midpoint of the left end of the tail, so the head is [-1, 0] x [-0.5, 0.5] and the tail
[0, 4] x [-0.03, 0.03], both shifted by ``epsilon`` in y, the imperfection that makes the vortices detach
asymmetrically. The fluid fills the rest of the rectangle [-5.5, 12] x [-6, 6]; the head is a hole in the mesh.

The tail is a structured grid of ``tail_cells_thick`` cells across and as many along it as make cells of
about ``resolution_close``. The fluid has cells of ``resolution_close`` on the tail and the head, growing to
``resolution_far`` linearly in the distance between ``distance_close`` and ``distance_far`` from them. gmsh's
Frontal-Delaunay for quads meshes it with twice these sizes, recombines the triangles into quads, and splits
every cell into quads, so that all cells are quads.

The markers are those of ``xfsi_solver.benchmarks.wall_flap.PHYSICAL_MARKERS``.
"""

import sys
from pathlib import Path

import gmsh
import numpy as np

# The geometry of Schott et al. (2018), Fig. 14
X_MIN, X_MAX, Y_MIN, Y_MAX = -5.5, 12.0, -6.0, 6.0
HEAD_SIZE = 1.0
TAIL_LENGTH, TAIL_THICKNESS = 4.0, 0.06
EPSILON = 1.0e-3


def create_mesh(
    resolution_close: float = 0.03,
    resolution_far: float = 0.5,
    distance_close: float = 0.1,
    distance_far: float = 3.0,
    tail_cells_thick: int = 2,
    epsilon: float = EPSILON,
    coarse: bool = False,
    coarse_factor: float = 3.0,
    second_order: bool = False,
    path: str | None = None,
):
    """Generate the mesh and write it to ``path``, by default ``data/meshes/wall_flap/mesh_quad<suffix>.xdmf``.

    Parameters
    ----------
    resolution_close:
        The cell size on the tail and the head, and along the tail in the solid.
    resolution_far:
        The largest cell size, from ``distance_far`` away from the tail and the head on.
    distance_close, distance_far:
        The distances from the tail and the head over which the cell size grows from ``resolution_close`` to
        ``resolution_far``.
    tail_cells_thick:
        The number of cells across the tail, even.
    epsilon:
        The shift of the head and the tail in y.
    coarse:
        A coarser mesh, for fast smoke tests only: the sizes are multiplied by ``coarse_factor``, the tail keeps
        ``tail_cells_thick`` cells across, and "_coarse" is appended to the file name.
    second_order:
        Make the mesh second order. The boundaries are straight, so this only adds nodes; "_sec" is appended to
        the file name.
    path:
        Write the mesh here instead of to the path built from the options.
    """
    if coarse:
        resolution_close *= coarse_factor
        resolution_far *= coarse_factor
    gdim = 2
    tail_left, tail_bottom = 0.0, epsilon - TAIL_THICKNESS / 2
    head_left, head_bottom = -HEAD_SIZE, epsilon - HEAD_SIZE / 2

    # Other mesh scripts initialize gmsh when they are imported, and leave it initialized
    initialized_here = not gmsh.isInitialized()
    if initialized_here:
        gmsh.initialize(sys.argv)
    gmsh.model.add("wall_flap")
    occ = gmsh.model.occ
    channel = occ.addRectangle(X_MIN, Y_MIN, 0.0, X_MAX - X_MIN, Y_MAX - Y_MIN)
    head = occ.addRectangle(head_left, head_bottom, 0.0, HEAD_SIZE, HEAD_SIZE)
    tail = occ.addRectangle(tail_left, tail_bottom, 0.0, TAIL_LENGTH, TAIL_THICKNESS)
    occ.cut([(2, channel)], [(2, head)])
    occ.fragment([(2, channel)], [(2, tail)])
    occ.synchronize()

    # The surfaces: the tail is the small one
    surfaces = gmsh.model.getEntities(dim=2)
    solid_tags = [s for _, s in surfaces if occ.getMass(2, s) < 1.1 * TAIL_LENGTH * TAIL_THICKNESS]
    fluid_tags = [s for _, s in surfaces if s not in solid_tags]
    if len(solid_tags) != 1 or len(fluid_tags) != 1:
        raise RuntimeError(f"Expected one solid and one fluid surface, got {solid_tags} and {fluid_tags}")
    gmsh.model.addPhysicalGroup(2, solid_tags, 1, name="solid")
    gmsh.model.addPhysicalGroup(2, fluid_tags, 2, name="ALE_fluid")

    def on_line(a, b, axis, value):
        return np.isclose(a[axis], value) and np.isclose(b[axis], value)

    groups = {name: [] for name in ("interface", "head", "inflow", "outflow", "slip", "clamp")}
    tail_long, tail_short = [], []
    for _, curve in gmsh.model.getEntities(dim=1):
        surfaces_adj, points = gmsh.model.getAdjacencies(1, curve)
        a, b = (gmsh.model.getValue(0, p, []) for p in points)
        if len(surfaces_adj) == 2:
            groups["interface"].append(curve)
        elif on_line(a, b, 0, X_MIN):
            groups["inflow"].append(curve)
        elif on_line(a, b, 0, X_MAX):
            groups["outflow"].append(curve)
        elif on_line(a, b, 1, Y_MIN) or on_line(a, b, 1, Y_MAX):
            groups["slip"].append(curve)
        elif surfaces_adj[0] in solid_tags:
            # The left end of the tail, on the head
            groups["clamp"].append(curve)
        else:
            groups["head"].append(curve)
        if surfaces_adj[0] in solid_tags or (len(surfaces_adj) == 2 and solid_tags[0] in surfaces_adj):
            (tail_long if np.isclose(a[1], b[1]) else tail_short).append(curve)
    if len(groups["clamp"]) != 1 or len(groups["interface"]) != 3 or len(groups["head"]) != 5:
        raise RuntimeError(f"Unexpected boundary curves: {groups}")
    gmsh.model.addPhysicalGroup(1, groups["interface"], 11, name="solid_fluid_interface")
    gmsh.model.addPhysicalGroup(1, groups["head"], 21, name="obstacle")
    gmsh.model.addPhysicalGroup(1, groups["inflow"], 22, name="inflow")
    gmsh.model.addPhysicalGroup(1, groups["outflow"], 23, name="outflow")
    gmsh.model.addPhysicalGroup(1, groups["slip"], 24, name="slip_wall")
    gmsh.model.addPhysicalGroup(1, groups["clamp"], 25, name="solid_obstacle_interface")

    # gmsh meshes with twice the cell sizes, recombines the triangles into quads where it can (Blossom), and splits
    # every cell, quad or triangle, into quads (the subdivision), so that all cells are quads; Blossom alone leaves
    # triangles where the cell size changes fast, as at the tip of a coarse tail.
    if tail_cells_thick % 2 != 0:
        raise ValueError(f"The number of cells across the tail, {tail_cells_thick}, must be even")
    num_along = 2 * max(1, int(round(TAIL_LENGTH / (2 * resolution_close))))

    # The tail: a structured grid
    for curve in tail_long:
        gmsh.model.mesh.setTransfiniteCurve(curve, num_along // 2 + 1)
    for curve in tail_short:
        gmsh.model.mesh.setTransfiniteCurve(curve, tail_cells_thick // 2 + 1)
    gmsh.model.mesh.setTransfiniteSurface(solid_tags[0])
    gmsh.model.mesh.setRecombine(2, solid_tags[0])

    # The fluid: the size grows with the distance from the tail and the head
    distance = gmsh.model.mesh.field.add("Distance")
    gmsh.model.mesh.field.setNumbers(distance, "CurvesList", groups["interface"] + groups["head"])
    gmsh.model.mesh.field.setNumber(distance, "Sampling", 200)
    threshold = gmsh.model.mesh.field.add("Threshold")
    gmsh.model.mesh.field.setNumber(threshold, "InField", distance)
    gmsh.model.mesh.field.setNumber(threshold, "SizeMin", 2 * resolution_close)
    gmsh.model.mesh.field.setNumber(threshold, "SizeMax", 2 * resolution_far)
    gmsh.model.mesh.field.setNumber(threshold, "DistMin", distance_close)
    gmsh.model.mesh.field.setNumber(threshold, "DistMax", distance_far)
    gmsh.model.mesh.field.setAsBackgroundMesh(threshold)
    gmsh.option.setNumber("Mesh.MeshSizeExtendFromBoundary", 0)
    gmsh.option.setNumber("Mesh.MeshSizeFromPoints", 0)
    gmsh.option.setNumber("Mesh.MeshSizeFromCurvature", 0)

    # 8: Frontal-Delaunay for quads. The quasi-structured quad algorithm of the FSI2 meshes (11) ignores the size
    # field and splits the cells of the transfinite tail.
    gmsh.option.setNumber("Mesh.Algorithm", 8)
    gmsh.option.setNumber("Mesh.RecombineAll", 1)
    gmsh.option.setNumber("Mesh.RecombinationAlgorithm", 1)  # Blossom
    gmsh.option.setNumber("Mesh.SubdivisionAlgorithm", 1)  # all quadrangles
    # Blossom applies only to an even number of triangles, which needs an even number of edges on the boundary of
    # the fluid; the inflow gets one edge more if it is odd. Otherwise gmsh recombines fewer triangles, and the
    # subdivision splits each of the others into three quads of lower quality.
    gmsh.model.mesh.generate(1)
    fluid_curves = [curve for _, curve in gmsh.model.getBoundary([(2, fluid_tags[0])], oriented=False)]

    def num_edges(curve):
        return len(gmsh.model.mesh.getElements(1, curve)[1][0])

    if sum(num_edges(curve) for curve in fluid_curves) % 2 == 1:
        inflow = groups["inflow"][0]
        gmsh.model.mesh.setTransfiniteCurve(inflow, num_edges(inflow) + 2)
        gmsh.model.mesh.clear()
    gmsh.model.mesh.generate(gdim)
    element_types = set(gmsh.model.mesh.getElementTypes(dim=2))
    if element_types != {3}:  # 3: 4-node quadrangle
        raise RuntimeError(f"The mesh has cells other than quadrilaterals, of the gmsh types {element_types}")
    _, element_tags, _ = gmsh.model.mesh.getElements(dim=2)
    quality = gmsh.model.mesh.getElementQualities(element_tags[0], "minSICN")
    print(f"Signed inverse condition number of the cells: min {quality.min():.3f}, mean {quality.mean():.3f}")
    if second_order:
        gmsh.model.mesh.setOrder(2)

    import dolfinx.io
    from mpi4py import MPI

    comm = MPI.COMM_WORLD
    out = dolfinx.io.gmsh.model_to_mesh(gmsh.model, comm, 0, gdim=gdim)
    mesh, cell_tags, facet_tags = out.mesh, out.cell_tags, out.facet_tags
    cell_tags.name = "Cell tags"
    facet_tags.name = "Facet tags"
    mesh.topology.create_connectivity(1, 2)
    gmsh.model.remove()
    if initialized_here:
        gmsh.finalize()

    suffix = f"{'_sec' if second_order else ''}{'_coarse' if coarse else ''}"
    mesh_path = Path(path or f"data/meshes/wall_flap/mesh_quad{suffix}.xdmf")
    num_cells = mesh.topology.index_map(gdim).size_global
    num_solid_cells = comm.allreduce(int(np.sum(cell_tags.values == 1)), op=MPI.SUM)
    if comm.rank == 0:
        mesh_path.parent.mkdir(parents=True, exist_ok=True)
        print(f"{mesh_path}: {num_cells} cells, {num_solid_cells} in the solid ({num_along} x {tail_cells_thick})")
    with dolfinx.io.XDMFFile(comm, mesh_path, "w") as xdmf:
        xdmf.write_mesh(mesh)
        xdmf.write_meshtags(cell_tags, mesh.geometry)
        xdmf.write_meshtags(facet_tags, mesh.geometry)
    return mesh_path


def main():
    create_mesh()


if __name__ == "__main__":
    main()
