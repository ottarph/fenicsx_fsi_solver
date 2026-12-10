# Copyright (C) 2025 Ottar Hellan
#
# SPDX-License-Identifier: MIT

import sys

import gmsh

gmsh.initialize(sys.argv)
import numpy as np


def create_mesh(
    fine: bool = False,
    coarse: bool = False,
    coarse_factor: float = 4.0,
    quads: bool = True,
    semi_structured_quad: bool = True,
    second_order: bool = True,
    solid_refinement: float = 1.0,
    refinements: int = 0,
    tip_refinement: float = 1.0,
    tip_refinement_radius: float = 0.02,
    tip_chamfer: float = 0.0,
    path: str | None = None,
):
    """Generate the FSI2 benchmark mesh (solid flag + ALE fluid domain) and
    write it to ``data/meshes/fsi2/mesh<suffix>.xdmf``.

    Parameters
    ----------
    fine:
        Use a finer base resolution.
    coarse:
        Deliberately coarser mesh, for fast smoke-testing only (not for
        demo/production use). Scales the resolution parameters up by
        ``coarse_factor`` and appends a "_coarse" suffix to the output
        filename, so it never overwrites the regular meshes.
    coarse_factor:
        Factor by which resolutions are scaled up when ``coarse`` is set.
    quads:
        Recombine the mesh into quadrilateral cells.
    semi_structured_quad:
        Use the quasi-structured quad algorithm instead of
        Frontal-Delaunay-for-quads + recombine. Only relevant when ``quads``
        is set.
    second_order:
        Use a second order (curved) mesh.
    solid_refinement:
        Divide the element size in the solid, and on its boundary, by this factor, keeping the
        sizes elsewhere. The fluid cells grade from the solid boundary to their usual size. With a
        factor other than 1, "_solid<factor>x" is appended to the output filename.
    refinements:
        Split every cell of the linear mesh into four this many times, before the mesh is made
        second order, so the refined meshes are nested in the unrefined one and the new nodes on
        curved boundaries lie on the geometry. With a count other than 0, "_ref<count>" is appended
        to the output filename.
    tip_refinement:
        Divide the element size at the two corners of the free end of the solid by this factor. The
        size grows linearly with the distance from the nearer corner, back to the size near the solid
        at ``tip_refinement_radius``. The fluid sees these corners as re-entrant, where the velocity
        gradient is singular. With a factor other than 1, "_tip<factor>x" is appended to the output
        filename.
    tip_refinement_radius:
        The distance from the corners within which ``tip_refinement`` refines.
    tip_chamfer:
        Cut the two corners of the free end of the solid at 45 degrees, removing a right triangle with legs of this
        length from each. The end then has four corners, each of 135 degrees in the solid and 225 degrees in the
        fluid, at (A_x - c, A_y +- h/2) and (A_x, A_y +- (h/2 - c)); the point A stays on the solid's boundary.
        ``tip_refinement`` then refines at these four corners. With a length other than 0, "_chamfer<length>" is
        appended to the output filename.
    path:
        Write the mesh here instead of to the path built from the options.
    """

    L, H, r = 2.5, 0.41, 0.05
    C_x, C_y = 0.2, 0.2
    l, h, A_x, A_y = 0.35, 0.02, 0.6, 0.2
    gdim = 2

    flag_left = C_x + r * np.cos(np.arcsin(h / (2 * r)))
    flag_right = A_x
    flag_bot = C_y - h / 2
    flag_top = C_y + h / 2

    E_1_right = flag_left
    E_2_left = 0.9

    theta = np.pi / 3

    if fine:
        resolution_far = 0.0125
        resolution_close = resolution_far / 5
        resolution_ultra_far = H / 16
    else:
        resolution_far = 0.025
        resolution_close = resolution_far / 5
        resolution_ultra_far = H / 8

    if quads:
        resolution_far *= 2
        resolution_close *= 2
        resolution_ultra_far *= 2

    if coarse:
        resolution_far *= coarse_factor
        resolution_close *= coarse_factor
        resolution_ultra_far *= coarse_factor

    if not 0.0 <= tip_chamfer < h / 2:
        raise ValueError(f"tip_chamfer must be in [0, {h / 2}), not {tip_chamfer}")
    if tip_chamfer > 0.0:
        tip_corners = [
            (flag_right - tip_chamfer, flag_top),
            (flag_right, flag_top - tip_chamfer),
            (flag_right, flag_bot + tip_chamfer),
            (flag_right - tip_chamfer, flag_bot),
        ]
    else:
        tip_corners = [(flag_right, flag_top), (flag_right, flag_bot)]

    flag_tl_point = gmsh.model.occ.addPoint(flag_left, flag_top, 0.0)
    flag_bl_point = gmsh.model.occ.addPoint(flag_left, flag_bot, 0.0)
    tip_points = [gmsh.model.occ.addPoint(x, y, 0.0) for x, y in tip_corners]
    flag_tr_point, flag_br_point = tip_points[0], tip_points[-1]

    obstacle_left_point = gmsh.model.occ.addPoint(C_x - r, C_y, 0.0)
    obstacle_right_point = gmsh.model.occ.addPoint(C_x + r, C_y, 0.0)

    flag_top_curve = gmsh.model.occ.addLine(flag_tl_point, flag_tr_point)
    flag_end_curves = [gmsh.model.occ.addLine(a, b) for a, b in zip(tip_points[:-1], tip_points[1:], strict=True)]
    flag_bottom_curve = gmsh.model.occ.addLine(flag_br_point, flag_bl_point)
    flag_left_curve = gmsh.model.occ.addCircleArc(flag_bl_point, obstacle_right_point, flag_tl_point, center=False)

    obstacle_left_curve = gmsh.model.occ.addCircleArc(flag_tl_point, obstacle_left_point, flag_bl_point, center=False)

    flag_loop = gmsh.model.occ.addCurveLoop([flag_top_curve, *flag_end_curves, flag_bottom_curve, flag_left_curve])
    obstacle_loop = gmsh.model.occ.addCurveLoop([flag_left_curve, obstacle_left_curve])

    flag = gmsh.model.occ.addPlaneSurface([flag_loop])
    obstacle = gmsh.model.occ.addPlaneSurface([obstacle_loop])

    gmsh.model.occ.synchronize()

    channel = gmsh.model.occ.addRectangle(0, 0, 0, L, H)

    gmsh.model.occ.synchronize()

    tags = gmsh.model.getEntities(dim=2)

    cylinder_tag = next(
        filter(
            lambda x: np.allclose(gmsh.model.occ.getCenterOfMass(*x), [C_x, C_y, 0], atol=1e-3),
            gmsh.model.getEntities(dim=2),
        )
    )

    # Sliver might not exist anymore after change to obstacle creation
    try:
        sliver_tag = next(filter(lambda x: gmsh.model.occ.getMass(*x) < 1e-4, gmsh.model.getEntities(dim=2)))
        tags, _ = gmsh.model.occ.cut(tags, [cylinder_tag, sliver_tag])
    except StopIteration:
        tags, _ = gmsh.model.occ.cut(tags, [cylinder_tag])

    gmsh.model.occ.synchronize()

    fluid_tags = []
    solid_tags = []
    ALE_tags = []

    for tag in tags:
        if gmsh.model.occ.getMass(*tag) < 1.1 * (flag_right - flag_left) * h:
            # if np.isclose(gmsh.model.occ.getCenterOfMass(*tag)[0], 0.5*(flag_right+flag_left), atol=1e-6):

            solid_tags.append(tag[1])
        else:
            ALE_tags.append(tag[1])
            print(ALE_tags)

    gmsh.model.addPhysicalGroup(2, solid_tags, 1, name="solid")
    gmsh.model.addPhysicalGroup(2, ALE_tags, 2, name="ALE_fluid")

    solid_fluid_int_tags = []
    solid_obstacle_int_tags = []

    inflow_tags = []
    outflow_tags = []
    obstacle_tags = []
    channel_side_tags = []

    line_tags = gmsh.model.getEntities(dim=1)
    for line_tag in line_tags:
        cell_adj, point_adj = gmsh.model.getAdjacencies(1, line_tag[1])
        a, b = [gmsh.model.getValue(0, p, []) for p in point_adj]
        if len(cell_adj) == 2:  # Interface boundary
            solid_fluid_int_tags.append(line_tag[1])
        else:  # Domain boundary
            if np.isclose(a[0], 0) and np.isclose(b[0], 0):
                inflow_tags.append(line_tag[1])
            elif np.isclose(a[0], L) and np.isclose(b[0], L):
                outflow_tags.append(line_tag[1])
            elif np.isclose(a[1], 0) and np.isclose(b[1], 0):
                channel_side_tags.append(line_tag[1])
            elif np.isclose(a[1], H) and np.isclose(b[1], H):
                channel_side_tags.append(line_tag[1])
            elif np.isclose(gmsh.model.occ.getCenterOfMass(1, line_tag[1])[0], C_x, atol=1e-2):
                obstacle_tags.append(line_tag[1])
            elif np.isclose(gmsh.model.occ.getCenterOfMass(1, line_tag[1])[0], flag_left, atol=2e-3):
                solid_obstacle_int_tags.append(line_tag[1])
            else:
                raise ValueError()

    gmsh.model.addPhysicalGroup(1, solid_fluid_int_tags, 11, name="solid_fluid_interface")

    gmsh.model.addPhysicalGroup(1, obstacle_tags, 21, name="obstacle")
    gmsh.model.addPhysicalGroup(1, inflow_tags, 22, name="inflow")
    gmsh.model.addPhysicalGroup(1, outflow_tags, 23, name="outflow")
    gmsh.model.addPhysicalGroup(1, channel_side_tags, 24, name="channel_side")
    gmsh.model.addPhysicalGroup(1, solid_obstacle_int_tags, 25, name="solid_obstacle_interface")

    gmsh.model.occ.synchronize()

    for tag in tags:
        if gmsh.model.occ.getMass(*tag) < 1.1 * (flag_right - flag_left) * h:
            # The solid domain
            curve_adj = gmsh.model.getAdjacencies(2, tag[1])[1]
            for curve_tag in curve_adj:
                point_adj = gmsh.model.getAdjacencies(1, curve_tag)[1]
                for point_tag in point_adj:
                    # Set mesh size close to the solid to resolution_close for all point
                    # entities on the solid boundary.
                    gmsh.model.mesh.setSize([(0, point_tag)], resolution_close)

        else:
            # The fluid domain
            curve_adj = gmsh.model.getAdjacencies(2, tag[1])[1]
            for curve_tag in curve_adj:
                com = gmsh.model.occ.getCenterOfMass(1, curve_tag)
                if np.isclose(com[1], C_y) and C_x - r < com[0] < C_x + r:  # The left side of the obstacle
                    point_adj = gmsh.model.getAdjacencies(1, curve_tag)[1]
                    for point_tag in point_adj:
                        # Set mesh size close to the obstacle to resolution_close for all point
                        # entities on the left obstacle boundary.
                        gmsh.model.mesh.setSize([(0, point_tag)], resolution_close)

    gmsh.model.occ.synchronize()

    size_fields = []
    if solid_refinement != 1.0:
        # A size field on the solid and its boundary, instead of point sizes, which would also
        # refine the left obstacle arc, since its end points are corners of the solid.
        solid_size_field = gmsh.model.mesh.field.add("Constant")
        gmsh.model.mesh.field.setNumbers(solid_size_field, "SurfacesList", solid_tags)
        gmsh.model.mesh.field.setNumber(solid_size_field, "VIn", resolution_close / solid_refinement)
        size_fields.append(solid_size_field)

    if tip_refinement != 1.0:
        tip_points = [
            point_tag
            for _, point_tag in gmsh.model.getEntities(dim=0)
            if any(np.allclose(gmsh.model.getValue(0, point_tag, []), [x, y, 0.0], atol=1e-8) for x, y in tip_corners)
        ]
        assert len(tip_points) == len(tip_corners)
        tip_distance_field = gmsh.model.mesh.field.add("Distance")
        gmsh.model.mesh.field.setNumbers(tip_distance_field, "PointsList", tip_points)
        tip_size_field = gmsh.model.mesh.field.add("Threshold")
        gmsh.model.mesh.field.setNumber(tip_size_field, "InField", tip_distance_field)
        gmsh.model.mesh.field.setNumber(tip_size_field, "SizeMin", resolution_close / tip_refinement)
        gmsh.model.mesh.field.setNumber(tip_size_field, "SizeMax", resolution_close)
        gmsh.model.mesh.field.setNumber(tip_size_field, "DistMin", 0.0)
        gmsh.model.mesh.field.setNumber(tip_size_field, "DistMax", tip_refinement_radius)
        # Outside the radius, leave the sizes to the points
        gmsh.model.mesh.field.setNumber(tip_size_field, "StopAtDistMax", 1)
        size_fields.append(tip_size_field)

    if len(size_fields) == 1:
        gmsh.model.mesh.field.setAsBackgroundMesh(size_fields[0])
    elif len(size_fields) > 1:
        min_field = gmsh.model.mesh.field.add("Min")
        gmsh.model.mesh.field.setNumbers(min_field, "FieldsList", size_fields)
        gmsh.model.mesh.field.setAsBackgroundMesh(min_field)

    gmsh.model.occ.addPoint(E_2_left, 0.0, 0.0, meshSize=resolution_far)
    gmsh.model.occ.addPoint(E_2_left, H, 0.0, meshSize=resolution_far)

    gmsh.model.occ.synchronize()

    point_tags = gmsh.model.getEntities(dim=0)

    for point_tag in point_tags:
        point_x = gmsh.model.getValue(0, point_tag[1], [])
        if point_x[0] > 0.9 * L:
            gmsh.model.mesh.setSize([(0, point_tag[1])], resolution_ultra_far)
        else:
            if np.isclose(point_x[0], 0.0) or np.isclose(point_x[1], 0.0) or np.isclose(point_x[1], H):
                gmsh.model.mesh.setSize([(0, point_tag[1])], resolution_far)

        if quads and not semi_structured_quad:
            if np.all(np.isclose(point_x, np.array([flag_right, C_y + 0.5 * h, 0.0]), atol=1e-3)):
                gmsh.model.mesh.setSize([(0, point_tag[1])], resolution_close / 2)
            elif np.all(np.isclose(point_x, np.array([flag_right, C_y - 0.5 * h, 0.0]), atol=1e-3)):
                gmsh.model.mesh.setSize([(0, point_tag[1])], resolution_close / 2)
            elif np.all(np.isclose(point_x, np.array([flag_left, C_y + 0.5 * h, 0.0]), atol=1e-3)):
                gmsh.model.mesh.setSize([(0, point_tag[1])], resolution_close / 2)
            elif np.all(np.isclose(point_x, np.array([flag_left, C_y - 0.5 * h, 0.0]), atol=1e-3)):
                gmsh.model.mesh.setSize([(0, point_tag[1])], resolution_close / 2)

    # 1: MeshAdapt
    # 2: Automatic
    # 3: Initial mesh only
    # 5: Delaunay
    # 6: Frontal-Delaunay (Default)
    # 7: BAMG
    # 8: Frontal-Delaunay for Quads
    # 9: Packing of Parallelograms
    # 11: Quasi-structured Quad

    # gmsh.option.setNumber("Mesh.Algorithm", 5)

    if quads:
        if semi_structured_quad:
            gmsh.option.setNumber("Mesh.Algorithm", 11)
        else:
            gmsh.option.setNumber("Mesh.Algorithm", 8)
            gmsh.option.setNumber("Mesh.RecombineAll", 1)
        gmsh.option.setNumber("Mesh.RecombinationAlgorithm", 2)
        # gmsh.option.setNumber("Mesh.SubdivisionAlgorithm", 1)

    gmsh.model.occ.synchronize()

    gmsh.model.mesh.generate(gdim)

    for _ in range(refinements):
        gmsh.model.mesh.refine()

    if second_order:
        # Use second order mesh
        gmsh.model.mesh.setOrder(2)

    # gmsh.write("test.msh")

    import dolfinx.io
    from mpi4py import MPI

    gmsh_model_rank = 0
    mesh_comm = MPI.COMM_WORLD
    out = dolfinx.io.gmsh.model_to_mesh(gmsh.model, mesh_comm, gmsh_model_rank, gdim=gdim)
    domain = out.mesh
    cell_markers = out.cell_tags
    facet_markers = out.facet_tags
    cell_markers.name = "Cell tags"
    facet_markers.name = "Facet tags"

    domain.topology.create_connectivity(1, 2)

    if mesh_comm.rank == gmsh_model_rank:
        print(f"{domain.geometry.x.shape = }")

    from pathlib import Path

    mesh_path = Path(
        path
        or f"data/meshes/fsi2/mesh{'_quad' if quads else ''}{'_ssq' if semi_structured_quad else ''}{'_fine' if fine else ''}{'_sec' if second_order else ''}{'_coarse' if coarse else ''}{f'_solid{solid_refinement:g}x' if solid_refinement != 1.0 else ''}{f'_ref{refinements}' if refinements else ''}{f'_tip{tip_refinement:g}x' if tip_refinement != 1.0 else ''}{f'_chamfer{tip_chamfer:g}' if tip_chamfer else ''}.xdmf"
    )

    from dolfinx.io import XDMFFile

    with XDMFFile(MPI.COMM_WORLD, mesh_path, "w") as xdmf:
        xdmf.write_mesh(domain)
        xdmf.write_meshtags(cell_markers, domain.geometry)
        xdmf.write_meshtags(facet_markers, domain.geometry)

    # gmsh.fltk.finalize()
    # gmsh.fltk.run()


def main():
    create_mesh(
        fine=False,
        coarse=False,
        coarse_factor=4.0,
        quads=True,
        semi_structured_quad=True,
        second_order=True,
    )


if __name__ == "__main__":
    main()
