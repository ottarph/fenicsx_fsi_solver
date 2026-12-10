import dolfinx
import dolfinx.fem.petsc
import numpy as np
import pytest
import ufl

from xfsi_solver.scripts.refine_mesh_near_points import cell_vertices, read_mesh, refine_levels

MESH = "data/meshes/fsi2/refinement/mesh_sec_ref0.xdmf"
CORNERS = [0.6, 0.19, 0.6, 0.21]


def measures(mesh, cell_tags, facet_tags):
    """The area of each cell tag and the length of each facet tag."""
    dx = ufl.Measure("dx", domain=mesh, subdomain_data=cell_tags)
    ds = ufl.Measure("ds", domain=mesh, subdomain_data=facet_tags)
    dS = ufl.Measure("dS", domain=mesh, subdomain_data=facet_tags)
    one = dolfinx.fem.Constant(mesh, 1.0)
    result = {}
    for tag in np.unique(cell_tags.values):
        result[f"cell {tag}"] = dolfinx.fem.assemble_scalar(dolfinx.fem.form(one * dx(int(tag))))
    for tag in np.unique(facet_tags.values):
        form = dolfinx.fem.form(one * ds(int(tag)) + one("+") * dS(int(tag)))
        result[f"facet {tag}"] = dolfinx.fem.assemble_scalar(form)
    return result


def corner_patch(mesh, corner):
    """The other two vertices of each cell at ``corner``, relative to it, in a canonical order."""
    vertices = cell_vertices(mesh)
    at = np.linalg.norm(vertices - corner, axis=2) < 1e-12
    cells = np.flatnonzero(at.any(axis=1))
    return np.array(sorted(np.sort(vertices[c][~at[c]] - corner, axis=0).ravel().tolist() for c in cells))


def test_refinement_is_nested_self_similar_and_keeps_the_tagged_measures(tmp_path):
    original = measures(*read_mesh(MESH))
    paths = refine_levels(MESH, tmp_path, CORNERS, 0.02, 3)
    mesh0, cells0, facets0 = read_mesh(paths[0])
    assert mesh0.geometry.cmaps[0].degree == 1
    # the affine mesh only loses the curved edges on the cylinder
    reference = measures(mesh0, cells0, facets0)
    assert reference.keys() == original.keys()
    for key in reference:
        assert reference[key] == pytest.approx(original[key], rel=1e-3), key
    previous = mesh0
    for path in paths[1:]:
        mesh, cell_tags, facet_tags = read_mesh(path)
        assert mesh.topology.index_map(2).size_global > previous.topology.index_map(2).size_global
        refined = measures(mesh, cell_tags, facet_tags)
        assert refined.keys() == reference.keys()
        for key in reference:
            assert refined[key] == pytest.approx(reference[key], rel=1e-12), key
        # nested: every vertex of the coarser mesh is a vertex of this one
        distance = np.min(
            np.linalg.norm(previous.geometry.x[:, None, :2] - mesh.geometry.x[None, :, :2], axis=2), axis=1
        )
        assert distance.max() < 1e-14
        previous = mesh
    # self-similar: from level 1 on, the cells at each corner are scaled copies, half the size at each level
    patches = {
        tuple(c): [corner_patch(read_mesh(p)[0], c) * 2**k for k, p in enumerate(paths)]
        for c in np.reshape(CORNERS, (-1, 2))
    }
    for corner, patch in patches.items():
        for k in (2, 3):
            np.testing.assert_allclose(patch[k], patch[1], atol=1e-12, err_msg=f"{corner}, level {k}")
