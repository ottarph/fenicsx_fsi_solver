"""The pieces of the shared FSI core, ``xfsi_solver.fsi``: FSIDomain, FSIFields, DisplacementUpdate and
NewtonOptions, on a unit square split into a fluid half (x < 0.5) and a solid half."""

import dolfinx
import dolfinx.fem.petsc
import numpy as np
import pytest
import ufl
from mpi4py import MPI

from xfsi_solver.fsi.displacement import DisplacementUpdate
from xfsi_solver.fsi.domain import FSIDomain, check_markers
from xfsi_solver.fsi.fields import FSIFields
from xfsi_solver.fsi.forms import IncompressibleMooneyRivlin
from xfsi_solver.fsi.newton import NewtonOptions
from xfsi_solver.mesh_motion import harmonic_mesh_motion

SOLID, FLUID = 1, 2
INTERFACE, WALL = 11, 21
MARKERS = {"solid": SOLID, "fluid": FLUID, "interface": INTERFACE, "wall": WALL}
ELEMENTS = {"U": ("P", 2, (2,)), "V": ("P", 2, (2,)), "P": ("P", 1), "P_S": ("P", 1)}
DT, THETA = 0.01, 0.51


def tagged_square(interface=True):
    mesh = dolfinx.mesh.create_unit_square(MPI.COMM_WORLD, 8, 8)
    tdim = mesh.topology.dim
    num_cells = mesh.topology.index_map(tdim).size_local + mesh.topology.index_map(tdim).num_ghosts
    cells = np.arange(num_cells, dtype=np.int32)
    midpoints = dolfinx.mesh.compute_midpoints(mesh, tdim, cells)
    cell_tags = dolfinx.mesh.meshtags(mesh, tdim, cells, np.where(midpoints[:, 0] < 0.5, FLUID, SOLID))

    mesh.topology.create_connectivity(tdim - 1, tdim)
    walls = dolfinx.mesh.exterior_facet_indices(mesh.topology)
    middle = dolfinx.mesh.locate_entities(mesh, tdim - 1, lambda x: np.isclose(x[0], 0.5))
    facets = [walls] + ([middle] if interface else [])
    values = [np.full(walls.size, WALL, dtype=np.int32)]
    if interface:
        values.append(np.full(middle.size, INTERFACE, dtype=np.int32))
    facets, values = np.concatenate(facets), np.concatenate(values)
    order = np.argsort(facets)
    facet_tags = dolfinx.mesh.meshtags(mesh, tdim - 1, facets[order], values[order])
    return mesh, cell_tags, facet_tags


def domain():
    mesh, cell_tags, facet_tags = tagged_square()
    return FSIDomain.from_meshtags(
        mesh, cell_tags, facet_tags, fluid_tag=FLUID, solid_tag=SOLID, interface_tag=INTERFACE
    )


def assemble_scalar(form, comm):
    return comm.allreduce(dolfinx.fem.assemble_scalar(dolfinx.fem.form(form)), op=MPI.SUM)


def test_domain_measures_and_submeshes():
    d = domain()
    comm = d.mesh.comm
    one = dolfinx.fem.Constant(d.mesh, 1.0)
    assert np.isclose(assemble_scalar(one * d.dx_fluid, comm), 0.5)
    assert np.isclose(assemble_scalar(one * d.dx_solid, comm), 0.5)
    assert np.isclose(assemble_scalar(one * d.ds(WALL), comm), 4.0)
    # The interface, of length 1, integrated from the fluid side: the cell coordinate of the fluid is x < 0.5
    x = ufl.SpatialCoordinate(d.mesh)
    assert np.isclose(assemble_scalar(one * d.ds_interface_fluid, comm), 1.0)
    assert np.isclose(assemble_scalar(x[0] * d.ds_interface_fluid, comm), 0.5)
    # The submeshes hold the cells of their tag, and the interface facets are transferred to both
    for sub, tag in ((d.fluid, FLUID), (d.solid, SOLID)):
        tdim = d.mesh.topology.dim
        num_owned = sub.mesh.topology.index_map(tdim).size_local
        assert comm.allreduce(num_owned, op=MPI.SUM) == 64
        assert np.all(d.cell_tags.values[np.searchsorted(d.cell_tags.indices, sub.parent_cells)] == tag)
        assert comm.allreduce(sub.facet_tags.find(INTERFACE).size, op=MPI.SUM) > 0
    assert d.subdomain("solid") is d.solid
    with pytest.raises(ValueError):
        d.subdomain("interface")


def test_domain_needs_interface_facets():
    mesh, cell_tags, facet_tags = tagged_square(interface=False)
    with pytest.raises(ValueError, match="No interface facets"):
        FSIDomain.from_meshtags(mesh, cell_tags, facet_tags, fluid_tag=FLUID, solid_tag=SOLID, interface_tag=INTERFACE)


def test_check_markers():
    mesh, cell_tags, facet_tags = tagged_square()
    check_markers(cell_tags, facet_tags, MARKERS)
    with pytest.raises(ValueError, match="not physical markers"):
        check_markers(cell_tags, facet_tags, {k: v for k, v in MARKERS.items() if k != "wall"})


def test_fields_with_a_solid_pressure():
    d = domain()
    plain = FSIFields.create(d, ELEMENTS)
    assert plain.names == ["v", "p"]
    assert plain.pressure_blocks == [1]
    assert len(plain.checkpoint_submeshes) == 1  # the fluid, for p

    fields = FSIFields.create(d, ELEMENTS, IncompressibleMooneyRivlin(rho=1.0, c1=0.0, c2=1.0).unknowns)
    assert fields.names == ["v", "p", "p_S"]
    assert fields.pressure_blocks == [1, 2]
    assert fields.extra["p_S"].function_space.mesh is d.solid.mesh
    assert fields.P.mesh is d.fluid.mesh
    assert len(fields.checkpoint_submeshes) == 2
    assert [f.name for f in fields.checkpoint_fields] == ["u", "v", "p", "p_S"]
    assert fields.test("p_S") is fields.tests[2]


def old_displacement(x):
    """The displacement of the previous step, the same on both sides of the interface and 0 on the walls of
    the fluid and where the solid is clamped."""
    return np.stack([0.04 * x[0] * x[1] * (1 - x[0]) * (1 - x[1]), 0.0 * x[0]])


@pytest.fixture
def displacements():
    d = domain()
    fields = FSIFields.create(d, ELEMENTS)
    # u_s is clamped on the right wall
    right = d.solid.facet_tags.find(WALL)
    clamped = dolfinx.fem.Function(fields.U_s)
    clamp_facets = right[np.isclose(dolfinx.mesh.compute_midpoints(d.solid.mesh, 1, right)[:, 0], 1.0)]
    solid_bcs = [dolfinx.fem.dirichletbc(clamped, dolfinx.fem.locate_dofs_topological(fields.U_s, 1, clamp_facets))]
    update = DisplacementUpdate(d, fields, solid_bcs, THETA, DT, mesh_motion_type=harmonic_mesh_motion)
    fields.v_old.interpolate(lambda x: np.stack([0.3 * x[1] * (1 - x[0]), 0.2 * x[0] * (1 - x[0])]))
    fields.v.interpolate(lambda x: np.stack([np.sin(x[1]) * (1 - x[0]), 0.4 * x[0] * x[1] * (1 - x[0])]))
    fields.u_s_old.interpolate(old_displacement)
    fields.u_f_old.interpolate(old_displacement)
    yield d, fields, update
    update.destroy()


def test_displacement_update_sets_the_kinematic_relation(displacements):
    d, fields, update = displacements
    update.update()

    # u_s by the theta-scheme node by node, which is the interpolant of the relation of the fields
    def kinematic(space):
        f = dolfinx.fem.Function(space)
        f.interpolate(
            lambda x: np.stack(
                [
                    0.04 * x[0] * x[1] * (1 - x[0]) * (1 - x[1])
                    + DT * (THETA * np.sin(x[1]) + (1 - THETA) * 0.3 * x[1]) * (1 - x[0]),
                    DT * (THETA * 0.4 * x[0] * x[1] + (1 - THETA) * 0.2 * x[0]) * (1 - x[0]),
                ]
            )
        )
        return f

    np.testing.assert_allclose(fields.u_s.x.array, kinematic(fields.U_s).x.array, atol=1e-14)
    # u_f matches u_s at the interface nodes, and is 0 on the rest of the boundary of the fluid
    bs = 2
    interface_nodes = update.interface_u_f[::bs] // bs
    fluid_x = fields.U_f.tabulate_dof_coordinates()
    solid_x = fields.U_s.tabulate_dof_coordinates()
    u_f, u_s = fields.u_f.x.array.reshape(-1, bs), fields.u_s.x.array.reshape(-1, bs)
    # A rank may hold an interface node of the fluid without the solid cells around it, so only the nodes
    # it holds on both sides are compared; every interface node is compared on some rank.
    compared = 0
    for node in interface_nodes:
        match = np.flatnonzero(np.linalg.norm(solid_x - fluid_x[node], axis=1) < 1e-12)
        if match.size == 1:
            np.testing.assert_allclose(u_f[node], u_s[match[0]], rtol=0, atol=1e-15)
            compared += 1
    comm = d.mesh.comm
    assert comm.allreduce(compared, op=MPI.SUM) >= 17  # the 2 * 8 + 1 nodes of the interface, some twice
    walls = np.setdiff1d(update.u_f_bc_dofs, interface_nodes)
    np.testing.assert_array_equal(u_f[walls], 0.0)
    assert comm.allreduce(walls.size, op=MPI.SUM) > 0
    assert comm.allreduce(np.abs(u_f).max(initial=0.0), op=MPI.MAX) > 0


def test_displacement_extend_is_the_mesh_motion_and_leaves_the_state(displacements):
    d, fields, update = displacements
    update.update()
    u_f = fields.u_f.x.array.copy()
    boundary = update.u_f_bc_func.x.array.copy()
    scale = d.mesh.comm.allreduce(np.abs(u_f).max(initial=0.0), op=MPI.MAX)
    assert scale > 0

    # The extension of the current boundary values is u_f itself
    np.testing.assert_allclose(update.extend(boundary), u_f, rtol=0, atol=1e-12 * scale)
    # The mesh motion is linear
    np.testing.assert_allclose(update.extend(2.0 * boundary), 2.0 * u_f, rtol=0, atol=1e-12 * scale)
    # u_f and the boundary values are left as they were
    np.testing.assert_array_equal(fields.u_f.x.array, u_f)
    np.testing.assert_array_equal(update.u_f_bc_func.x.array, boundary)


def test_displacement_update_needs_the_same_element_for_u_and_v():
    d = domain()
    fields = FSIFields.create(d, ELEMENTS | {"U": ("P", 1, (2,))})
    with pytest.raises(ValueError, match="same element"):
        DisplacementUpdate(d, fields, [], THETA, DT, mesh_motion_type=harmonic_mesh_motion)


@pytest.mark.parametrize(
    "options",
    [
        {"velocity_split": "fluid_solid"},
        {"interface_ale_rows": ()},
        {"interface_ale_rows": ("momentum", "momentum")},
        {"interface_pressure_traction_jacobian": True, "interface_ale": True},
    ],
    ids=["velocity_split", "no_rows", "repeated_rows", "traction_with_interface_ale"],
)
def test_newton_options_reject_inconsistent_options(options):
    with pytest.raises(ValueError):
        NewtonOptions(**options)


def test_newton_options_defaults():
    options = NewtonOptions()
    assert options.gamma_reassemble == 0.05
    assert options.velocity_split is None
    NewtonOptions(velocity_split="solid_fluid", interface_ale=True, interface_ale_rows=("momentum",))
