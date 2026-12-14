import dolfinx
import numpy as np
import pytest

from xfsi_solver.benchmarks import wall_flap
from xfsi_solver.petsc_options.fsi2d import DEFAULT_DIRECT_SOLVER_OPTIONS
from xfsi_solver.scripts.create_mesh_wall_flap import create_mesh
from xfsi_solver.solvers.wall_flap_simplified import solve
from xfsi_solver.tools.qoi import DET_F_QOI_HEADER, find_point_dof

NUM_COLUMNS = len(DET_F_QOI_HEADER.split("\t"))


@pytest.fixture(scope="module")
def coarse_mesh(tmp_path_factory):
    """The coarse mesh, 44 x 2 cells in the tail, made here so that the tests do not depend on data/."""
    return create_mesh(coarse=True, path=tmp_path_factory.mktemp("mesh") / "mesh_quad_coarse.xdmf")


def test_mesh_has_quads_and_the_markers(coarse_mesh):
    domain = wall_flap.read_domain(coarse_mesh)
    assert domain.mesh.topology.cell_type == dolfinx.mesh.CellType.quadrilateral
    comm = domain.mesh.comm
    num_solid = comm.allreduce(len(domain.cell_tags.find(wall_flap.PHYSICAL_MARKERS["solid"])))
    assert num_solid == 44 * 2
    x = domain.mesh.geometry.x
    for name, check in {
        "inflow": lambda p: np.isclose(p[:, 0], -5.5),
        "outflow": lambda p: np.isclose(p[:, 0], 12.0),
        "slip_wall": lambda p: np.isclose(np.abs(p[:, 1]), 6.0),
        "solid_obstacle_interface": lambda p: np.isclose(p[:, 0], 0.0),
    }.items():
        facets = domain.facet_tags.find(wall_flap.PHYSICAL_MARKERS[name])
        assert comm.allreduce(len(facets)) > 0
        vertices = dolfinx.mesh.entities_to_geometry(domain.mesh, domain.mesh.topology.dim - 1, facets)
        assert np.all(check(x[vertices.ravel()]))
    # The tip point of the displacement QoI is a node of the solid
    V_s = dolfinx.fem.functionspace(domain.solid.mesh, ("Lagrange", 2, (2,)))
    find_point_dof(V_s, wall_flap.TIP_POINT)


def test_uniform_inflow_ramp():
    x = np.zeros((3, 2))
    inflow = wall_flap.UniformInflow(51.3, t_ramp=0.1)
    inflow.t = 0.05
    np.testing.assert_allclose(inflow(x)[0], 0.5 * 51.3)
    inflow.t = 0.2
    np.testing.assert_allclose(inflow(x), [[51.3, 51.3], [0.0, 0.0]])


def test_wall_flap_simplified_solve(coarse_mesh, output_dirs):
    """A few steps with the interface ALE terms, which accept the slip walls' condition on v_y alone."""
    dt_val = 0.001
    qoi_path = output_dirs["qoi"] / "wall_flap.txt"
    solve(
        mesh_path=coarse_mesh,
        T=5 * dt_val,
        dt_val=dt_val,
        output_path=str(output_dirs["pv"] / "wall_flap.vtkhdf"),
        qoi_path=str(qoi_path),
        solver_options=DEFAULT_DIRECT_SOLVER_OPTIONS | {"snes_atol": 1.0e-10},
        interface_ale=True,
    )
    rows = np.loadtxt(qoi_path, ndmin=2)
    assert rows.shape == (6, NUM_COLUMNS)
    # The inflow is ramped up, so the drag on the head and the tail grows, and the tail moves.
    assert np.all(np.diff(rows[:, 1]) > 0.0)
    assert np.all(np.abs(rows[1:, 3]) > 0.0)
    np.testing.assert_allclose(rows[:, 5:9], 1.0, atol=1e-4)


def test_full_newton_solves_the_same_problem(coarse_mesh, tmp_path):
    """The exact Jacobian changes Newton's path, not the solution: the QoIs agree with those of interface ALE."""
    from xfsi_solver.scripts.wall_flap_full_newton import run_mode

    rows = {}
    for mode in ("full", "interface_ale", "J_0"):
        qoi_path = tmp_path / f"{mode}.txt"
        stats = run_mode(
            mode,
            snes_rtol=1e-10,
            snes_atol=1e-13,
            mesh_path=coarse_mesh,
            T=3 * 0.001,
            dt_val=0.001,
            output_path=str(tmp_path / f"{mode}.vtkhdf"),
            qoi_path=str(qoi_path),
            snes_converged_reason_on=False,
        )
        # The Jacobian is assembled at every iteration
        assert stats["num_assemblies"] == stats["num_newton_iterations"]
        rows[mode] = np.loadtxt(qoi_path, ndmin=2)
    np.testing.assert_allclose(rows["full"], rows["interface_ale"], rtol=1e-6, atol=1e-12)
    np.testing.assert_allclose(rows["J_0"], rows["interface_ale"], rtol=1e-6, atol=1e-12)


def test_partitioned_split_converges_to_the_monolithic_solution(coarse_mesh, tmp_path):
    """Iterated to the Newton tolerance, the partitioned (fieldsplit) sweeps reach the monolithic solution, in
    more iterations than LU of J_0; one sweep per step (loosely coupled) does not, but stays close."""
    from xfsi_solver.scripts.wall_flap_full_newton import run_mode

    rows, iterations = {}, {}
    for mode in ("J_0", "partitioned_multiplicative", "partitioned_additive", "partitioned_loose"):
        qoi_path = tmp_path / f"{mode}.txt"
        stats = run_mode(
            mode,
            snes_rtol=1e-10,
            snes_atol=1e-13,
            snes_max_it=100,
            mesh_path=coarse_mesh,
            T=3 * 0.001,
            dt_val=0.001,
            output_path=str(tmp_path / f"{mode}.vtkhdf"),
            qoi_path=str(qoi_path),
            snes_converged_reason_on=False,
        )
        rows[mode] = np.loadtxt(qoi_path, ndmin=2)
        iterations[mode] = stats["num_newton_iterations"]
    for mode in ("partitioned_multiplicative", "partitioned_additive"):
        np.testing.assert_allclose(rows[mode], rows["J_0"], rtol=1e-6, atol=1e-8)
    assert iterations["J_0"] < iterations["partitioned_multiplicative"] < iterations["partitioned_additive"]
    assert iterations["partitioned_loose"] == 3
    np.testing.assert_allclose(rows["partitioned_loose"][:, 1], rows["J_0"][:, 1], rtol=1e-3)


@pytest.mark.parametrize("acceleration", ["aitken", "anderson"])
def test_accelerated_partitioned_sweeps(coarse_mesh, tmp_path, acceleration):
    """Accelerated, the multiplicative sweeps reach the same solution in no more iterations."""
    from xfsi_solver.scripts.wall_flap_full_newton import run_mode

    rows, iterations = {}, {}
    for accel in (None, acceleration):
        qoi_path = tmp_path / f"{accel}.txt"
        stats = run_mode(
            "partitioned_multiplicative",
            snes_rtol=1e-10,
            snes_atol=1e-13,
            snes_max_it=100,
            acceleration=accel,
            mesh_path=coarse_mesh,
            T=3 * 0.001,
            dt_val=0.001,
            output_path=str(tmp_path / f"{accel}.vtkhdf"),
            qoi_path=str(qoi_path),
            snes_converged_reason_on=False,
        )
        rows[accel] = np.loadtxt(qoi_path, ndmin=2)
        iterations[accel] = stats["num_newton_iterations"]
    np.testing.assert_allclose(rows[acceleration], rows[None], rtol=1e-6, atol=1e-8)
    assert iterations[acceleration] <= iterations[None]


def _newton_residuals(mode, coarse_mesh, tmp_path, label, **kwargs):
    from xfsi_solver.scripts.wall_flap_full_newton import run_mode

    log_path = tmp_path / f"{label}_newton.txt"
    run_mode(
        mode,
        snes_rtol=1e-10,
        snes_atol=1e-13,
        snes_max_it=100,
        mesh_path=coarse_mesh,
        T=3 * 0.001,
        dt_val=0.001,
        output_path=str(tmp_path / f"{label}.vtkhdf"),
        qoi_path=str(tmp_path / f"{label}.txt"),
        newton_log_path=str(log_path),
        snes_converged_reason_on=False,
        **kwargs,
    )
    return np.loadtxt(log_path)[:, 4]


@pytest.mark.parametrize(
    ("full_jacobian", "mode"),
    [
        ({}, "full"),
        ({"interface_ale": False, "mesh_ale": False}, "J_0"),
        (
            {
                "pc": "multiplicative",
                "splits": (("v_f", "p"), ("w",), ("v_s",)),
                "mesh_ale": False,
                "interface_ale": False,
            },
            "partitioned_multiplicative",
        ),
    ],
)
def test_full_jacobian_reproduces_the_other_jacobians(coarse_mesh, tmp_path, full_jacobian, mode):
    """The assembled full Jacobian, by LU, takes the Newton steps of the matrix-free exact Jacobian, and those of
    J_0 without the ALE terms; split fluid first, those of the partitioned sweep on J_0."""
    full = _newton_residuals("full_jacobian", coarse_mesh, tmp_path, "fj", full_jacobian=full_jacobian)
    other = _newton_residuals(mode, coarse_mesh, tmp_path, mode)
    assert full.shape == other.shape
    # The residuals agree down to round-off, about 1e-13 at the end of each step
    np.testing.assert_allclose(full, other, rtol=1e-4, atol=1e-12)


def test_full_jacobian_lags_the_mesh_motion_block(coarse_mesh, tmp_path):
    """The mesh motion block of the solid-first sweep is constant: factorized once, it gives the same steps with
    fewer factorizations."""
    from petsc4py import PETSc

    PETSc.Log.begin()
    factorizations = PETSc.Log.Event("MatLUFactorNum")
    residuals, counts = {}, {}
    for lag in ((), ("w",)):
        before = factorizations.getPerfInfo()["count"]
        options = {"pc": "multiplicative", "lag": lag}
        residuals[lag] = _newton_residuals(
            "full_jacobian", coarse_mesh, tmp_path, f"lag{len(lag)}", full_jacobian=options
        )
        counts[lag] = factorizations.getPerfInfo()["count"] - before
    np.testing.assert_allclose(residuals[("w",)], residuals[()], rtol=1e-10, atol=1e-14)
    # One factorization fewer per Newton iteration after the first, of the three splits
    iterations = residuals[()].size - 3  # the rows at it = 0 take no step
    assert counts[()] - counts[("w",)] == iterations - 1
