from pathlib import Path

import dolfinx
import dolfinx.fem.petsc
import numpy as np
import pytest
import ufl
from mpi4py import MPI
from petsc4py import PETSc
from restart_helpers import run_mpi_python

from xfsi_solver.mesh_motion import (
    NONLINEAR_EXACT_OPTIONS,
    NONLINEAR_ONE_STEP_OPTIONS,
    biharmonic_c0ip_mesh_motion,
    biharmonic_mixed_mesh_motion,
    default_mesh_motion_solver_options,
    harmonic_mesh_motion,
    stiffened_harmonic_mesh_motion,
)
from xfsi_solver.mesh_motion.nonlinear import cell_volume_ratio

MESH = "data/meshes/fsi2/mesh_sec_coarse.xdmf"
FLUID = 2  # cell tag of the fluid in the FSI mesh
ELEMENT = ("Lagrange", 2, (2,))

MESH_MOTIONS = {
    "harmonic": harmonic_mesh_motion,
    "biharmonic_mixed": biharmonic_mixed_mesh_motion,
    "biharmonic_c0ip": biharmonic_c0ip_mesh_motion,
}

# MUMPS LU on the whole system, against which the default component-wise solve is checked. The mixed
# system is indefinite, so MUMPS pivots; with its default threshold and workspace, the factorization
# runs out of workspace on 3 ranks.
WHOLE_SYSTEM_LU = {
    "ksp_type": "preonly",
    "pc_type": "lu",
    "pc_factor_mat_solver_type": "mumps",
    "mat_mumps_cntl_1": 1e-4,
    "mat_mumps_icntl_14": 100,
}

# The solves agree to round-off amplified by the condition number: the mixed form differs most, by
# 7e-11 of the largest displacement on this mesh. A wrong split of the components gives errors of the
# order of the displacement itself.
RTOL_TO_MAX = 1e-9


def _setup(comm=MPI.COMM_WORLD):
    """The displacement u on the fluid submesh of the FSI mesh, as in the solvers, and a Dirichlet
    condition on its whole boundary with the values of g."""
    with dolfinx.io.XDMFFile(comm, MESH, "r") as infile:
        mesh = infile.read_mesh()
        cell_tags = infile.read_meshtags(mesh, name="Cell tags")
    fluid_mesh, _, _, _ = dolfinx.mesh.create_submesh(mesh, 2, cell_tags.find(FLUID))
    fluid_mesh.topology.create_connectivity(1, 2)
    U = dolfinx.fem.functionspace(fluid_mesh, ELEMENT)
    u, g = dolfinx.fem.Function(U, name="u"), dolfinx.fem.Function(U)
    boundary_dofs = dolfinx.fem.locate_dofs_topological(U, 1, dolfinx.mesh.exterior_facet_indices(fluid_mesh.topology))
    return u, g, dolfinx.fem.dirichletbc(g, boundary_dofs)


def _bend(x):
    """A boundary displacement like that of the FSI2 flag: zero far from it, bending the fluid around it."""
    bump = np.exp(-((x[0] - 0.45) ** 2 + (x[1] - 0.2) ** 2) / 0.02)
    return np.vstack([0.01 * bump, 0.05 * bump * np.sin(4 * x[0])])


@pytest.mark.parametrize("kind", ["harmonic", "biharmonic_mixed", "biharmonic_c0ip"])
def test_reproduces_translation(kind):
    """A translation is harmonic and biharmonic, with a zero normal derivative, so every mesh motion
    reproduces it exactly, also in a second solve with new boundary values, with the factorization of
    the first."""
    u, g, bc = _setup()
    mesh_motion = MESH_MOTIONS[kind](u, [bc])
    for shift in ([0.1, -0.2], [-0.3, 0.05]):
        g.interpolate(lambda x, s=shift: np.vstack([np.full_like(x[0], s[0]), np.full_like(x[0], s[1])]))
        mesh_motion.solve()
        np.testing.assert_allclose(
            u.x.array.reshape(-1, 2), np.broadcast_to(shift, (u.x.array.size // 2, 2)), atol=1e-10
        )
    if kind == "biharmonic_mixed":
        z = mesh_motion.unknowns[0]
        np.testing.assert_allclose(z.x.array, 0.0, atol=1e-8)
    mesh_motion.destroy()


def test_harmonic_reproduces_affine_displacement():
    """An affine displacement is harmonic, but has a nonzero normal derivative, which the biharmonic
    mesh motions set to zero."""
    u, g, bc = _setup()
    g.interpolate(lambda x: np.vstack([0.1 * x[0] + 0.2 * x[1], -0.3 * x[0] + 0.05 * x[1]]))
    mesh_motion = harmonic_mesh_motion(u, [bc])
    mesh_motion.solve()
    np.testing.assert_allclose(u.x.array, g.x.array, atol=1e-10)
    mesh_motion.destroy()


def _solve_bend(kind, solver_options):
    u, g, bc = _setup()
    g.interpolate(_bend)
    mesh_motion = MESH_MOTIONS[kind](u, [bc], solver_options=solver_options)
    mesh_motion.solve()
    mesh_motion.destroy()
    return u


@pytest.mark.parametrize("kind", ["harmonic", "biharmonic_mixed", "biharmonic_c0ip"])
def test_default_solve_matches_whole_system_lu(kind):
    """The default solve, by components, gives the solution of MUMPS LU on the whole system."""
    u = _solve_bend(kind, None)
    u_lu = _solve_bend(kind, WHOLE_SYSTEM_LU)
    assert np.abs(u_lu.x.array).max() > 1e-3
    np.testing.assert_allclose(u.x.array, u_lu.x.array, rtol=0, atol=RTOL_TO_MAX * np.abs(u_lu.x.array).max())


@pytest.mark.parametrize("kind", ["harmonic", "biharmonic_mixed", "biharmonic_c0ip"])
def test_quadrature_cap_changes_the_solution_slightly(kind):
    """A cap of 2 is below the degree UFL estimates for every mesh motion on the curved P2 mesh, so it
    changes the solution, but only by integrating the forms inexactly: on this mesh by 7e-6
    (harmonic), 2.8e-3 (mixed) and 2.9e-5 (C0IP) of the largest displacement, so 1e-2 leaves a margin
    of more than 3. A translation is still reproduced exactly, with the residual and the Jacobian
    both capped."""
    u_exact = _solve_bend(kind, None)

    u, g, bc = _setup()
    g.interpolate(_bend)
    mesh_motion = MESH_MOTIONS[kind](u, [bc], max_quadrature_degree=2)
    mesh_motion.solve()
    difference = np.abs(u.x.array - u_exact.x.array).max()
    assert 0.0 < difference < 1e-2 * np.abs(u_exact.x.array).max()

    g.interpolate(lambda x: np.vstack([np.full_like(x[0], 0.1), np.full_like(x[0], -0.2)]))
    mesh_motion.solve()
    np.testing.assert_allclose(
        u.x.array.reshape(-1, 2), np.broadcast_to([0.1, -0.2], (u.x.array.size // 2, 2)), atol=1e-10
    )
    mesh_motion.destroy()


def _check_residual_matches_assembled(kind):
    """The residual computed by the product with the matrix of F equals that of dolfinx's
    assemble_residual, with the assembly of F, its lifting and the Dirichlet rows, at a random point.

    The residual blocks of the mixed form integrate their terms together, at the highest degree UFL
    estimates for any of them, and the Jacobian blocks each at its own, so on this curved mesh A x
    differs from the assembled F(x) by 5e-6 of its largest entry. The cap of 2, below every estimate,
    gives all integrals the same degree, as it does for the forms of the other mesh motions."""
    u, g, bc = _setup()
    g.interpolate(_bend)
    max_quadrature_degree = 2 if kind == "biharmonic_mixed" else None
    mesh_motion = MESH_MOTIONS[kind](u, [bc], max_quadrature_degree=max_quadrature_degree)
    problem = mesh_motion._problem
    x = problem.x.duplicate()
    x.setRandom()
    mesh_motion.solver.computeFunction(x, problem.b)
    b = problem.b.getArray().copy()

    b_assembled = problem.b.duplicate()
    unknowns = mesh_motion.unknowns if len(mesh_motion.unknowns) > 1 else mesh_motion.unknowns[0]
    blocks = problem.b.getAttr("_blocks")
    dolfinx.fem.petsc.assemble_residual(None, x, b_assembled, unknowns, problem.F, problem.J, [bc], _blocks=blocks)
    b_assembled = b_assembled.getArray()
    assert np.abs(b_assembled).max() > 1.0
    np.testing.assert_allclose(b, b_assembled, rtol=0, atol=1e-12 * np.abs(b_assembled).max())
    mesh_motion.destroy()


@pytest.mark.parametrize("kind", ["harmonic", "biharmonic_mixed", "biharmonic_c0ip"])
def test_residual_matches_assembled_residual(kind):
    _check_residual_matches_assembled(kind)


_MPI_SCRIPT = """
import sys
sys.path.insert(0, {tests!r})
import numpy as np
from test_mesh_motion import RTOL_TO_MAX, WHOLE_SYSTEM_LU, _check_residual_matches_assembled, _solve_bend
for kind in ["harmonic", "biharmonic_mixed", "biharmonic_c0ip"]:
    u = _solve_bend(kind, None)
    u_lu = _solve_bend(kind, WHOLE_SYSTEM_LU)
    np.testing.assert_allclose(u.x.array, u_lu.x.array, rtol=0, atol=RTOL_TO_MAX * np.abs(u_lu.x.array).max())
    _check_residual_matches_assembled(kind)
"""


def test_default_solve_matches_whole_system_lu_on_3_ranks():
    """IdenticalInterleavedBlocksPC splits the rows of each rank into the components, also for the
    block matrix [z | u] of the mixed form, and the residual by the product with the matrix of F equals
    the assembled one also across ranks."""
    run_mpi_python(_MPI_SCRIPT.format(tests=str(Path(__file__).parent)), 3, timeout=300)


def test_failed_solve_raises():
    u, g, bc = _setup()
    g.interpolate(_bend)
    options = {"ksp_type": "cg", "pc_type": "none", "ksp_max_it": 1}
    mesh_motion = harmonic_mesh_motion(u, [bc], solver_options=options)
    with pytest.raises(RuntimeError, match="mesh_motion_ failed: SNES reason -3, KSP reason -3"):
        mesh_motion.solve()
    mesh_motion.destroy()


def test_solver_options_replace_those_of_an_earlier_problem():
    """The options are kept in the options database for the PCs set up in the first solve; those of
    an earlier problem with the same prefix are removed first, so they cannot reach these PCs."""
    u, _, bc = _setup()
    harmonic_mesh_motion(u, [bc], solver_options=WHOLE_SYSTEM_LU).destroy()
    harmonic_mesh_motion(u, [bc]).destroy()
    kept = {key for key in PETSc.Options().getAll() if key.startswith("mesh_motion_")}
    default = {f"mesh_motion_{key}" for key in default_mesh_motion_solver_options(2)}
    earlier_only = {f"mesh_motion_{key}" for key in WHOLE_SYSTEM_LU} - default
    assert default <= kept
    assert not kept & earlier_only


# The stiffened harmonic mesh motion, -div(J^(-alpha) grad u) = 0


def _stiffened(solver_options, alpha=1.0, log_path=None, scale=1.0, beta=0.0, jacobian_every=None):
    u, g, bc = _setup()
    g.interpolate(lambda x: scale * _bend(x))
    mesh_motion = stiffened_harmonic_mesh_motion(
        u, [bc], solver_options=solver_options, alpha=alpha, beta=beta, log_path=log_path, jacobian_every=jacobian_every
    )
    return u, mesh_motion


def test_stiffened_harmonic_without_stiffening_is_harmonic():
    """With alpha = 0 the stiffened harmonic mesh motion is the harmonic one, solved in one Newton step."""
    u_harmonic = _solve_bend("harmonic", None)
    u, mesh_motion = _stiffened(NONLINEAR_ONE_STEP_OPTIONS, alpha=0.0)
    mesh_motion.solve()
    mesh_motion.destroy()
    np.testing.assert_allclose(
        u.x.array, u_harmonic.x.array, rtol=0, atol=RTOL_TO_MAX * np.abs(u_harmonic.x.array).max()
    )


def test_stiffened_harmonic_reproduces_translation():
    """A translation has J = 1 and zero gradient, so it solves the stiffened problem too."""
    u, g, bc = _setup()
    g.interpolate(lambda x: np.vstack([np.full_like(x[0], 0.1), np.full_like(x[0], -0.2)]))
    mesh_motion = stiffened_harmonic_mesh_motion(u, [bc])
    mesh_motion.solve()
    np.testing.assert_allclose(
        u.x.array.reshape(-1, 2), np.broadcast_to([0.1, -0.2], (u.x.array.size // 2, 2)), atol=1e-10
    )
    mesh_motion.destroy()


def test_stiffened_harmonic_exact_solve_and_one_step(tmp_path):
    """The exact solve, by Newton's method, converges quadratically and differs from the harmonic solution,
    since the bend compresses some cells to half their area. Repeated single steps (ksponly) are Newton's
    method one step at a time: the first leaves a residual, a few more reach the exact solution. Every solve is
    logged."""
    scale = 1.0  # the harmonic J goes down to 0.53, so the stiffening changes u by 3%
    u_exact, exact = _stiffened(NONLINEAR_EXACT_OPTIONS, scale=scale, log_path=tmp_path / "exact.txt")
    exact.solve()
    assert 2 <= exact.solver.getIterationNumber() <= 8
    assert exact.residual_norm() < 1e-10
    exact.destroy()

    u_harmonic, harmonic = _stiffened(NONLINEAR_ONE_STEP_OPTIONS, alpha=0.0, scale=scale)
    harmonic.solve()
    harmonic.destroy()
    size = np.abs(u_exact.x.array).max()
    assert np.abs(u_exact.x.array - u_harmonic.x.array).max() > 1e-4 * size

    u, one_step = _stiffened(NONLINEAR_ONE_STEP_OPTIONS, scale=scale, log_path=tmp_path / "one_step.txt")
    one_step.start_step(0.5)
    residuals = []
    for _ in range(6):
        one_step.solve()
        residuals.append(one_step.residual_norm())
    one_step.destroy()
    assert residuals[0] > 1e-8
    assert residuals[-1] < 1e-10
    np.testing.assert_allclose(u.x.array, u_exact.x.array, rtol=0, atol=1e-10 * size)

    if MPI.COMM_WORLD.rank == 0:
        rows = np.genfromtxt(tmp_path / "one_step.txt", names=True, delimiter="\t", ndmin=1)
        assert len(rows) == 6
        np.testing.assert_array_equal(rows["call"], np.arange(6))
        np.testing.assert_array_equal(rows["t"], 0.5)
        np.testing.assert_array_equal(rows["iterations"], 1)
        np.testing.assert_allclose(rows["residual_after"], residuals, rtol=1e-6)
        np.testing.assert_allclose(rows["residual_before"][1:], residuals[:-1], rtol=1e-6)
        exact_rows = np.genfromtxt(tmp_path / "exact.txt", names=True, delimiter="\t", ndmin=1)
        assert exact_rows["residual_after"][0] < 1e-10


def test_stiffened_harmonic_cell_volume_stiffening():
    """The cell-volume factor is 1 on the largest cell and a translation still solves the problem. It makes
    the small cells, near the flag, stiffer, so they are compressed less: the smallest J rises."""
    u, g, bc = _setup()
    ratio = cell_volume_ratio(u.function_space.mesh)
    num_owned = ratio.function_space.dofmap.index_map.size_local
    assert MPI.COMM_WORLD.allreduce(ratio.x.array[:num_owned].max(), op=MPI.MAX) == pytest.approx(1.0)
    assert np.all(ratio.x.array > 0)

    g.interpolate(lambda x: np.vstack([np.full_like(x[0], 0.1), np.full_like(x[0], -0.2)]))
    mesh_motion = stiffened_harmonic_mesh_motion(u, [bc], beta=1.0)
    mesh_motion.solve()
    np.testing.assert_allclose(
        u.x.array.reshape(-1, 2), np.broadcast_to([0.1, -0.2], (u.x.array.size // 2, 2)), atol=1e-10
    )
    mesh_motion.destroy()

    def smallest_J(beta):
        u, mesh_motion = _stiffened(NONLINEAR_EXACT_OPTIONS, beta=beta)
        mesh_motion.solve()
        assert mesh_motion.residual_norm() < 1e-10
        mesh_motion.destroy()
        Q = dolfinx.fem.functionspace(u.function_space.mesh, ("DG", 2))
        J = dolfinx.fem.Function(Q)
        J.interpolate(dolfinx.fem.Expression(ufl.det(ufl.Identity(2) + ufl.grad(u)), Q.element.interpolation_points))
        return MPI.COMM_WORLD.allreduce(J.x.array.min(), op=MPI.MIN)

    assert smallest_J(1.0) > smallest_J(0.0)


def test_stiffened_harmonic_jacobian_reuse():
    """With jacobian_every, the Jacobian is assembled only in the first solve of a step that refreshes it, and
    the later solves are chord steps. The first solve is the Newton step, and a chord step leaves a larger
    residual than the Newton step from the same point. A Jacobian from rest diverges on this bend, but with
    one refreshed every step of three solves the iteration reaches the exact solution."""
    with pytest.raises(ValueError):
        _stiffened(NONLINEAR_ONE_STEP_OPTIONS, jacobian_every=0)

    u_newton, newton = _stiffened(NONLINEAR_ONE_STEP_OPTIONS)
    newton.solve()
    after_one = u_newton.x.array.copy()
    newton.solve()
    newton_residual = newton.residual_norm()
    newton.destroy()

    u, chord = _stiffened(NONLINEAR_ONE_STEP_OPTIONS, jacobian_every=1)
    chord.start_step(0.0)
    chord.solve()
    np.testing.assert_allclose(u.x.array, after_one, rtol=0, atol=1e-14)
    chord.solve()
    assert chord.residual_norm() > 2 * newton_residual
    assert chord.jacobian_assemblies == 1

    residuals = []
    for step in range(1, 7):
        chord.start_step(float(step))
        for _ in range(3):
            chord.solve()
        residuals.append(chord.residual_norm())
    assert chord.jacobian_assemblies == 7
    assert residuals[-1] < 1e-10
    chord.destroy()

    u, every_other = _stiffened(NONLINEAR_ONE_STEP_OPTIONS, jacobian_every=2)
    for step in range(4):
        every_other.start_step(float(step))
        every_other.solve()
    assert every_other.jacobian_assemblies == 2
    every_other.destroy()
