import dolfinx
import dolfinx.fem.petsc
import numpy as np
import pytest

from xfsi_solver.component_benchmarks import balaban_blood_vessel as vessel


@pytest.fixture(scope="module")
def problem():
    problem = vessel.BloodVessel(vessel.Parameters(dt=0.3))
    yield problem
    problem.destroy()


def test_mesh_and_pulse():
    domain = vessel.create_domain()
    # The number of vertices in Table 6.4 of the thesis
    assert domain.mesh.topology.index_map(0).size_global == 1271
    assert len(domain.interface_facets) == 120
    x = np.array([0.0, 0.3, 0.35, 1.0])
    np.testing.assert_allclose(vessel.pulse(x, 0.5, 2.0)[:2], 2.0 * np.cos(0.1 * np.pi * (x[:2] - 0.125)))
    np.testing.assert_array_equal(vessel.pulse(x, 0.5, 2.0)[2:], 0.0)


def test_full_jacobian_is_the_derivative_of_the_residual(problem):
    problem.reset("full")
    problem.run(2)
    x = problem.problem.x
    dolfinx.fem.petsc.assign(problem.new, x)
    rng = np.random.default_rng(1)
    offsets = problem.offsets
    w, base = x.duplicate(), x.copy()
    for k in range(len(problem.new)):
        block = slice(offsets[k], offsets[k + 1])
        w.array[block] = rng.standard_normal(offsets[k + 1] - offsets[k]) * abs(x.array[block]).max()
    for function, bc in problem.conditions:
        w.array[offsets[problem.new.index(function)] + bc.dof_indices()[0]] = 0.0
    base.axpy(0.05, w)  # away from the solution

    def residual(h):
        y, b = base.copy(), x.duplicate()
        y.axpy(h, w)
        problem.solver.computeFunction(y, b)
        return b.array.copy()

    h = 1e-4
    difference = (residual(h) - residual(-h)) / (2 * h)
    residual(0.0)  # the state the Jacobian is assembled at
    product = x.duplicate()
    for jacobian, exact in (("full", True), ("interface_ale", False), ("j0", False), ("facet", False)):
        problem.assemble_jacobian(jacobian, problem._A)
        problem._A.mult(w, product)
        errors = [
            np.linalg.norm((difference - product.array)[i:j]) / np.linalg.norm(difference[i:j])
            for i, j in zip(offsets[:-1], offsets[1:], strict=True)
        ]
        assert (max(errors) < 1e-7) == exact, jacobian


def test_first_step_with_each_jacobian(problem):
    # At dt = 0.3 and the density ratio 4, the thesis has 18 iterations with its simplified Jacobian (Fig. 7.3).
    solutions = {}
    for jacobian, iterations in (("full", 2), ("interface_ale", 2), ("j0", 2), ("facet_scaled", 3), ("facet", 18)):
        problem.reset(jacobian)
        (step,) = problem.run(1)
        assert step.converged
        assert step.iterations == iterations, jacobian
        solutions[jacobian] = problem.new[5].x.array.copy()
    for solution in solutions.values():
        np.testing.assert_allclose(solution, solutions["full"], atol=1e-4 * abs(solutions["full"]).max())


def test_rejects_unknown_options():
    with pytest.raises(ValueError, match="jacobian"):
        vessel.BloodVessel(vessel.Parameters(), "picard")
    with pytest.raises(ValueError, match="mesh_ends"):
        vessel.BloodVessel(vessel.Parameters(mesh_ends="moving"))
