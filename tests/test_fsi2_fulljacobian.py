import numpy as np
from newton_log_helpers import check_solver_newton_log
from restart_helpers import check_restart_reproduces_continuous_run, check_start_from_initial_state

from xfsi_solver.petsc_options.fsi2d import DEFAULT_DIRECT_SOLVER_OPTIONS
from xfsi_solver.solvers import fsi2_simplified
from xfsi_solver.solvers.fsi2_fulljacobian import DEFAULT_SOLVER_OPTIONS, solve

# u, v and p are checkpointed on the full mesh, p from the fluid submesh; z is not checkpointed.
ELEMENTS = {"u": ("Lagrange", 2, (2,)), "v": ("Lagrange", 2, (2,)), "p": ("Lagrange", 1)}

MESH = "data/meshes/fsi2/mesh_sec_coarse.xdmf"

# Converge Newton far below the default tolerance, so that runs that take different paths to the same state
# agree to many digits: restarts, which start z again from zero, and the two solvers.
CONVERGED = {"snes_atol": 1e-11}


def test_fsi2_fulljacobian_solve(output_dirs):
    dt_val = 0.0025
    qoi_path = output_dirs["qoi"] / "fsi2_fulljacobian.txt"
    newton_log_path = output_dirs["qoi"] / "fsi2_fulljacobian_newton.txt"
    stats = solve(
        mesh_path=MESH,
        # Run enough steps to write the output at two times
        T=6 * dt_val,
        dt_val=dt_val,
        output_path=str(output_dirs["pv"] / "fsi2_fulljacobian.vtkhdf"),
        qoi_path=str(qoi_path),
        output_every=4,
        newton_log_path=str(newton_log_path),
    )

    assert (output_dirs["pv"] / "fsi2_fulljacobian.vtkhdf").exists()
    assert stats["num_steps"] == 6
    # The full Jacobian is assembled in every Newton iteration.
    assert stats["num_assemblies"] == stats["num_newton_iterations"] == sum(stats["iterations_per_step"])
    check_solver_newton_log(newton_log_path, qoi_path, ["u", "v", "p", "z"], always_assembled=True)


def test_fsi2_fulljacobian_agrees_with_fsi2_simplified(output_dirs):
    """Both solvers solve the same discrete problem, so the converged QoIs agree, from rest and from each other's
    checkpoints, in either order."""
    dt_val = 0.0025

    def run(module_solve, name, T, solver_options, **kwargs):
        module_solve(
            mesh_path=MESH,
            T=T,
            dt_val=dt_val,
            output_path=str(output_dirs["pv"] / f"{name}.vtkhdf"),
            qoi_path=str(output_dirs["qoi"] / f"{name}.txt"),
            checkpoint_dir=output_dirs["qoi"] / f"{name}_checkpoints",
            checkpoint_every=4,
            max_quadrature_degree=5,
            solver_options=solver_options | CONVERGED,
            **kwargs,
        )
        return np.loadtxt(output_dirs["qoi"] / f"{name}.txt", ndmin=2)[:, :5]

    simplified_options = DEFAULT_DIRECT_SOLVER_OPTIONS
    full = run(solve, "full", 4 * dt_val, DEFAULT_SOLVER_OPTIONS)
    simplified = run(fsi2_simplified.solve, "simplified", 4 * dt_val, simplified_options, gamma_reassemble=None)
    full_from_simplified = run(
        solve,
        "full_from_simplified",
        8 * dt_val,
        DEFAULT_SOLVER_OPTIONS,
        initial_state_dir=output_dirs["qoi"] / "simplified_checkpoints",
    )
    simplified_from_full = run(
        fsi2_simplified.solve,
        "simplified_from_full",
        8 * dt_val,
        simplified_options,
        gamma_reassemble=None,
        initial_state_dir=output_dirs["qoi"] / "full_checkpoints",
    )

    for rows, reference in ((full, simplified), (full_from_simplified, simplified_from_full)):
        assert rows.shape == reference.shape
        # Each column to 1e-6 of its largest value: the QoI files hold 7 digits.
        for column, name in enumerate(["t", "drag", "lift", "A_x", "A_y"]):
            values = reference[:, column]
            np.testing.assert_allclose(
                rows[:, column], values, rtol=0, atol=1e-6 * np.max(np.abs(values)), err_msg=name
            )


def test_fsi2_fulljacobian_restart(output_dirs, tmp_path):
    check_restart_reproduces_continuous_run(
        solve,
        MESH,
        ELEMENTS,
        output_dirs,
        tmp_path,
        rtol=1e-6,
        qoi_rtol=1e-6,
        solve_kwargs={"solver_options": DEFAULT_SOLVER_OPTIONS | CONVERGED},
    )


def test_fsi2_fulljacobian_start_from_initial_state(output_dirs, tmp_path):
    check_start_from_initial_state(
        solve,
        MESH,
        ELEMENTS,
        output_dirs,
        tmp_path,
        rtol=1e-6,
        qoi_rtol=1e-6,
        solve_kwargs={"solver_options": DEFAULT_SOLVER_OPTIONS | CONVERGED},
        start_row_new_columns=("drag", "lift"),
    )
