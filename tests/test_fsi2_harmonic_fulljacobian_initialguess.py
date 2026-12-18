import numpy as np
import pytest
from newton_log_helpers import check_solver_newton_log
from petsc4py import PETSc
from restart_helpers import check_restart_reproduces_continuous_run, check_start_from_initial_state

from xfsi_solver.solvers import fsi2_harmonic_fulljacobian
from xfsi_solver.solvers.fsi2_harmonic_fulljacobian_initialguess import NEST_GROUPS, solve
from xfsi_solver.tools.condensation import (
    J_0_jacobian_hook,
    check_condensation,
    condense_schur,
    condense_solid_exact,
    condense_solid_in_layout,
    condense_u_s,
    count_nonzeros,
    drop_ale_derivatives,
    drop_small_entries,
    interface_ale_jacobian_hook,
    nodal_kinematic_rows,
    use_schur_solve,
    zero_entries,
)
from xfsi_solver.tools.matrix_nest import NestView
from xfsi_solver.tools.newton_log import read_newton_log

MESH = "data/meshes/fsi2/mesh_sec_coarse.xdmf"

# p lives on the fluid submesh but is checkpointed on the full mesh
ELEMENTS = {"u": ("Lagrange", 2, (2,)), "v": ("Lagrange", 2, (2,)), "p": ("Lagrange", 1)}


def run(output_dirs, name, num_steps, solve_function=solve, **kwargs):
    """The QoIs of ``num_steps`` steps from rest on the coarse mesh, and the Newton log if kept."""
    dt_val = 0.0025
    if solve_function is solve:
        kwargs.setdefault("newton_log_path", str(output_dirs["qoi"] / f"{name}_newton.txt"))
    solve_function(
        mesh_path=MESH,
        T=num_steps * dt_val,
        dt_val=dt_val,
        output_path=str(output_dirs["pv"] / f"{name}.bp"),
        output_path_p=str(output_dirs["pv"] / f"{name}_p.bp"),
        qoi_path=str(output_dirs["qoi"] / f"{name}.txt"),
        **kwargs,
    )
    qoi = np.loadtxt(output_dirs["qoi"] / f"{name}.txt", ndmin=2)
    log_path = output_dirs["qoi"] / f"{name}_newton.txt"
    return qoi, read_newton_log(log_path) if log_path.exists() else None


@pytest.mark.parametrize("condense_solid", [False, True], ids=["full", "condensed"])
def test_fsi2_harmonic_fulljacobian_initialguess_solve(output_dirs, condense_solid):
    name = "fsi2_harmonic_fulljacobian_initialguess"
    run(output_dirs, name, 6, vtx_save_every=4, condense_solid=condense_solid)
    assert (output_dirs["pv"] / f"{name}.bp").exists()
    check_solver_newton_log(
        output_dirs["qoi"] / f"{name}_newton.txt",
        output_dirs["qoi"] / f"{name}.txt",
        ["u", "v", "p"],
        always_assembled=True,
    )


def test_fsi2_harmonic_fulljacobian_initialguess_without_options_is_fulljacobian(output_dirs):
    # The same Newton steps, but the momentum rows are multiplied by dt here, so Newton stops earlier
    # and the QoIs agree to the Newton tolerance only: on this mesh to 5e-6 of the largest value of a
    # column.
    qoi, _ = run(output_dirs, "full", 3, solve_function=fsi2_harmonic_fulljacobian.solve)
    qoi_off, _ = run(output_dirs, "off", 3, predict_displacements=False)
    for column in range(1, qoi.shape[1]):
        np.testing.assert_allclose(qoi_off[:, column], qoi[:, column], rtol=0, atol=1e-5 * np.abs(qoi[:, column]).max())


def test_fsi2_harmonic_fulljacobian_initialguess_options_converge_to_the_same_state(output_dirs):
    # The prediction only changes the initial guess, and the condensation only the solid
    # displacement in the solid stress, which the linear kinematic relation equals from the first
    # Newton step on. So all runs agree within the Newton tolerance, on this mesh to 4e-6 of the
    # largest value of a column.
    qoi, log = run(output_dirs, "previous", 4, predict_displacements=False)
    variants = [
        ("predicted", {}),
        ("condensed", {"condense_solid": True}),
    ]
    for name, kwargs in variants:
        qoi_other, log_other = run(output_dirs, name, 4, **kwargs)
        for column in range(1, qoi.shape[1]):
            np.testing.assert_allclose(
                qoi_other[:, column], qoi[:, column], rtol=0, atol=1e-5 * np.abs(qoi[:, column]).max()
            )
        assert len(log_other) <= len(log)


@pytest.mark.parametrize("condense_solid", [False, True], ids=["full", "condensed"])
def test_fsi2_harmonic_fulljacobian_initialguess_nest_condensations(output_dirs, condense_solid):
    errors = []

    def callback(snes, nest_view):
        assert nest_view.names == list(NEST_GROUPS)
        J = snes.getJacobian()[0]
        x = J.createVecRight()
        x.setRandom()
        expected, result = J.createVecLeft(), J.createVecLeft()
        J.mult(x, expected)
        nest_view.nest.mult(x, result)
        assert np.allclose(result.array, expected.array, rtol=1e-12, atol=1e-12 * expected.norm())

        # The solid stress is the only coupling of v to u_s, and the condensation moves it to (v, v).
        assert (nest_view.block("v", "u_s") is None) == condense_solid
        sizes = {name: index_set.getSize() for name, index_set in zip(NEST_GROUPS, nest_view.index_sets, strict=True)}
        assert sum(sizes.values()) == J.getSize()[0] and min(sizes.values()) > 0

        S, _, made = condense_u_s(nest_view)
        schur_error = check_condensation(nest_view, ["u_s"], S)
        for obj in (S, *made):
            obj.destroy()
        S, _, made, relation_error = condense_solid_exact(nest_view)
        exact_error = check_condensation(nest_view, ["u_s", "u_int"], S)
        for obj in (S, *made):
            obj.destroy()
        # The mesh displacement, u_int and u_f, exactly and with the diagonal of J[E, E] as its
        # inverse, which is only an approximation, but keeps S sparse.
        mesh_errors, mesh_nonzeros = {}, {}
        for inverse in ("exact", "diagonal"):
            S, S_blocks, made = condense_schur(nest_view, ["u_int", "u_f"], inverse)
            mesh_errors[inverse] = check_condensation(nest_view, ["u_int", "u_f"], S)
            mesh_nonzeros[inverse] = count_nonzeros(S_blocks)
            for obj in (S, *made):
                obj.destroy()
        errors.append((schur_error, exact_error, relation_error, mesh_errors, mesh_nonzeros))

    run(output_dirs, "nest", 2, condense_solid=condense_solid, jacobian_callback=callback)
    assert len(errors) > 0
    for schur_error, exact_error, relation_error, mesh_errors, mesh_nonzeros in errors:
        assert schur_error < 1e-12
        assert exact_error < 1e-9
        assert relation_error < 1e-14
        assert mesh_errors["exact"] < 1e-12
        # On this mesh 7e-3 (with condense_solid) and 4e-2 (without) from the exact Schur complement.
        assert 1e-4 < mesh_errors["diagonal"] < 0.1
        assert mesh_nonzeros["diagonal"] <= mesh_nonzeros["exact"]


def test_fsi2_harmonic_fulljacobian_initialguess_J_0_converges_to_the_same_state(output_dirs):
    # Dropping the ALE derivatives of (v, p) only changes the Jacobian, so with the solid condensed in
    # UFL, Newton converges, more slowly, to the same state as with the full Jacobian. The (v, p)
    # block is then the Jacobian of fsi2_simplified, and the displacement rows only follow it.
    dropped = []

    def J_0(snes, nest_view):
        dropped.append(drop_ale_derivatives(nest_view))
        for row in ["v", "p"]:
            for col in ["u_s", "u_int", "u_f"]:
                block = nest_view.block(row, col)
                assert block is None or block.norm() == 0.0
        assert nest_view.block("v", "v").norm() > 0.0

    qoi, log = run(output_dirs, "full", 4, condense_solid=True)
    qoi_J_0, log_J_0 = run(output_dirs, "J_0", 4, condense_solid=True, jacobian_callback=J_0)
    for column in range(1, qoi.shape[1]):
        np.testing.assert_allclose(qoi_J_0[:, column], qoi[:, column], rtol=0, atol=1e-5 * np.abs(qoi[:, column]).max())
    # From rest the fluid ALE derivatives are small but not zero, so J_0 needs at least as many iterations.
    assert len(dropped) == np.sum(log_J_0["it"] > 0) and max(dropped) > 0.0
    assert len(log_J_0) >= len(log)


def test_fsi2_harmonic_fulljacobian_initialguess_interface_ale_converges_to_the_same_state(output_dirs):
    # Dropping only (v, p) x u_f keeps the ALE derivatives with respect to the interface displacement,
    # so Newton converges to the same state as with the full Jacobian, and no slower than with J_0.
    dropped, kept = [], []

    def interface_ale(snes, nest_view):
        dropped.append(drop_ale_derivatives(nest_view, ("u_f",)))
        for row in ["v", "p"]:
            block = nest_view.block(row, "u_f")
            assert block is None or block.norm() == 0.0
        # Zero at rest, where v, p and the displacement are all zero.
        kept.append(nest_view.block("v", "u_int").norm())

    qoi, _ = run(output_dirs, "full", 4, condense_solid=True)
    _, log_J_0 = run(
        output_dirs, "J_0", 4, condense_solid=True, jacobian_callback=lambda snes, nv: drop_ale_derivatives(nv)
    )
    qoi_interface, log = run(output_dirs, "interface", 4, condense_solid=True, jacobian_callback=interface_ale)
    for column in range(1, qoi.shape[1]):
        np.testing.assert_allclose(
            qoi_interface[:, column], qoi[:, column], rtol=0, atol=1e-5 * np.abs(qoi[:, column]).max()
        )
    assert max(dropped) > 0.0 and max(kept) > 0.0
    assert len(log) <= len(log_J_0)


@pytest.mark.parametrize("inverse", ["exact", "diagonal"])
def test_fsi2_harmonic_fulljacobian_initialguess_schur_mesh_solve(output_dirs, inverse):
    # Condensing u_int and u_f out in the linear solver changes the Newton steps only with the diagonal
    # inverse, so both converge to the state that LU of the whole Jacobian gives. The diagonal one
    # converges linearly and stops just below snes_atol, where LU has overshot, so with the default
    # snes_atol = 1e-7 the QoIs from rest differ by up to 4e-3 of the largest value of a column. With
    # 1e-11 both are converged far enough to agree to 1e-5.
    pc_types = []

    def schur(snes, nest_view):
        use_schur_solve(snes, nest_view, ["u_int", "u_f"], inverse)
        pc_types.append(snes.getKSP().getPC().getType())

    qoi, _ = run(output_dirs, "lu", 3, condense_solid=True, snes_atol=1e-11)
    qoi_schur, _ = run(output_dirs, "schur", 3, condense_solid=True, snes_atol=1e-11, jacobian_callback=schur)
    assert set(pc_types) == {"fieldsplit"}
    for column in range(1, qoi.shape[1]):
        np.testing.assert_allclose(
            qoi_schur[:, column], qoi[:, column], rtol=0, atol=1e-5 * np.abs(qoi[:, column]).max()
        )


def test_fsi2_harmonic_fulljacobian_initialguess_restart_reproduces_continuous_run(output_dirs, tmp_path):
    check_restart_reproduces_continuous_run(
        solve, MESH, ELEMENTS, output_dirs, tmp_path, solve_kwargs={"condense_solid": True}
    )


def test_fsi2_harmonic_fulljacobian_initialguess_starts_from_initial_state(output_dirs, tmp_path):
    check_start_from_initial_state(
        solve, MESH, ELEMENTS, output_dirs, tmp_path, solve_kwargs={"move_reference_domain": True}
    )


DIFFERENT = PETSc.Mat.Structure.DIFFERENT_NONZERO_PATTERN


def copy_nest_view(nest_view, mat):
    """A ``NestView`` of ``mat``, a matrix in the layout of the Jacobian of ``nest_view``, with its groups."""
    groups = [index_set.getIndices() for index_set in nest_view.index_sets]
    return NestView(mat, groups, list(nest_view.names), nest_view.data)


def j_0_of(nest_view):
    """A copy of the Jacobian with the (v, p) x (u_s, u_int, u_f) entries zeroed: J_0."""
    J_0 = nest_view.mat.duplicate(copy=True)
    index_sets = dict(zip(nest_view.names, nest_view.index_sets, strict=True))
    rows = np.concatenate([index_sets[name].getIndices() for name in ("v", "p")])
    cols = np.concatenate([index_sets[name].getIndices() for name in ("u_s", "u_int", "u_f")])
    zero_entries(J_0, rows, cols)
    return J_0


def relative_difference(a, b):
    difference = a.duplicate(copy=True)
    difference.axpy(-1.0, b, structure=DIFFERENT)
    result = difference.norm() / b.norm()
    difference.destroy()
    return result


def test_fsi2_harmonic_fulljacobian_initialguess_fluid_ale_terms_and_the_condensations(output_dirs):
    # With the solid condensed in UFL, the (v, p) x u blocks are the fluid ALE derivative C alone, which
    # "fluid_ale" assembles term by term. The interface ALE terms are the columns of u_int of the
    # Jacobian moved to those of v by the kinematic relation: the Jacobian of the exact condensation of
    # u_s and u_int (condense_solid_exact) once the u_f columns of (v, p) are dropped. The same holds for
    # the interface pressure traction terms and the pressure's traction T in the columns of u_int. With
    # an outlet pressure, so that the pressure terms are large.
    checks = []

    def callback(snes, nest_view):
        C = nest_view.data["fluid_ale"].assemble()
        if C["pressure"].norm() == 0.0:  # at rest, in the first iteration
            return
        J = nest_view.mat
        J_0 = j_0_of(nest_view)
        displacement_part = J.duplicate(copy=True)
        displacement_part.axpy(-1.0, J_0, structure=DIFFERENT)
        total = None
        for matrix in C.values():
            if total is None:
                total = matrix.duplicate(copy=True)
            else:
                total.axpy(1.0, matrix, structure=DIFFERENT)
        fluid_ale_error = relative_difference(displacement_part, total)

        # The interface ALE terms against the exact condensation of u_s and u_int with (v, p) x u_f dropped
        index_sets = dict(zip(nest_view.names, nest_view.index_sets, strict=True))
        interface = J.duplicate(copy=True)
        rows = np.concatenate([index_sets[name].getIndices() for name in ("v", "p")])
        zero_entries(interface, rows, index_sets["u_f"].getIndices())
        _, S_blocks, made, _ = condense_solid_exact(copy_nest_view(nest_view, interface))
        ported = J_0.duplicate(copy=True)
        nest_view.data["interface_ale"].add(ported)
        ported_view = copy_nest_view(nest_view, ported)
        rest = ["v", "p", "u_f"]
        ale_errors = [
            relative_difference(ported_view.block(r, c), S_blocks[rest.index(r)][rest.index(c)])
            for r, c in (("v", "v"), ("p", "v"))
        ]

        # The interface pressure traction terms against the exact condensation of J_0 + T
        T = nest_view.data["pressure_traction"].assemble()["pressure traction"]
        T_v = nest_view.data["pressure_traction_v"].assemble()["pressure traction"]
        with_T = J_0.duplicate(copy=True)
        with_T.axpy(1.0, T, structure=DIFFERENT)
        _, T_blocks, T_made, _ = condense_solid_exact(copy_nest_view(nest_view, with_T))
        with_T_v = J_0.duplicate(copy=True)
        with_T_v.axpy(1.0, T_v, structure=DIFFERENT)
        traction_error = relative_difference(copy_nest_view(nest_view, with_T_v).block("v", "v"), T_blocks[0][0])
        checks.append((fluid_ale_error, ale_errors, traction_error, T.norm(), T_v.norm()))
        for obj in (J_0, displacement_part, total, interface, ported, with_T, with_T_v, *made, *T_made):
            obj.destroy()

    run(output_dirs, "terms", 3, condense_solid=True, outlet_pressure=1.0e4, jacobian_callback=callback)
    assert len(checks) > 0
    for fluid_ale_error, ale_errors, traction_error, T_norm, T_v_norm in checks:
        assert fluid_ale_error < 1e-12
        assert max(ale_errors) < 1e-12
        assert traction_error < 1e-12
        assert T_norm > 0.0 and T_v_norm > 0.0


def test_fsi2_harmonic_fulljacobian_initialguess_interface_ale_option_takes_the_hook_steps(output_dirs):
    # The interface ALE terms are the condensed form of the Jacobian of interface_ale_jacobian_hook, and
    # the kinematic relation holds from the prediction on, so the Newton steps are the same up to
    # round-off, also with only the momentum rows against dropping (p, u_int) as well.
    for rows, hook in ((("momentum", "mass"), interface_ale_jacobian_hook), (("momentum",), None)):
        if hook is None:

            def hook(snes, nest_view):
                drop_ale_derivatives(nest_view, ("u_f",))
                index_sets = dict(zip(nest_view.names, nest_view.index_sets, strict=True))
                zero_entries(nest_view.mat, index_sets["p"].getIndices(), index_sets["u_int"].getIndices())
                nest_view.update()

        name = "_".join(rows)
        common = {"condense_solid": True, "outlet_pressure": 1.0e4, "snes_atol": 1e-10, "snes_stol": 0.0}
        qoi_hook, log_hook = run(output_dirs, f"hook_{name}", 3, jacobian_callback=hook, **common)
        qoi_option, log_option = run(
            output_dirs, f"option_{name}", 3, interface_ale=True, interface_ale_rows=rows, **common
        )
        assert np.array_equal(log_option["it"], log_hook["it"])
        np.testing.assert_allclose(log_option["residual"], log_hook["residual"], rtol=1e-6, atol=1e-13)
        for column in range(1, qoi_hook.shape[1]):
            np.testing.assert_allclose(
                qoi_option[:, column], qoi_hook[:, column], rtol=0, atol=1e-10 * np.abs(qoi_hook[:, column]).max()
            )


def test_fsi2_harmonic_fulljacobian_initialguess_interface_pressure_traction_converges_to_the_same_state(output_dirs):
    # The terms change only the Jacobian, so Newton converges to the state of the full Jacobian, and with
    # a large outlet pressure in fewer iterations than with J_0.
    common = {"condense_solid": True, "outlet_pressure": 1.0e5}
    qoi, _ = run(output_dirs, "full", 3, **common)
    _, log_J_0 = run(output_dirs, "J_0", 3, jacobian_callback=J_0_jacobian_hook, **common)
    qoi_traction, log = run(output_dirs, "traction", 3, interface_pressure_traction_jacobian=True, **common)
    for column in range(1, qoi.shape[1]):
        np.testing.assert_allclose(
            qoi_traction[:, column], qoi[:, column], rtol=0, atol=1e-5 * np.abs(qoi[:, column]).max()
        )
    assert len(log) < len(log_J_0)


def test_fsi2_harmonic_fulljacobian_initialguess_outlet_pressure_shifts_the_pressure(output_dirs):
    # Two steps from rest, where the inflow has barely started: the pressure is the outlet pressure, at
    # the start of the second step, the state of the first (the Jacobian is called at each iterate before
    # its step). The solid is made nearly rigid, since the jump of the pressure would compress the elastic
    # beam, and the fluid that follows it would carry a pressure gradient of the size of the jump.
    pressures = []

    def callback(snes, nest_view):
        index_set = nest_view.index_sets[nest_view.names.index("p")]
        p = snes.getSolution().getSubVector(index_set)
        pressures.append((p.min()[1], p.max()[1]))
        snes.getSolution().restoreSubVector(index_set, p)

    run(output_dirs, "outlet", 2, outlet_pressure=1.0e4, mu_s=5.0e10, jacobian_callback=callback)
    low, high = pressures[-1]
    assert 0.99e4 < low <= high < 1.01e4


def test_fsi2_harmonic_fulljacobian_initialguess_interface_options_are_checked(output_dirs):
    with pytest.raises(ValueError, match="condense_solid"):
        run(output_dirs, "no_condense", 1, interface_ale=True)
    with pytest.raises(ValueError, match="does not go with"):
        run(output_dirs, "both", 1, condense_solid=True, interface_ale=True, interface_pressure_traction_jacobian=True)


def test_fsi2_harmonic_fulljacobian_initialguess_kinematic_condensation_in_layout(output_dirs):
    # condense_solid_in_layout keeps the kinematic condensation in the layout of the Jacobian: the fluid
    # rows lose their u_s and u_int columns and hold the condensation of condense_solid_exact, so the
    # interface ALE Jacobian becomes block lower triangular. drop_small_entries removes the round-off of T
    # in the u_f columns (Nanson's formula makes them zero) and nothing that matters.
    checks, nodal_checks = [], []

    def callback(snes, nest_view):
        if nest_view.data["fluid_ale"].assemble()["pressure"].norm() == 0.0:
            return
        index_sets = dict(zip(nest_view.names, nest_view.index_sets, strict=True))
        rows = np.concatenate([index_sets[name].getIndices() for name in ("v", "p")])
        interface = nest_view.mat.duplicate(copy=True)
        zero_entries(interface, rows, index_sets["u_f"].getIndices())
        layout = condense_solid_in_layout(nest_view, interface)
        layout_view = copy_nest_view(nest_view, layout)
        _, S_blocks, made, _ = condense_solid_exact(copy_nest_view(nest_view, interface))
        moved = max(
            0.0 if layout_view.block(r, c) is None else layout_view.block(r, c).norm()
            for r in ("v", "p")
            for c in ("u_s", "u_int", "u_f")
        )
        error = relative_difference(layout_view.block("v", "v"), S_blocks[0][0])
        # In nodal form the kinematic rows are [K, I]: no coupling between u_s and u_int, the identity on
        # their diagonal blocks (Dirichlet rows included), and the same fluid rows.
        nodal = condense_solid_in_layout(nest_view, interface, nodal=True)
        nodal_view = copy_nest_view(nest_view, nodal)
        coupling = max(
            0.0 if nodal_view.block(a, b) is None else nodal_view.block(a, b).norm()
            for a, b in (("u_s", "u_int"), ("u_int", "u_s"))
        )
        identity_error = max(
            abs(nodal_view.block(g, g).norm() ** 2 - index_sets[g].getSize())
            + np.abs(nodal_view.block(g, g).getDiagonal().array - 1.0).max(initial=0.0)
            for g in ("u_s", "u_int")
        )
        nodal_error = relative_difference(nodal_view.block("v", "v"), S_blocks[0][0])
        # The kinematic rows node by node before the condensation give the same Schur complement
        rows_nodal = nodal_kinematic_rows(nest_view, interface)
        _, nodal_S_blocks, nodal_made, _ = condense_solid_exact(copy_nest_view(nest_view, rows_nodal))
        nodal_error = max(nodal_error, relative_difference(nodal_S_blocks[0][0], S_blocks[0][0]))
        made += [rows_nodal, *nodal_made]

        T = nest_view.data["pressure_traction"].assemble()["pressure traction"]
        T_filtered, removed = drop_small_entries(T)
        u_f_part = copy_nest_view(nest_view, T).block("v", "u_f")
        # NestView gives None for a block without entries
        filtered_u_f = copy_nest_view(nest_view, T_filtered).block("v", "u_f")
        filtered_entries = 0 if filtered_u_f is None else len(filtered_u_f.getValuesCSR()[2])
        checks.append(
            (moved, error, removed, u_f_part.norm() / T.norm(), filtered_entries, T_filtered.norm() / T.norm())
        )
        nodal_checks.append((coupling, identity_error, nodal_error))
        for obj in (interface, layout, nodal, T_filtered, *made):
            obj.destroy()

    run(output_dirs, "layout", 2, condense_solid=True, outlet_pressure=1.0e4, jacobian_callback=callback)
    assert len(checks) > 0
    for moved, error, removed, u_f_relative, filtered_u_f_entries, norm_ratio in checks:
        assert moved == 0.0
        assert error < 1e-12
        assert removed > 0 and 0.0 < u_f_relative < 1e-20
        assert filtered_u_f_entries == 0
        assert abs(norm_ratio - 1.0) < 1e-14
    for coupling, identity_error, nodal_error in nodal_checks:
        assert coupling == 0.0
        assert identity_error < 1e-12
        assert nodal_error < 1e-12
