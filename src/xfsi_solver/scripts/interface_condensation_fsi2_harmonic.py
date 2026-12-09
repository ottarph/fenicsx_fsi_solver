# Copyright (C) 2026 Ottar Hellan
#
# SPDX-License-Identifier: MIT

"""The approximate Jacobians of fsi2_simplified as condensations of the full Jacobian of
fsi2_harmonic_fulljacobian_initialguess, in the groups (v, p), u_s, u_i, u_f.

The analysis is of the Newton system of fsi2_simplified, the production solver: that solver sets u_s and
the interface values of u_f from v node by node, so the kinematic rows of u_s and u_i are taken node by
node here too (``nodal_kinematic_rows``), the identity on u_s and u_i and -theta dt times the injection
from v. The full-Jacobian solver assembles them in weak form, weighted by the consistent mass matrix of
the solid, which couples u_s and u_i; the two forms are row-equivalent, so the condensations and
contraction factors are the same with either, but only the nodal one shows the structure of the
production solver.

The solver takes one time step (by default from a developed state, with ``move_reference_domain``) with
its full Jacobian, and ``Analysis``, its ``jacobian_callback``, takes the Jacobian at the state after the
step, in the call that ``plot_matrices`` makes. u_s is the displacement on the solid cells off the
interface, u_i (``u_int`` in the solver) that on the interface, and u_f the other displacement dofs.

With ``condense_solid=True`` the solid stress is a function of v by the kinematic relation, so the
solid stress derivatives with respect to u_s and the solid side of u_i are in the (v, v) block, and the
Jacobian J_c holds in (v, p) x (u_i, u_f) only the fluid ALE derivative C. From J_c it forms, in the
layout of the Jacobian:

- "J_c": J_c itself;
- "J_0": J_c without (v, p) x (u_s, u_i, u_f), the Jacobian of fsi2_simplified;
- "traction": J_0 with the derivative T of the pressure's interface traction in (v, p) x u_i;
- "interface_ale": J_c without (v, p) x u_f;

and the Jacobians of (v, p) and u_f that Newton solves with once u_s and u_i are condensed out exactly by
the solid kinematic relation (``condense_solid_exact``), the matrices fsi2_simplified forms with
``interface_pressure_traction_jacobian`` and ``interface_ale``. The plots show this condensation in the
layout of the Jacobian (``condense_solid_in_layout``, the "kinematic_" plots): the columns of u_s and u_i
of the other rows eliminated into v by the nodal kinematic rows, which stay. This makes J_0, J_0 + T and the
interface ALE Jacobian block lower triangular in (v, p), u_s, u_i, u_f. "exact" is the Schur complement of all
displacement groups, the exact Jacobian of (v, p) with the displacements as functions of v. It is dense
between the fluid rows and the solid velocity columns, as the mesh motion extends the interface into the
fluid. For each approximation the script reports what it leaves out of the exact Jacobian, and the
blocks of each term of C. The approximations have no (v, p) x u_f block, so their Schur complement into
(v, p) is their (v, p) block after the condensation of u_s and u_i; these, the exact one and what each leaves
out are also given ("_split" in ``analysis.json`` and the plots) with v split by node into v_s (solid cells
off the interface), v_i (interface) and v_f (the others). What each leaves out is also split by term of C
and by the columns it comes through, u_i or u_f ("missing_by_term"), exactly, since the Schur complement is
linear in C (``Analysis._missing_by_term``). "loop_gain" gives, for each approximation, the matrix K in the
interface velocity v_i whose spectral radius is its contraction factor, split by those columns, the interface
move per unit residual that the exact Jacobian makes for each part and term, and a test of the relabelling
of the velocity by the interior mesh motion (``Analysis._loop_gain``).

With ``--iteration-spectrum N``, "iteration_spectrum" also gives, for each approximation B, the N eigenvalues of
largest modulus of B^-1 (J_c - B) on all unknowns (``iteration_spectrum``), not only the interface velocity:
the eigenvalues of Newton's iteration matrix with B, with the opposite sign, to compare with those of K. With
``--spectrum-only`` too, only these and the contraction factors are computed, not the condensations or K, whose
dense parts grow as the number of dofs times that of the interface nodes; the eigenvalues are the same.

With ``--corner-patches R ...`` (in metres), the loop gain is also given for interface ALE with the
derivative C kept in the columns of the interior mesh nodes within R of either tip corner of the beam,
"corner_patch_<R in mm>mm": what it leaves out is the u_f part of C on the nodes farther away. Near a
corner of the beam the exact Jacobian's dependence on the mesh motion is singular, so these test how much
of interface ALE's loop gain comes from the nodes around the corners.

With ``--theta-weighted-ale``, the solver theta-weights the mesh transport term and the geometric factor of the
pressure term between the new and the old time level, as fsi2_simplified does (second order in time on a moving
mesh); without it, it takes both at the new level only (first order).

With ``--benchmark FSI1|FSI2|FSI3``, the solid and fluid parameters and the mean inflow velocity are those
of that benchmark of Turek and Hron (``FSI_parameters``), for the analysis and the Newton runs alike; without
it, they are the solver's defaults, which are those of FSI2.

With ``--pressure-shift`` P_s, the Jacobian is instead taken at the state after the step with P_s added to
the pressure everywhere: the same flow at a mean pressure higher by P_s, which is not a solution, since the
solid does not carry the extra load, but whose Jacobian differs from that at the solution only by P_s
times the derivatives of the pressure terms at a unit pressure. This isolates the effect of the mean
pressure, while ``--outlet-pressure`` applied at once in one step also leaves a pressure gradient of the
same order, from the solid's compression.

With ``condense_solid=False``, the Jacobian has the solid stress derivative in (v, u_s) and (v, u_i), and
only it is plotted.

The results go to ``--out-dir``: ``analysis.json`` with the block norms, nonzeros and the differences,
and a spy plot and a block norm plot of each matrix (``plot_matrix_blocks``). Before either, the entries of
each matrix at most ``DROP_RTOL`` times the largest entry of the Jacobian are removed from it
(``drop_small_entries``): round-off where terms cancel, such as the derivative of the interface traction
with respect to the interior mesh, and the explicit zeros of the assembled pattern; ``analysis.json``
counts them under "removed_entries". The
matrices are gathered on rank 0, and the spy plots order the dofs within each group as the ranks number
them, so run it on one rank for readable spy plots. The exact Schur complement of mesh_sec takes about a
minute and 3 GB.

    mpirun -n 1 python -m xfsi_solver.scripts.interface_condensation_fsi2_harmonic \\
        --initial-state-dir output/snapshots/fsi2_simplified/t16.0000 --outlet-pressure 11200 \\
        --out-dir output/figures/interface_condensation/P11200

``--newton-variant`` instead runs ``--steps`` time steps with Newton on one Jacobian, "full", "J_0"
(``J_0_jacobian_hook``), "traction" (``interface_pressure_traction_jacobian``) or "interface_ale"
(``interface_ale``), to a strict tolerance, and keeps only the Newton log, ``newton.txt``. With
``--dennis-more`` too, the Jacobian is made from the full one at each iterate by ``DennisMore``, which
measures the action of what each approximation leaves out on the Newton steps, into ``dennis_more.json``.

``--summarize DIR ...`` instead reads the ``analysis.json`` of the runs in the directories and plots
the parts each approximation leaves out against the outlet pressure, and the terms of C, into the
directory of ``--out-dir``.
"""

import argparse
import json
from pathlib import Path

import numpy as np
from mpi4py import MPI
from petsc4py import PETSc

from xfsi_solver.tools.condensation import (
    condense_schur,
    condense_solid_exact,
    condense_solid_in_layout,
    count_nonzeros,
    drop_small_entries,
    largest_entry,
    nodal_kinematic_rows,
    zero_entries,
)
from xfsi_solver.tools.matrix_nest import NestView

DIFFERENT = PETSc.Mat.Structure.DIFFERENT_NONZERO_PATTERN
#: Entries at most this times the largest entry of the Jacobian are removed from every matrix before it is
#: measured or plotted: round-off where terms cancel, and the explicit zeros of the assembled pattern. One
#: scale for all, so that an entry two matrices share is kept or removed in both, and their difference is
#: free of it.
DROP_RTOL = 1e-14
#: The number of eigenvectors of the loop gain K kept for each approximation, those of largest |lambda|
NUM_MODES = 4
#: The tip corners of the beam of FSI2, in the reference configuration
CORNERS = np.array([[0.6, 0.19], [0.6, 0.21]])


def _nodal(nest_view: NestView, mat: PETSc.Mat) -> PETSc.Mat:
    """``mat`` with the kinematic rows node by node (``nodal_kinematic_rows``), destroying ``mat``."""
    result = nodal_kinematic_rows(nest_view, mat)
    mat.destroy()
    return result


def _filtered(mat: PETSc.Mat, removed: dict, name: str, scale: float) -> PETSc.Mat:
    """``mat`` without its entries at most ``DROP_RTOL`` times ``scale`` (``drop_small_entries``),
    destroying ``mat``; the number of entries removed goes to ``removed[name]``."""
    result, removed[name] = drop_small_entries(mat, DROP_RTOL, scale)
    mat.destroy()
    return result


#: The groups of the plots, as unions of the groups of the solver, and their labels
GROUPS = {"(v,p)": ("v", "p"), "u_s": ("u_s",), "u_i": ("u_int",), "u_f": ("u_f",)}
LABELS = {"(v,p)": "$(v,p)$", "u_s": "$u_s$", "u_i": "$u_i$", "u_f": "$u_f$"}
#: The approximations of the Jacobian, in the order of the plots
APPROXIMATIONS = ("J_0", "traction", "interface_ale")
TITLES = {
    "J_full": "Full Jacobian",
    "J_c": "Full Jacobian, solid stress in terms of v",
    "J_0": "J_0",
    "traction": "J_0 + interface pressure traction",
    "interface_ale": "Interface ALE",
    "exact": "Exact condensation of all displacements",
}


def _owned(nest_view: NestView, names) -> np.ndarray:
    index_sets = dict(zip(nest_view.names, nest_view.index_sets, strict=True))
    return np.sort(np.concatenate([index_sets[name].getIndices() for name in names]))


def _copy_view(nest_view: NestView, mat: PETSc.Mat) -> NestView:
    return NestView(mat, [s.getIndices() for s in nest_view.index_sets], list(nest_view.names), nest_view.data)


def _sum(matrices) -> PETSc.Mat:
    total = None
    for matrix in matrices:
        if total is None:
            total = matrix.duplicate(copy=True)
        else:
            total.axpy(1.0, matrix, structure=DIFFERENT)
    return total


def _column_mask(mat: PETSc.Mat, columns: np.ndarray) -> PETSc.Vec:
    mask = mat.createVecRight()
    mask.set(0.0)
    mask.array[columns - mat.getOwnershipRangeColumn()[0]] = 1.0
    return mask


def _block_table(mat: PETSc.Mat, groups: dict) -> dict:
    """The Frobenius norm and the number of nonzero entries of each block of ``mat`` by ``groups``, a dict
    from name to the owned global rows, the same for its columns. Collective."""
    comm = mat.getComm()
    table = {}
    for a, rows in groups.items():
        row_is = PETSc.IS().createGeneral(rows.astype(PETSc.IntType), comm=comm)
        for b, cols in groups.items():
            col_is = PETSc.IS().createGeneral(cols.astype(PETSc.IntType), comm=comm)
            block = mat.createSubMatrix(row_is, col_is)
            _, _, values = block.getValuesCSR()
            nonzeros = comm.tompi4py().allreduce(int(np.count_nonzero(values)), op=MPI.SUM)
            table[f"{a},{b}"] = {"norm": block.norm(), "nonzeros": nonzeros}
            block.destroy()
            col_is.destroy()
        row_is.destroy()
    return table


def _nest_rows(S: PETSc.Mat, rest: list[str]) -> dict:
    """The owned rows of each group of the nest ``S`` over the groups ``rest``, in its own layout."""
    return dict(zip(rest, (s.getIndices() for s in S.getNestISs()[0]), strict=True))


class Analysis:
    """The ``jacobian_callback``: does nothing in the Newton iterations, and analyses the Jacobian in the
    call after the solve, which ``plot_matrices`` makes at the final state, when the SNES has converged."""

    def __init__(
        self,
        out_dir: Path,
        condense_solid: bool,
        plot: bool = True,
        pressure_shift: float = 0.0,
        corner_patches: tuple[float, ...] = (),
        iteration_spectrum: int = 0,
        spectrum_only: bool = False,
    ):
        self.out_dir = Path(out_dir)
        self.corner_patches = tuple(corner_patches)
        self.iteration_spectrum = iteration_spectrum
        self.spectrum_only = spectrum_only
        self.pressure_shift = pressure_shift
        self.shifted = False
        self.condense_solid = condense_solid
        self.plot = plot
        self.result = None
        self.__name__ = "Analysis"  # for the title of the solver's own plots

    def __call__(self, snes: PETSc.SNES, nest_view: NestView) -> None:
        if snes.getConvergedReason() <= 0:
            return
        if self.pressure_shift != 0.0 and not self.shifted:
            # Shift the pressure of the solution and assemble the Jacobian there, which calls this again.
            self.shifted = True
            x = snes.getSolution()
            p_is = nest_view.index_sets[nest_view.names.index("p")]
            p = x.getSubVector(p_is)
            p.shift(self.pressure_shift)
            x.restoreSubVector(p_is, p)
            J, P, _ = snes.getJacobian()
            snes.computeJacobian(x, J, P)
            return
        groups = {name: _owned(nest_view, members) for name, members in GROUPS.items()}
        result = {"iteration": snes.getIterationNumber(), "condense_solid": self.condense_solid}
        J = nest_view.mat
        result["drop_rtol"] = DROP_RTOL
        removed = result["removed_entries"] = {}
        scale = result["drop_scale"] = largest_entry(J)
        if not self.condense_solid:
            J_full = _filtered(nodal_kinematic_rows(nest_view), removed, "J_full", scale)
            result["blocks"] = {"J_full": _block_table(J_full, groups)}
            self._plot(J_full, groups, "J_full")
            J_full.destroy()
            self.result = result
            return

        fluid_rows = groups["(v,p)"]
        displacement = np.sort(np.concatenate([groups[g] for g in ("u_s", "u_i", "u_f")]))
        matrices = {"J_c": J.duplicate(copy=True)}
        matrices["J_0"] = J.duplicate(copy=True)
        zero_entries(matrices["J_0"], fluid_rows, displacement)
        T = nest_view.data["pressure_traction"].assemble()["pressure traction"]
        matrices["traction"] = matrices["J_0"].duplicate(copy=True)
        matrices["traction"].axpy(1.0, T, structure=DIFFERENT)
        matrices["interface_ale"] = J.duplicate(copy=True)
        zero_entries(matrices["interface_ale"], fluid_rows, groups["u_f"])
        # The kinematic rows node by node, as fsi2_simplified applies the relation
        matrices = {name: _filtered(_nodal(nest_view, mat), removed, name, scale) for name, mat in matrices.items()}
        result["blocks"] = {name: _block_table(mat, groups) for name, mat in matrices.items()}
        # The linear contraction factor of Newton's method with each approximation, near this state
        result["contraction"] = {name: contraction(matrices["J_c"], matrices[name]) for name in APPROXIMATIONS}
        if self.iteration_spectrum:
            # The largest eigenvalues of the iteration on all unknowns, to compare with those of K
            result["iteration_spectrum"] = {
                name: iteration_spectrum(matrices["J_c"], matrices[name], self.iteration_spectrum)
                for name in APPROXIMATIONS
            }
        if self.spectrum_only:
            # Without the condensations, whose dense parts grow as the number of dofs times that of the
            # interface nodes
            for mat in matrices.values():
                mat.destroy()
            self.result = result
            return
        # What each approximation leaves out of J_c, by block
        result["left_out"] = {}
        for name in APPROXIMATIONS:
            difference = matrices["J_c"].duplicate(copy=True)
            difference.axpy(-1.0, matrices[name], structure=DIFFERENT)
            difference = _filtered(difference, removed, f"left_out_{name}", scale)
            result["left_out"][name] = _block_table(difference, groups)
            difference.destroy()

        # The terms of C, by rows v and p and columns u_i and u_f, and T and the pressure term without it
        C = nest_view.data["fluid_ale"].assemble()
        row_groups = {"v": _owned(nest_view, ["v"]), "p": _owned(nest_view, ["p"])}
        col_groups = {"u_i": groups["u_i"], "u_f": groups["u_f"]}

        def term_blocks(mat):
            out = {}
            for r, rows in row_groups.items():
                row_is = PETSc.IS().createGeneral(rows.astype(PETSc.IntType), comm=J.getComm())
                for c, cols in col_groups.items():
                    col_is = PETSc.IS().createGeneral(cols.astype(PETSc.IntType), comm=J.getComm())
                    block = mat.createSubMatrix(row_is, col_is)
                    out[f"{r},{c}"] = block.norm()
                    for obj in (block, col_is):
                        obj.destroy()
                row_is.destroy()
            return out

        result["terms"] = {name: term_blocks(mat) for name, mat in C.items()}
        result["terms"]["pressure traction T"] = term_blocks(T)
        pressure_without_T = C["pressure"].duplicate(copy=True)
        pressure_without_T.axpy(-1.0, T, structure=DIFFERENT)
        result["terms"]["pressure - T"] = term_blocks(pressure_without_T)
        pressure_without_T.destroy()
        total = _sum(C.values())
        check = matrices["J_c"].duplicate(copy=True)
        check.axpy(-1.0, matrices["J_0"], structure=DIFFERENT)
        check.axpy(-1.0, total, structure=DIFFERENT)
        result["fluid_ale_check"] = check.norm() / total.norm()
        for obj in (check, total):
            obj.destroy()

        # The matrices with u_s and u_i condensed out exactly by the kinematic relation, over (v, p, u_f)
        condensed, made = {}, []
        for name in ("J_c", *APPROXIMATIONS):
            S, _, S_made, relation_error = condense_solid_exact(_copy_view(nest_view, matrices[name]))
            condensed[name] = S
            made += S_made
        result["relation_error"] = relation_error
        # The ported interface ALE terms, J_0 + theta dt C K, against the condensed column form
        # (assembled into a copy of the Jacobian, whose pattern holds the terms, before filtering)
        ported = J.duplicate(copy=True)
        zero_entries(ported, fluid_rows, displacement)
        nest_view.data["interface_ale"].add(ported)
        ported = _filtered(ported, removed, "ported_interface_ale", scale)
        ported_view = _copy_view(nest_view, ported)
        rest = ["v", "p", "u_f"]
        S_blocks = condensed["interface_ale"].getNestSubMatrix
        result["ported_interface_ale_error"] = {
            f"{r},{c}": _relative(ported_view.block(r, c), S_blocks(rest.index(r), rest.index(c)))
            for r, c in (("v", "v"), ("p", "v"), ("v", "p"))
        }
        # The traction terms as fsi2_simplified forms them, in the columns of v, against the condensed T
        T_v = nest_view.data["pressure_traction_v"].assemble()["pressure traction"]
        traction_v = matrices["J_0"].duplicate(copy=True)
        traction_v.axpy(1.0, T_v, structure=DIFFERENT)
        result["ported_traction_error"] = _relative(
            _copy_view(nest_view, traction_v).block("v", "v"), condensed["traction"].getNestSubMatrix(0, 0)
        )
        for obj in (ported, traction_v):
            obj.destroy()

        # The same condensation kept in the layout of the Jacobian, by eliminating the u_s and u_i columns
        # of the other rows with the kinematic rows, which are then written node by node (A^-1 times their
        # weak form): block lower triangular in (v, p), (u_s, u_i), u_f where the fluid rows have no u_f
        # columns, with the identity on u_s and u_i.
        kinematic = {}
        result["kinematic_blocks"], result["kinematic_layout_check"] = {}, {}
        v_is = nest_view.index_sets[nest_view.names.index("v")]
        p_is = nest_view.index_sets[nest_view.names.index("p")]
        for name in ("J_c", *APPROXIMATIONS):
            mat = condense_solid_in_layout(nest_view, matrices[name], nodal=True)
            kinematic[name] = _filtered(mat, removed, f"kinematic_{name}", scale)
            result["kinematic_blocks"][name] = _block_table(kinematic[name], groups)
            # Its fluid rows against the condensation over (v, p, u_f)
            errors = {}
            for (r, r_is), (c, c_is), (i, j) in (
                (("v", v_is), ("v", v_is), (0, 0)),
                (("p", p_is), ("v", v_is), (1, 0)),
            ):
                block = kinematic[name].createSubMatrix(r_is, c_is)
                errors[f"{r},{c}"] = _relative(block, condensed[name].getNestSubMatrix(i, j))
                block.destroy()
            result["kinematic_layout_check"][name] = errors

        # The exact condensation of all displacement groups, over (v, p)
        S_exact, _, exact_made = condense_schur(
            _copy_view(nest_view, matrices["J_c"]), ["u_s", "u_int", "u_f"], "exact"
        )
        made += exact_made

        def vp_aij(S, rest_names):
            """The (v, p) part of the nest S as an AIJ matrix, and its rows of v and p."""
            aij = S.convert("aij", out=PETSc.Mat())
            rows = _nest_rows(S, rest_names)
            vp = np.sort(np.concatenate([rows["v"], rows["p"]]))
            vp_is = PETSc.IS().createGeneral(vp.astype(PETSc.IntType), comm=J.getComm())
            sub = aij.createSubMatrix(vp_is, vp_is)
            aij.destroy()
            vp_is.destroy()
            # In the layout of sub, v comes first on each rank, as in the nest
            local_v = len(rows["v"])
            start = sub.getOwnershipRange()[0]
            sub_rows = {"v": start + np.arange(local_v), "p": start + local_v + np.arange(len(rows["p"]))}
            return sub, sub_rows

        exact_vp, vp_rows = vp_aij(S_exact, ["v", "p"])
        exact_vp = _filtered(exact_vp, removed, "exact", scale)
        # The rows of v split by node, in the layout of the (v, p) matrices: v_s on the solid cells off the
        # interface, v_i on the interface and v_f the others. The v block keeps the order of the rows of v
        # in the Jacobian, as the nest does.
        v_J = nest_view.index_sets[nest_view.names.index("v")].getIndices()
        at = {g: np.searchsorted(v_J, nest_view.data["v_rows"][g]) for g in ("u_s", "u_int")}
        in_v_f = np.ones(len(v_J), dtype=bool)
        in_v_f[at["u_s"]] = in_v_f[at["u_int"]] = False
        split_rows = {
            "v_s": np.sort(vp_rows["v"][at["u_s"]]),
            "v_i": np.sort(vp_rows["v"][at["u_int"]]),
            "v_f": vp_rows["v"][in_v_f],
            "p": vp_rows["p"],
        }
        result["exact_vp_split"] = _block_table(exact_vp, split_rows)
        result["schur_vp_split"] = {}
        result["exact_vp"] = {"norm": exact_vp.norm(), "nonzeros": int(count_nonzeros([[exact_vp]]))}
        result["condensed_vp"] = {}
        result["missing_from_exact"] = {}
        condensed_vp, missing = {}, {}
        for name in ("J_c", *APPROXIMATIONS):
            sub, _ = vp_aij(condensed[name], rest)
            sub = _filtered(sub, removed, f"condensed_{name}", scale)
            condensed_vp[name] = sub
            result["condensed_vp"][name] = {"norm": sub.norm(), "nonzeros": int(count_nonzeros([[sub]]))}
            # The Schur complement into (v, p) of each approximation: its (v, p) block once u_s and u_i are
            # condensed out, since its (v, p) x u_f block is zero
            result["schur_vp_split"][name] = _block_table(sub, split_rows)
            if name != "J_c":
                difference = exact_vp.duplicate(copy=True)
                difference.axpy(-1.0, sub, structure=DIFFERENT)
                difference = _filtered(difference, removed, f"missing_{name}", scale)
                table = _block_table(difference, vp_rows)
                table["total"] = {"norm": difference.norm(), "relative": difference.norm() / exact_vp.norm()}
                table["split"] = _block_table(difference, split_rows)
                table["norm2"] = norm2(difference)
                result["missing_from_exact"][name] = table
                if name == "interface_ale":
                    self._plot_vp(difference, vp_rows, "missing_interface_ale", "Exact minus interface ALE")
                self._plot_vp(difference, split_rows, f"split_missing_{name}", f"Exact minus {TITLES[name]}")
                missing[name] = difference
        result["exact_vp_blocks"] = _block_table(exact_vp, vp_rows)
        result["missing_by_term"], pieces, relabelled, patches = self._missing_by_term(
            nest_view, matrices["J_c"], C, T, missing, split_rows, removed, scale
        )
        # Interface ALE with C kept on the interior nodes around the tip corners: S_B = S_exact - L_R
        if patches:
            result["corner_patches"] = {}
        for radius, (L_R, patch_nodes) in patches.items():
            name = f"corner_patch_{radius * 1e3:g}mm"
            missing[name] = L_R
            condensed_vp[name] = exact_vp.duplicate(copy=True)
            condensed_vp[name].axpy(-1.0, L_R, structure=DIFFERENT)
            result["corner_patches"][name] = {
                "radius": radius,
                "patch_nodes": patch_nodes,
                # against what interface ALE leaves out, which it is with no nodes in the patch
                "missing_against_interface_ale": _relative(L_R, missing["interface_ale"]),
            }
        # Where each row of the (v, p) matrices is, for the modes of the loop gain: the node and component of
        # each row of v, as the rows of v come node by node on each rank, and the dof of each row of p
        locations = None
        if "coordinates" in nest_view.data and J.getComm().getSize() == 1:
            coordinates = nest_view.data["coordinates"]
            gdim = coordinates["V"].shape[1]
            locations = {"coordinates_V": coordinates["V"], "coordinates_P": coordinates["P"]}
            for g in ("v_s", "v_i", "v_f"):
                offset = v_J[np.searchsorted(vp_rows["v"], split_rows[g])] - v_J[0]
                locations[f"{g}_node"], locations[f"{g}_component"] = offset // gdim, offset % gdim
            locations["p_dof"] = np.arange(len(split_rows["p"]))
        result["loop_gain"] = self._loop_gain(
            condensed_vp,
            exact_vp,
            missing,
            pieces,
            relabelled,
            split_rows,
            list(C),
            result["contraction"],
            locations,
        )
        for obj in (*pieces.values(), *(m for pair in (relabelled or {}).values() for m in pair)):
            obj.destroy()

        # Plots: the matrices in the layout of the Jacobian, before and after the kinematic condensation, and
        # the exact condensation over v and p.
        for name, mat in matrices.items():
            self._plot(mat, groups, name)
        for name, mat in kinematic.items():
            self._plot(mat, groups, f"kinematic_{name}", f"{TITLES[name]}, $u_s$ and $u_i$ condensed")
        self._plot_vp(exact_vp, vp_rows, "exact", TITLES["exact"])
        self._plot_vp(exact_vp, split_rows, "split_exact", TITLES["exact"])

        for obj in (
            *matrices.values(),
            *kinematic.values(),
            *condensed.values(),
            *condensed_vp.values(),
            *missing.values(),
            S_exact,
            exact_vp,
            *made,
        ):
            obj.destroy()
        self.result = result

    def _missing_by_term(self, nest_view, J_c, C, T, missing, split_rows, removed, scale) -> dict:
        """What each approximation leaves out of the exact Schur complement into (v, p), by term of C and by
        the columns it comes through, u_i or u_f, with v split by node (``split_rows``).

        The displacement rows are the same in J_c and every approximation, and the (v, p) x displacement
        block of J_c is C = sum of its terms (``fluid_ale_check``), so the Schur complement is linear in
        C: S_exact - S = -L X, with X = A^-1 B the displacements as functions of v
        (``displacement_extension``) and L what the approximation leaves out of C: all of C for J_0,
        C - T for J_0 + T, and the u_f columns of C for interface ALE. Each term's part through the u_i
        columns, -C_k[:, u_i] X[u_i], is local, theta dt C_k,i E; that through u_f, -C_k[:, u_f] X[u_f],
        is dense, through the extension of the interface motion into the fluid. "check" is the sum of
        the parts of each approximation against ``missing``, the differences of the Schur complements
        themselves. Returns the block tables (``_block_table``) by part ("u_i", "u_f", and "both", the
        sum), term ("pressure traction T" and "pressure - T" too) and block; the pieces by (part, term),
        over (v, p); and, when the solver gives the relabelling G, G X[u_f] and J_c G X[u_f] over (v, p)
        (``_loop_gain``) for G from averaged nodal gradients and from one cell per node, or None; and, for
        each radius R of ``corner_patches`` (one rank only), what interface ALE with C kept on the interior
        nodes within R of a tip corner leaves out, -C[:, u_f] D_R X[u_f] over (v, p) with D_R the diagonal
        that zeroes the nodes in the patch, and the number of those nodes. The caller destroys the pieces
        and these."""
        comm = J_c.getComm()
        index_sets = dict(zip(nest_view.names, nest_view.index_sets, strict=True))
        E, X = displacement_extension(nest_view, J_c)
        E_indices, E_start = E.getIndices(), X.getOwnershipRange()[0]
        rows_all = PETSc.IS().createStride(J_c.getLocalSize()[0], J_c.getOwnershipRange()[0], 1, comm=comm)
        cols_all = PETSc.IS().createStride(X.getLocalSize()[1], X.getOwnershipRangeColumn()[0], 1, comm=comm)
        # The (v, p) rows in the layout of the (v, p) matrices: v then p on each rank, as in the nest
        vp_is = PETSc.IS().createGeneral(
            np.concatenate([index_sets["v"].getIndices(), index_sets["p"].getIndices()]).astype(PETSc.IntType),
            comm=comm,
        )
        parts = {}
        for part, group in (("u_i", "u_int"), ("u_f", "u_f")):
            columns = index_sets[group].getIndices()
            positions = E_start + np.searchsorted(E_indices, columns)
            position_is = PETSc.IS().createGeneral(positions.astype(PETSc.IntType), comm=comm)
            parts[part] = (index_sets[group], X.createSubMatrix(position_is, cols_all))
            position_is.destroy()

        patches = {}
        if self.corner_patches and "coordinates" in nest_view.data and comm.getSize() == 1:
            # The node of each row of u: the u block of the Jacobian holds the nodes of V in order, node by node
            displacement = np.concatenate([index_sets[g].getIndices() for g in ("u_s", "u_int", "u_f")])
            u_start = displacement.min()
            assert displacement.max() - u_start + 1 == len(displacement)
            coordinates = nest_view.data["coordinates"]["V"]
            u_f_is, X_f = parts["u_f"]
            nodes = (u_f_is.getIndices() - u_start) // coordinates.shape[1]
            distance = np.linalg.norm(coordinates[nodes][:, None, :] - CORNERS[None], axis=2).min(axis=1)
            total = _sum(C.values())
            C_f = total.createSubMatrix(rows_all, u_f_is)
            total.destroy()
            for radius in self.corner_patches:
                outside = X_f.createVecLeft()
                outside.array[:] = distance > radius
                X_out = X_f.duplicate(copy=True)
                X_out.diagonalScale(L=outside)
                product = C_f.matMult(X_out)
                product.scale(-1.0)
                piece = product.createSubMatrix(vp_is, vp_is)
                patch_nodes = len(np.unique(nodes[distance <= radius]))
                patches[radius] = (_filtered(piece, removed, f"corner_patch_{radius:g}", scale), patch_nodes)
                for obj in (outside, X_out, product):
                    obj.destroy()
            C_f.destroy()

        terms = dict(C)
        terms["pressure traction T"] = T
        pressure_without_T = C["pressure"].duplicate(copy=True)
        pressure_without_T.axpy(-1.0, T, structure=DIFFERENT)
        terms["pressure - T"] = pressure_without_T
        pieces = {}  # (part, term): -C_k[:, part] X[part] over (v, p), filtered
        for term, mat in terms.items():
            for part, (column_is, X_part) in parts.items():
                product = mat.createSubMatrix(rows_all, column_is).matMult(X_part)
                product.scale(-1.0)
                piece = product.createSubMatrix(vp_is, vp_is)
                product.destroy()
                pieces[(part, term)] = _filtered(piece, removed, f"missing_{part}_{term}", scale)

        result = {"u_i": {}, "u_f": {}, "both": {}}
        for term in terms:
            for part in ("u_i", "u_f"):
                result[part][term] = _block_table(pieces[(part, term)], split_rows)
            both = _sum([pieces[("u_i", term)], pieces[("u_f", term)]])
            result["both"][term] = _block_table(both, split_rows)
            both.destroy()
        # Each approximation's missing part as the sum of its pieces, against the difference itself
        sums = {
            "J_0": [pieces[(part, term)] for part in parts for term in C],
            "traction": [pieces[(part, term)] for part in parts for term in C if term != "pressure"]
            + [pieces[(part, "pressure - T")] for part in parts],
            "interface_ale": [pieces[("u_f", term)] for term in C],
        }
        result["check"] = {}
        for name, matrices in sums.items():
            total = _sum(matrices)
            result["check"][name] = _relative(total, missing[name])
            total.destroy()
        # The relabelling of the velocity by the interior mesh motion of a step of v, G X[u_f], and J_c times
        # it, over (v, p)
        # with the gradient of v averaged at each node over its cells, and taken from one of them
        relabelled = None
        if "relabelling" in nest_view.data:
            relabelled = {}
            u_f_is, X_f = parts["u_f"]
            for variant, average in (("averaged", True), ("one_cell", False)):
                G = nest_view.data["relabelling"](average=average)
                G_f = G.createSubMatrix(rows_all, u_f_is)
                GX = G_f.matMult(X_f)
                JGX = J_c.matMult(GX)
                relabelled[variant] = tuple(
                    _filtered(mat.createSubMatrix(vp_is, vp_is), removed, f"relabelling_{variant}_{name}", scale)
                    for name, mat in (("GX", GX), ("J_c_GX", JGX))
                )
                for obj in (G, G_f, GX, JGX):
                    obj.destroy()
        for obj in (E, X, rows_all, cols_all, vp_is, pressure_without_T):
            obj.destroy()
        for _, X_part in parts.values():
            X_part.destroy()
        return result, pieces, relabelled, patches

    def _loop_gain(
        self, condensed_vp, exact_vp, missing, pieces, relabelled, split_rows, terms, contraction, locations=None
    ):
        """The loop gain of Newton's method with each approximation B, in the interface velocity v_i.

        S_B and S_exact = S_B + L are the Schur complements into (v, p), and L, what B leaves out, has
        entries only in the columns of v_i. Near the solution the error of Newton with B contracts by
        S_B^-1 L, whose nonzero eigenvalues are those of K = (S_B^-1 L)[v_i, v_i]: a step of v_i leaves the
        residual L s_(v_i), and the next step answers it with the interface move (S_B^-1 L s)[v_i]. The
        spectral radius of K is then the contraction factor of ``contraction``. L is split into its parts
        through the u_i and u_f columns of C (``_missing_by_term``), each with its own K, and the dominant
        eigenvector x of K is split into the residual and the interface move of each part.

        "demand" is the same with S_exact in place of S_B, for each part and for each (part, term) piece:
        |(S_exact^-1 P)[v_i]|_2 / |P|_2, the interface move per unit residual P[:, v_i] that the exact
        Jacobian makes.

        "relabelling" tests why the u_f part asks for little interface move. If the interior mesh nodes move
        by du_f while the flow in space stays the same, the velocity at each node changes by
        G du_f = grad_x v du_f, and the residual does not change but for the discretisation, so
        C[:, u_f] du_f + J_c[:, v] G du_f = 0. With du_f = -X[u_f] s, the u_f part of L is then
        J_c G X[u_f], which S_exact maps to the relabelling G X[u_f] in v_f alone, with no interface move. G is
        tried with the gradient of v averaged at each node over its cells ("averaged") and taken from one of
        them ("one_cell").

        With ``locations`` (one rank only), the ``NUM_MODES`` eigenvectors x of K of largest |lambda| of each
        approximation are kept: "modes" in its entry gives each one's eigenvalue, its residual L x by part and
        term and by row group, and its response S_B^-1 L x by row group, and ``loop_gain_modes.npz`` in the
        output directory holds the fields themselves with the coordinates of the nodes (``_save_modes``).
        Returns a dict for ``analysis.json``. Collective, but gathers dense columns of v_i on every rank: run
        on one rank."""
        from xfsi_solver.tools.condensation import _lu

        comm = exact_vp.getComm()
        mpi = comm.tompi4py()
        start = exact_vp.getOwnershipRange()[0]
        local = {group: rows - start for group, rows in split_rows.items()}
        v_i_is = PETSc.IS().createGeneral(split_rows["v_i"].astype(PETSc.IntType), comm=comm)
        rows_is = PETSc.IS().createStride(exact_vp.getLocalSize()[0], start, 1, comm=comm)

        def gather(dense):
            array = dense.getDenseArray()
            return {group: np.vstack(mpi.allgather(array[rows])) for group, rows in local.items()}

        def columns(mat):
            """mat[:, v_i] by group of rows, and a dense copy of it to solve with."""
            dense = mat.createSubMatrix(rows_is, v_i_is).convert("dense")
            return gather(dense), dense

        def solve(ksp, mat):
            """(S^-1 mat[:, v_i]) and mat[:, v_i], by group of rows, with ksp solving with S."""
            rhs_groups, rhs = columns(mat)
            solution = rhs.duplicate()
            ksp.matSolve(rhs, solution)
            out = gather(solution)
            for obj in (rhs, solution):
                obj.destroy()
            return out, rhs_groups

        def stacked(groups):
            return np.vstack([groups[group] for group in split_rows])

        def norm2(array):
            return float(np.linalg.norm(array, 2)) if array.size else 0.0

        def spectral_radius(array):
            return float(np.abs(np.linalg.eigvals(array)).max()) if array.size else 0.0

        ksp_exact = _lu(exact_vp)
        demand_cache = {}

        def demand(key, mat):
            """The interface move per unit residual that the exact Jacobian makes, and the norm of the
            residual, of mat[:, v_i]."""
            if key not in demand_cache:
                W, P = solve(ksp_exact, mat)
                P_all = stacked(P)
                demand_cache[key] = {
                    "norm2_L": norm2(P_all),
                    "norm2_move": norm2(W["v_i"]),
                    "demand": norm2(W["v_i"]) / norm2(P_all) if norm2(P_all) > 0 else 0.0,
                    "move_by_group": {group: norm2(W[group]) for group in split_rows},
                }
            return demand_cache[key]

        kept_pressure = [term for term in terms if term != "pressure"] + ["pressure - T"]
        schemes = {
            "J_0": {"u_i": [("u_i", t) for t in terms], "u_f": [("u_f", t) for t in terms]},
            "traction": {"u_i": [("u_i", t) for t in kept_pressure], "u_f": [("u_f", t) for t in kept_pressure]},
            "interface_ale": {"u_f": [("u_f", t) for t in terms]},
        }
        # The corner patches, with no split into parts
        schemes.update({name: {} for name in missing if name not in schemes})
        result = {"n_v_i": int(mpi.allreduce(len(split_rows["v_i"]))), "schemes": {}}
        modes = {}
        relabelling_columns = None
        if locations is not None and relabelled is not None:
            relabelling_columns, dense = columns(relabelled["averaged"][0])
            dense.destroy()
        for name, scheme_parts in schemes.items():
            ksp = _lu(condensed_vp[name])
            W, P = solve(ksp, missing[name])
            K = W["v_i"]
            eigenvalues, vectors = np.linalg.eig(K)
            order = np.argsort(-np.abs(eigenvalues))
            x = vectors[:, order[0]]
            L_x = stacked(P) @ x
            entry = {
                "rho_K": float(np.abs(eigenvalues[order[0]])),
                "contraction": contraction.get(name),
                # all eigenvalues of K, by decreasing |lambda|
                "spectrum": [[float(e.real), float(e.imag)] for e in eigenvalues[order]],
                "eigenvalues": [[float(e.real), float(e.imag)] for e in eigenvalues[order[:8]]],
                "norm2_K": norm2(K),
                "norm2_L": norm2(stacked(P)),
                "demand": demand(("scheme", name), missing[name]),
                "dominant_mode": {
                    "residual": float(np.linalg.norm(L_x)),
                    "residual_by_group": {group: float(np.linalg.norm(P[group] @ x)) for group in split_rows},
                    "move": float(np.linalg.norm(K @ x)),
                },
                "parts": {},
            }
            for part, keys in scheme_parts.items():
                L_part = _sum(pieces[key] for key in keys)
                W_p, P_p = solve(ksp, L_part)
                K_p = W_p["v_i"]
                residual = stacked(P_p) @ x
                entry["parts"][part] = {
                    "rho_K": spectral_radius(K_p),
                    "norm2_K": norm2(K_p),
                    "norm2_L": norm2(stacked(P_p)),
                    "dominant_mode": {
                        "residual": float(np.linalg.norm(residual)),
                        "residual_by_group": {group: float(np.linalg.norm(P_p[group] @ x)) for group in split_rows},
                        "move": float(np.linalg.norm(K_p @ x)),
                    },
                    "demand": demand((name, part), L_part),
                }
                L_part.destroy()
            ksp.destroy()
            if locations is not None:
                X = vectors[:, order[:NUM_MODES]]
                fields = {"eigenvalues": eigenvalues[order[:NUM_MODES]], "x": X}
                for group in split_rows:
                    fields[f"residual_{group}"] = P[group] @ X
                    fields[f"response_{group}"] = W[group] @ X
                if relabelling_columns is not None:
                    fields["relabelling_v_f"] = relabelling_columns["v_f"] @ X
                entry["modes"] = []
                by_term = {}
                for part, keys in scheme_parts.items():
                    for key in keys:
                        piece_columns, dense = columns(pieces[key])
                        dense.destroy()
                        by_term[f"{part}: {key[1]}"] = {
                            group: np.linalg.norm(piece_columns[group] @ X, axis=0) for group in split_rows
                        }
                for k in range(X.shape[1]):
                    entry["modes"].append(
                        {
                            "eigenvalue": [float(fields["eigenvalues"][k].real), float(fields["eigenvalues"][k].imag)],
                            "residual_by_group": {
                                g: float(np.linalg.norm(fields[f"residual_{g}"][:, k])) for g in split_rows
                            },
                            "response_by_group": {
                                g: float(np.linalg.norm(fields[f"response_{g}"][:, k])) for g in split_rows
                            },
                            "residual_by_term": {
                                term: {g: float(norms[g][k]) for g in split_rows} for term, norms in by_term.items()
                            },
                        }
                    )
                    if relabelling_columns is not None:
                        relabelling = fields["relabelling_v_f"][:, k]
                        entry["modes"][-1]["response_v_f_against_relabelling"] = float(
                            np.linalg.norm(fields["response_v_f"][:, k] - relabelling) / np.linalg.norm(relabelling)
                        )
                modes[name] = fields
            result["schemes"][name] = entry

        result["demand_by_term"] = {
            part: {
                term: demand(("piece", part, term), pieces[(part, term)])
                for term in [*terms, "pressure traction T", "pressure - T"]
            }
            for part in ("u_i", "u_f")
        }

        if relabelled is not None:
            L_f = _sum(pieces[("u_f", t)] for t in terms)
            W_f, L_f_cols = solve(ksp_exact, L_f)
            L_f_all = stacked(L_f_cols)
            result["relabelling"] = {}
            relabelling_v_f = {}
        for variant, (GX, JGX) in (relabelled or {}).items():
            JGX_cols, GX_cols = {}, {}
            for out, mat in ((JGX_cols, JGX), (GX_cols, GX)):
                groups, dense = columns(mat)
                out.update(groups)
                dense.destroy()
            relabelling_v_f[variant] = GX_cols["v_f"]
            JGX_all = stacked(JGX_cols)
            result["relabelling"][variant] = {
                # the u_f part of L against J_c G X[u_f], by row group and in all
                "residual": {
                    "all": norm2(L_f_all - JGX_all) / norm2(L_f_all),
                    **{
                        group: norm2(L_f_cols[group] - JGX_cols[group]) / max(norm2(L_f_cols[group]), 1e-300)
                        for group in split_rows
                    },
                    "norm2_L_f": norm2(L_f_all),
                    "norm2_J_c_GX": norm2(JGX_all),
                },
                # the exact Jacobian's answer to it, S_exact^-1 L_f, against G X[u_f]
                "solution": {
                    "norm2_relabelling": norm2(GX_cols["v_f"]),
                    "v_f": norm2(W_f["v_f"] - GX_cols["v_f"]) / norm2(GX_cols["v_f"]),
                    "move_by_group": {group: norm2(W_f[group]) for group in split_rows},
                },
            }
        if relabelled is not None:
            # how far the two gradients differ, on the relabelling of the steps
            result["relabelling"]["averaged_against_one_cell"] = norm2(
                relabelling_v_f["averaged"] - relabelling_v_f["one_cell"]
            ) / norm2(relabelling_v_f["one_cell"])
            L_f.destroy()

        for obj in (ksp_exact, v_i_is, rows_is):
            obj.destroy()
        if modes and mpi.rank == 0:
            self._save_modes(modes, locations)
        return result

    def _save_modes(self, modes, locations):
        """Writes ``loop_gain_modes.npz``: for each approximation and field of ``_loop_gain``'s modes, the array
        "<approximation>/<field>" (rows by the rows of its group, one column per mode), and the node of each
        row of v (with its component) and dof of each row of p, by group, with the coordinates of the nodes
        of V and of the dofs of P."""
        arrays = dict(locations)
        for name, fields in modes.items():
            for field, array in fields.items():
                arrays[f"{name}/{field}"] = array
        np.savez_compressed(self.out_dir / "loop_gain_modes.npz", **arrays)

    def _plot(self, mat, groups, label, title=None):
        if not self.plot:
            return
        from xfsi_solver.tools.matrix_blocks import plot_matrix_blocks

        names = list(groups)
        plot_matrix_blocks(
            mat,
            {label: ([groups[n] for n in names], [LABELS[n] for n in names])},
            title or TITLES[label],
            self.out_dir,
            self.time,
        )

    def _plot_vp(self, mat, rows, label, title):
        if not self.plot:
            return
        from xfsi_solver.tools.matrix_blocks import plot_matrix_blocks

        names = list(rows)
        labels = [f"${n[0]}_{n[2]}$" if "_" in n else f"${n}$" for n in names]
        plot_matrix_blocks(mat, {label: ([rows[n] for n in names], labels)}, title, self.out_dir, self.time)


def contraction(J: PETSc.Mat, J_approx: PETSc.Mat, iterations: int = 60, seed: int = 0) -> float:
    """The spectral radius of I - J_approx^-1 J, the linear contraction factor of Newton's method with
    J_approx in place of J near the solution, by power iteration from a random vector, with J_approx
    solved by MUMPS LU. The dominant eigenvalues may be a complex pair, so the factor is taken over the
    last two iterations, sqrt(|x_k| / |x_(k-2)|). Collective."""
    ksp = PETSc.KSP().create(J.getComm())
    ksp.setOperators(J_approx)
    ksp.setType("preonly")
    ksp.getPC().setType("lu")
    ksp.getPC().setFactorSolverType("mumps")
    ksp.setUp()
    x, y = J.createVecs()
    z = x.duplicate()
    random = PETSc.Random().create(J.getComm())
    random.setSeed(seed)
    x.setRandom(random)
    x.normalize()
    norms = []
    for _ in range(iterations):
        J.mult(x, y)
        ksp.solve(y, z)
        x.axpy(-1.0, z)
        norms.append(x.norm())
        x.scale(1.0 / norms[-1])
    for obj in (ksp, y, z, x, random):
        obj.destroy()
    return float(np.sqrt(norms[-1] * norms[-2]))


class _ApproximateInverseTimesMissing:
    """The shell context of M = J_approx^-1 D, D = J - J_approx, with J_approx solved by MUMPS LU: the
    matrix whose negative multiplies Newton's error in each iteration with J_approx, e_(k+1) = -M e_k."""

    def __init__(self, J: PETSc.Mat, J_approx: PETSc.Mat):
        self.D = J.duplicate(copy=True)
        self.D.axpy(-1.0, J_approx, structure=DIFFERENT)
        self.ksp = PETSc.KSP().create(J.getComm())
        self.ksp.setOperators(J_approx)
        self.ksp.setType("preonly")
        self.ksp.getPC().setType("lu")
        self.ksp.getPC().setFactorSolverType("mumps")
        self.ksp.setUp()
        self.work = J.createVecs()[1]

    def mult(self, mat, x, y):
        self.D.mult(x, self.work)
        self.ksp.solve(self.work, y)

    def multTranspose(self, mat, x, y):
        self.ksp.solveTranspose(x, self.work)
        self.D.multTranspose(self.work, y)

    def release(self):
        # not ``destroy``, which petsc4py calls with the shell matrix when that is destroyed
        for obj in (self.D, self.ksp, self.work):
            obj.destroy()


def iteration_spectrum(J: PETSc.Mat, J_approx: PETSc.Mat, nev: int, tol: float = 1e-10) -> dict:
    """The ``nev`` eigenvalues of largest modulus of M = J_approx^-1 (J - J_approx) on all unknowns, by
    Krylov-Schur (SLEPc) with M applied by MUMPS LU of J_approx, and its spectral norm |M|_2. Newton's
    error obeys e_(k+1) = -M e_k near the solution, so these are, with the opposite sign, the eigenvalues
    of its iteration matrix I - J_approx^-1 J, with no assumption on which unknowns the error is in. The
    norm is that of the raw unknowns, so it depends on their scaling; the eigenvalues do not. Returns the
    eigenvalues by decreasing modulus as [re, im] with their residuals |M x - lambda x| / |lambda|, and
    the norm. Collective."""
    from slepc4py import SLEPc

    context = _ApproximateInverseTimesMissing(J, J_approx)
    M = PETSc.Mat().createPython(J.getSizes(), context, comm=J.getComm())
    M.setUp()
    eps = SLEPc.EPS().create(J.getComm())
    eps.setOperators(M)
    eps.setProblemType(SLEPc.EPS.ProblemType.NHEP)
    eps.setType(SLEPc.EPS.Type.KRYLOVSCHUR)
    eps.setWhichEigenpairs(SLEPc.EPS.Which.LARGEST_MAGNITUDE)
    eps.setDimensions(nev=nev)
    eps.setTolerances(tol=tol, max_it=1000)
    eps.solve()
    values, errors = [], []
    for k in range(eps.getConverged()):
        values.append(complex(eps.getEigenvalue(k)))
        errors.append(float(eps.computeError(k, SLEPc.EPS.ErrorType.RELATIVE)))
    order = np.argsort(-np.abs(values), kind="stable")
    result = {
        "eigenvalues": [[values[k].real, values[k].imag] for k in order],
        "relative_errors": [errors[k] for k in order],
        "iterations": eps.getIterationNumber(),
        "norm2": norm2(M),
    }
    for obj in (eps, M):
        obj.destroy()
    context.release()
    return result


def displacement_extension(nest_view: NestView, J: PETSc.Mat, drop_tol: float = 1e-14) -> tuple[PETSc.IS, PETSc.Mat]:
    """X = A^-1 B, with A = J[E, E] and B = J[E, v], E the displacement dofs (u_s, u_int, u_f): the
    displacement increments as functions of the increment of v through the displacement rows, the solid
    kinematic relation and the mesh equation, with the opposite sign. It is what ``condense_schur``
    forms for the exact Schur complement into (v, p), computed the same way (MUMPS LU of A on the columns
    of B with entries, the entries below ``drop_tol`` times the largest dropped), and S = D - C X for
    any J with these displacement rows and (v, p) x E block C. Returns E and X, |E| x n, its rows in the
    layout of J[E, E] and its columns those of J. Collective."""
    from xfsi_solver.tools.condensation import _lu, _nonzero_columns

    comm = J.getComm()
    index_sets = dict(zip(nest_view.names, nest_view.index_sets, strict=True))
    E = PETSc.IS().createGeneral(
        np.sort(np.concatenate([index_sets[g].getIndices() for g in ("u_s", "u_int", "u_f")])).astype(PETSc.IntType),
        comm=comm,
    )
    A = J.createSubMatrix(E, E)
    B = J.createSubMatrix(E, index_sets["v"])
    # The column of J at each column of B, which numbers the columns of v contiguously by rank
    v_columns = np.concatenate(comm.tompi4py().allgather(index_sets["v"].getIndices()))
    ksp = _lu(A)
    rows = PETSc.IS().createStride(B.getLocalSize()[0], B.getOwnershipRange()[0], 1, comm=comm)
    cols = _nonzero_columns(B)
    B_dense = B.createSubMatrix(rows, cols).convert("dense")
    X_dense = B_dense.duplicate()
    ksp.matSolve(B_dense, X_dense)
    values = X_dense.getDenseArray(readonly=False)
    largest = comm.tompi4py().allreduce(np.abs(values).max(initial=0.0), op=MPI.MAX)
    values[np.abs(values) < drop_tol * largest] = 0.0
    X_dense.assemble()
    X_sparse = X_dense.convert("aij", out=PETSc.Mat())
    num_cols = cols.getLocalSize()
    Q = PETSc.Mat().createAIJ(
        ((num_cols, None), (J.getLocalSize()[1], None)),
        csr=(np.arange(num_cols + 1, dtype=PETSc.IntType), v_columns[cols.getIndices()], np.ones(num_cols)),
        comm=comm,
    )
    X = X_sparse.matMult(Q)
    for obj in (A, B, ksp, rows, cols, B_dense, X_dense, X_sparse, Q):
        obj.destroy()
    return E, X


def norm2(mat: PETSc.Mat, iterations: int = 200, rtol: float = 1e-8, seed: int = 0) -> float:
    """The spectral norm of ``mat``, its largest singular value, by power iteration on mat^T mat from a
    random vector, until it changes by less than ``rtol``. Collective."""
    x, y = mat.createVecs()
    random = PETSc.Random().create(mat.getComm())
    random.setSeed(seed)
    x.setRandom(random)
    x.normalize()
    sigma = 0.0
    for _ in range(iterations):
        mat.mult(x, y)
        mat.multTranspose(y, x)
        previous, sigma = sigma, np.sqrt(x.norm())
        if sigma == 0.0:
            break
        x.normalize()
        if abs(sigma - previous) <= rtol * sigma:
            break
    for obj in (x, y, random):
        obj.destroy()
    return float(sigma)


def _relative(a: PETSc.Mat, b: PETSc.Mat) -> float:
    difference = a.duplicate(copy=True)
    difference.axpy(-1.0, b, structure=DIFFERENT)
    result = difference.norm() / b.norm()
    difference.destroy()
    return result


def _benchmark_parameters(args) -> dict:
    """The solver arguments of ``args.benchmark``, none for the solver's defaults, and
    ``theta_weighted_ale``."""
    options = {"theta_weighted_ale": args.theta_weighted_ale}
    if args.benchmark is None:
        return options
    from xfsi_solver.component_benchmarks.benchmark_parameters import FSI_parameters

    parameters = FSI_parameters[args.benchmark]
    return options | {name: parameters[name] for name in ("rho_s", "nu_s", "mu_s", "rho_f", "nu_f", "U_bar")}


def run(args) -> None:
    from xfsi_solver.solvers.fsi2_harmonic_fulljacobian_initialguess import solve

    out_dir = Path(args.out_dir)
    comm = MPI.COMM_WORLD
    if comm.rank == 0:
        out_dir.mkdir(parents=True, exist_ok=True)
    comm.barrier()
    analysis = Analysis(
        out_dir,
        args.condense_solid,
        plot=not args.no_plots,
        pressure_shift=args.pressure_shift,
        corner_patches=args.corner_patches,
        iteration_spectrum=args.iteration_spectrum,
        spectrum_only=args.spectrum_only,
    )
    # The time of the state after the step, for the plot titles
    analysis.time = args.t0 + args.dt
    solve(
        mesh_path=args.mesh,
        T=args.t0 + args.dt,
        dt_val=args.dt,
        output_path=str(out_dir / "run.bp"),
        output_path_p=str(out_dir / "run_p.bp"),
        qoi_path=str(out_dir / "qoi.txt"),
        newton_log_path=str(out_dir / "newton.txt"),
        initial_state_dir=args.initial_state_dir,
        move_reference_domain=args.initial_state_dir is not None,
        condense_solid=args.condense_solid,
        outlet_pressure=args.outlet_pressure,
        jacobian_callback=analysis,
        plot_matrices=True,
        plot_matrices_dir=str(out_dir / "solver"),
        **_benchmark_parameters(args),
    )
    if comm.rank == 0:
        result = {
            "mesh": args.mesh,
            "initial_state_dir": args.initial_state_dir,
            "dt": args.dt,
            "t": args.t0 + args.dt,
            "benchmark": args.benchmark,
            "theta_weighted_ale": args.theta_weighted_ale,
            "outlet_pressure": args.outlet_pressure,
            "pressure_shift": args.pressure_shift,
            **analysis.result,
        }
        (out_dir / "analysis.json").write_text(json.dumps(result, indent=1))
        print(f"Wrote {out_dir / 'analysis.json'}")


NEWTON_VARIANTS = ("full", "J_0", "traction", "interface_ale")


class DennisMore:
    """A ``jacobian_callback`` that makes Newton solve with the Jacobian ``variant`` ("full", "J_0",
    "traction" or "interface_ale"), made from the full Jacobian J_c at each iterate as ``Analysis``
    makes it, and measures at each step s_k = x_(k+1) - x_k the action on s_k of what each
    approximation leaves out of J_c at x_k, D = J_c - B: D s_k, all of the approximations on the same
    steps, those of ``variant``.

    By the Dennis-More characterisation, what matters for Newton with B in place of J is not D but its
    action on the steps: the residual after the step is F(x_k + s_k) = F_k + J_c s_k + O(|s_k|^2) =
    D s_k + O(|s_k|^2), since B s_k = -F_k, so |D s_k| / |F_k| is the linear part of the residual
    reduction of the step. D lies in the (v, p) x displacement columns, and the displacement rows hold
    exactly after each step, so D s_k depends only on the step of the interface velocity v_i: it is
    the difference of the Schur complements into (v, p) applied to s_k.

    Each record holds the time step and Newton iteration, |F_k| and |F_(k+1)|, the norms of s_k by
    group, |J_c s_k|, and for each approximation |D s_k| by row group (v_s, v_i, v_f, p) and, as a
    check, its difference from the sum of the terms; and for each term of C (``FLUID_ALE_TERMS``,
    with the pressure traction T and the pressure term without it) the norms by row group of its
    action through the u_i columns and through the u_f columns. Each record also holds the norms by group of
    the exact Newton step on the same residual, z_k = -J_c^-1 F_k (MUMPS LU of J_c at x_k), as
    "newton_step", and of s_k - z_k as "step_error": how far B moves each group against how far J_c would,
    for the same residual. Collective."""

    def __init__(self, variant: str):
        if variant not in NEWTON_VARIANTS:
            raise ValueError(f"variant must be one of {NEWTON_VARIANTS}, not {variant!r}")
        self.variant = variant
        self.records = []
        self.pending = None
        self.step = 0
        self.groups = None

    def _setup(self, snes: PETSc.SNES, nest_view: NestView) -> None:
        index_sets = dict(zip(nest_view.names, nest_view.index_sets, strict=True))
        start = nest_view.mat.getOwnershipRange()[0]
        v = index_sets["v"].getIndices()
        v_s, v_i = (np.sort(nest_view.data["v_rows"][g]) for g in ("u_s", "u_int"))
        v_f = np.setdiff1d(v, np.concatenate([v_s, v_i]))
        local = {
            "v_s": v_s,
            "v_i": v_i,
            "v_f": v_f,
            "p": index_sets["p"].getIndices(),
            "u_s": index_sets["u_s"].getIndices(),
            "u_i": index_sets["u_int"].getIndices(),
            "u_f": index_sets["u_f"].getIndices(),
        }
        self.groups = {name: indices - start for name, indices in local.items()}
        self.fluid_rows = np.concatenate([index_sets["v"].getIndices(), index_sets["p"].getIndices()])
        self.displacement = np.concatenate([local[g] for g in ("u_s", "u_i", "u_f")])
        self.u_f = local["u_f"]
        snes.setMonitor(self._monitor)

    def __call__(self, snes: PETSc.SNES, nest_view: NestView) -> None:
        if self.groups is None:
            self._setup(snes, nest_view)
        self._discard()
        J = nest_view.mat
        pending = {
            "iteration": snes.getIterationNumber(),
            "x": snes.getSolution().copy(),
            "F": snes.getFunction()[0].norm(),
            "J_c": J.duplicate(copy=True),
            "C": {name: m.duplicate(copy=True) for name, m in nest_view.data["fluid_ale"].assemble().items()},
            "T": nest_view.data["pressure_traction"].assemble()["pressure traction"].duplicate(copy=True),
        }
        # The exact Newton step on the same residual
        from xfsi_solver.tools.condensation import _lu

        ksp = _lu(pending["J_c"])
        F = snes.getFunction()[0].copy()
        F.scale(-1.0)
        pending["z"] = F.duplicate()
        ksp.solve(F, pending["z"])
        for obj in (ksp, F):
            obj.destroy()
        if self.variant in ("J_0", "traction"):
            zero_entries(J, self.fluid_rows, self.displacement)
            if self.variant == "traction":
                J.axpy(1.0, pending["T"], structure=PETSc.Mat.Structure.SUBSET_NONZERO_PATTERN)
        elif self.variant == "interface_ale":
            zero_entries(J, self.fluid_rows, self.u_f)
        nest_view.update()
        self.pending = pending

    def _discard(self) -> None:
        if self.pending is not None:
            pending = self.pending
            for obj in (pending["x"], pending["J_c"], *pending["C"].values(), pending["T"], pending["z"]):
                obj.destroy()
            self.pending = None

    def _norms(self, vec: PETSc.Vec, names) -> dict:
        comm = vec.getComm().tompi4py()
        a = vec.array_r
        return {name: float(np.sqrt(comm.allreduce(float(np.sum(a[self.groups[name]] ** 2))))) for name in names}

    def _masked(self, vec: PETSc.Vec, names) -> PETSc.Vec:
        out = vec.duplicate()
        out.set(0.0)
        for name in names:
            out.array[self.groups[name]] = vec.array_r[self.groups[name]]
        return out

    def _monitor(self, snes: PETSc.SNES, its: int, fnorm: float) -> None:
        if its == 0:
            self.step += 1
            self._discard()
            return
        if self.pending is None:
            return
        pending = self.pending
        rows = ("v_s", "v_i", "v_f", "p")
        s = snes.getSolution().copy()
        s.axpy(-1.0, pending["x"])
        s_i, s_f = self._masked(s, ["u_i"]), self._masked(s, ["u_f"])
        y = s.duplicate()
        record = {
            "step": self.step,
            "iteration": pending["iteration"],
            "F": pending["F"],
            "F_next": float(fnorm),
            "s": {"all": s.norm(), **self._norms(s, ("v_s", "v_i", "v_f", "p", "u_s", "u_i", "u_f"))},
        }
        pending["J_c"].mult(s, y)
        record["J_c_s"] = y.norm()
        # The action of each term through the u_i and the u_f columns
        terms = dict(pending["C"])
        terms["pressure traction T"] = pending["T"]
        actions = {}
        for term, mat in terms.items():
            for part, s_part in (("u_i", s_i), ("u_f", s_f)):
                a = s.duplicate()
                mat.mult(s_part, a)
                actions[(part, term)] = a
        pressure_without_T = {}
        for part in ("u_i", "u_f"):
            a = actions[(part, "pressure")].copy()
            a.axpy(-1.0, actions[(part, "pressure traction T")])
            pressure_without_T[(part, "pressure - T")] = a
        actions |= pressure_without_T
        record["terms"] = {
            part: {term: self._norms(actions[(part, term)], rows) for term in (*terms, "pressure - T")}
            for part in ("u_i", "u_f")
        }

        def total(keys):
            out = s.duplicate()
            out.set(0.0)
            for key in keys:
                out.axpy(1.0, actions[key])
            return out

        C_names = list(pending["C"])
        D_s = {
            "J_0": total([(part, t) for part in ("u_i", "u_f") for t in C_names]),
            "traction": total(
                [(part, t) for part in ("u_i", "u_f") for t in C_names if t != "pressure"]
                + [(part, "pressure - T") for part in ("u_i", "u_f")]
            ),
            "interface_ale": total([("u_f", t) for t in C_names]),
        }
        # D s from J_c itself, its (v, p) rows in the displacement columns, against the sum of the terms
        s_u = self._masked(s, ["u_s", "u_i", "u_f"])
        pending["J_c"].mult(s_u, y)
        direct = self._masked(y, rows)
        record["D_s"] = {}
        for name, vec in D_s.items():
            entry = {"all": vec.norm(), **self._norms(vec, rows)}
            if name == "J_0":
                check = direct.copy()
                check.axpy(-1.0, vec)
                entry["check"] = check.norm() / direct.norm()
                check.destroy()
            record["D_s"][name] = entry
        # B s for the variant, which is -F_k with an exact linear solve
        pending["J_c"].mult(s, y)
        if self.variant != "full":
            y.axpy(-1.0, D_s[self.variant])
        record["B_s"] = y.norm()
        groups = ("v_s", "v_i", "v_f", "p", "u_s", "u_i", "u_f")
        z = pending["z"]
        record["newton_step"] = {"all": z.norm(), **self._norms(z, groups)}
        error = s.copy()
        error.axpy(-1.0, z)
        record["step_error"] = {"all": error.norm(), **self._norms(error, groups)}
        error.destroy()
        self.records.append(record)
        for obj in (s, s_i, s_f, s_u, y, direct, *actions.values(), *D_s.values()):
            obj.destroy()
        self._discard()


def run_newton(args) -> None:
    """``--steps`` steps with Newton on the Jacobian ``args.newton_variant``, with the Newton log only, or
    with ``args.dennis_more`` the Jacobian made from the full one by ``DennisMore``, whose records go to
    ``dennis_more.json``, also when Newton fails."""
    from xfsi_solver.tools.condensation import J_0_jacobian_hook

    out_dir = Path(args.out_dir)
    if MPI.COMM_WORLD.rank == 0:
        out_dir.mkdir(parents=True, exist_ok=True)
    MPI.COMM_WORLD.barrier()
    if args.dennis_more:
        dennis_more = DennisMore(args.newton_variant)
        options = {"jacobian_callback": dennis_more}
    else:
        options = {
            "full": {},
            "J_0": {"jacobian_callback": J_0_jacobian_hook},
            "traction": {"interface_pressure_traction_jacobian": True},
            "interface_ale": {"interface_ale": True},
        }[args.newton_variant]
    try:
        _solve_newton(args, out_dir, options)
    finally:
        if args.dennis_more and MPI.COMM_WORLD.rank == 0:
            result = {
                "variant": args.newton_variant,
                "outlet_pressure": args.outlet_pressure,
                "dt": args.dt,
                "t0": args.t0,
                "records": dennis_more.records,
            }
            (out_dir / "dennis_more.json").write_text(json.dumps(result, indent=1))
            print(f"Wrote {out_dir / 'dennis_more.json'}")


def _solve_newton(args, out_dir: Path, options: dict) -> None:
    from xfsi_solver.solvers.fsi2_harmonic_fulljacobian_initialguess import solve

    solve(
        mesh_path=args.mesh,
        T=args.t0 + args.steps * args.dt,
        dt_val=args.dt,
        output_path=str(out_dir / "run.bp"),
        output_path_p=str(out_dir / "run_p.bp"),
        qoi_path=str(out_dir / "qoi.txt"),
        newton_log_path=str(out_dir / "newton.txt"),
        initial_state_dir=args.initial_state_dir,
        move_reference_domain=args.initial_state_dir is not None,
        condense_solid=True,
        outlet_pressure=args.outlet_pressure,
        snes_atol=args.snes_atol,
        snes_rtol=0.0,
        snes_stol=0.0,
        snes_max_it=args.snes_max_it,
        **options,
        **_benchmark_parameters(args),
    )


def summarize(directories, out_dir: Path) -> None:
    """Plot what each approximation leaves out of the exact condensed Jacobian against the outlet
    pressure, and the blocks of the terms of C at each pressure, from the ``analysis.json`` of the runs
    in ``directories``."""
    import matplotlib.pyplot as plt

    results = [json.loads((Path(d) / "analysis.json").read_text()) for d in directories]
    results = [r for r in results if r["condense_solid"]]
    for r in results:
        r["mean_pressure"] = r["outlet_pressure"] + r.get("pressure_shift", 0.0)
    results = sorted(results, key=lambda r: r["mean_pressure"])
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    pressures = np.array([r["mean_pressure"] for r in results]) / 1e3
    colors = {"J_0": "#c2410c", "traction": "#2563eb", "interface_ale": "#059669"}
    names = {"J_0": "$J_0$", "traction": "$J_0$ + traction", "interface_ale": "interface ALE"}

    xlabel = (
        "mean pressure shift (kPa)" if any(r.get("pressure_shift", 0.0) for r in results) else "outlet pressure (kPa)"
    )
    styles = {"J_0": "o-", "traction": "s--", "interface_ale": "^-"}
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.2))
    for name in APPROXIMATIONS:
        axes[0].plot(
            pressures, [r["contraction"][name] for r in results], styles[name], color=colors[name], label=names[name]
        )
    axes[0].set_title(r"Newton contraction factor $\rho(I - J_{approx}^{-1} J)$")
    for ax, (key, label) in zip(axes[1:], (("v,v", "(v, v) block"), ("p,v", "(p, v) block")), strict=True):
        for name in APPROXIMATIONS:
            values = [r["missing_from_exact"][name][key]["norm"] / r["exact_vp"]["norm"] for r in results]
            ax.plot(pressures, values, styles[name], color=colors[name], label=names[name])
        ax.set_title(f"Left out of the exact Jacobian, {label}")
        ax.set_ylabel(r"$\|S_{exact} - S\|_F \,/\, \|S_{exact}\|_F$")
    for ax in axes:
        ax.set_yscale("log")
        ax.set_xlabel(xlabel)
        ax.grid(True, which="both", alpha=0.3)
    axes[0].legend()
    axes[2].text(
        0.02,
        0.02,
        "the traction terms leave the mass rows as $J_0$ does",
        transform=axes[2].transAxes,
        fontsize="small",
    )
    fig.tight_layout()
    fig.savefig(out_dir / "left_out_against_pressure.png", dpi=200)
    plt.close(fig)

    # The blocks of the terms of C against the pressure: the momentum terms in the rows of v, the mass term
    # in those of p, in the columns of u_i and of u_f.
    term_colors = {
        "fluid inertia": "#9ca3af",
        "mesh transport": "#7c3aed",
        "fluid convection": "#d97706",
        "fluid viscous": "#0891b2",
        "pressure": "#c2410c",
        "pressure traction T": "#2563eb",
        "pressure - T": "#16a34a",
        "mass": "#111827",
    }
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.5), sharey=True)
    for ax, column in zip(axes, ("u_i", "u_f"), strict=True):
        for name, color in term_colors.items():
            row = "p" if name == "mass" else "v"
            values = np.array([r["terms"][name][f"{row},{column}"] for r in results])
            if values.max() < 1e-10:
                continue
            style = "--" if name in ("pressure traction T", "mass") else "-"
            ax.plot(pressures, values, style, marker="o", ms=3, color=color, label=f"{name} ({row} rows)")
        ax.set_yscale("log")
        ax.set_xlabel(xlabel)
        ax.set_title(f"Fluid ALE derivative C by term, columns of ${column}$")
        ax.grid(True, which="both", alpha=0.3)
    axes[0].set_ylabel("Frobenius norm of the block")
    axes[0].legend(fontsize="small")
    fig.tight_layout()
    fig.savefig(out_dir / "fluid_ale_terms.png", dpi=200)
    plt.close(fig)
    print(f"Wrote {out_dir / 'left_out_against_pressure.png'} and {out_dir / 'fluid_ale_terms.png'}")


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--mesh", default="data/meshes/fsi2/mesh_sec.xdmf")
    parser.add_argument("--initial-state-dir", default="output/snapshots/fsi2_simplified/t16.0000")
    parser.add_argument("--t0", type=float, default=16.0, help="the time of the initial state, for the titles")
    parser.add_argument("--dt", type=float, default=0.0025)
    parser.add_argument("--outlet-pressure", type=float, default=0.0)
    parser.add_argument("--pressure-shift", type=float, default=0.0)
    parser.add_argument(
        "--benchmark", choices=("FSI1", "FSI2", "FSI3"), help="the parameters of this benchmark of Turek and Hron"
    )
    parser.add_argument(
        "--spectrum-only",
        action="store_true",
        help="with --iteration-spectrum, skip the condensations and the loop gain K, for large meshes",
    )
    parser.add_argument(
        "--theta-weighted-ale",
        action="store_true",
        help="theta-weight the mesh transport and the pressure geometry, as fsi2_simplified does",
    )
    parser.add_argument(
        "--iteration-spectrum",
        type=int,
        default=0,
        metavar="N",
        help="also compute the N largest eigenvalues of J_approx^-1 (J - J_approx) on all unknowns",
    )
    parser.add_argument(
        "--corner-patches",
        type=float,
        nargs="+",
        default=(),
        metavar="R",
        help="radii in metres of the patches of interior nodes around the tip corners on which C is kept",
    )
    parser.add_argument("--no-condense-solid", dest="condense_solid", action="store_false")
    parser.add_argument("--no-plots", action="store_true")
    parser.add_argument("--out-dir", required=True)
    parser.add_argument("--summarize", nargs="+", metavar="DIR")
    parser.add_argument("--newton-variant", choices=NEWTON_VARIANTS)
    parser.add_argument("--steps", type=int, default=3)
    parser.add_argument("--snes-atol", type=float, default=1e-10)
    parser.add_argument("--snes-max-it", type=int, default=30)
    parser.add_argument(
        "--dennis-more", action="store_true", help="with --newton-variant, measure the steps (``DennisMore``)"
    )
    args = parser.parse_args()
    if args.summarize:
        summarize(args.summarize, args.out_dir)
    elif args.newton_variant:
        run_newton(args)
    else:
        run(args)


if __name__ == "__main__":
    main()
