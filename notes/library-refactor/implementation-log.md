# Library refactor: implementation log

Working log of branch `library_refactor` (from `restricted` at c64ddb3). Delete before merging; the
conclusions go to the knowledge library's inbox under the topic `fsi-library-refactor`.

## Goal

A shared core in `xfsi_solver/fsi/` used by `fsi2_simplified`, `threeDfsi_simplified` and `fsi2_incompressible`:
`FSIDomain`, `FSIFields`, `FSIForms` with fluid and solid models, `DisplacementUpdate`, `FSINewtonSolver` with
`NewtonOptions`, `run_time_loop`, and benchmark modules for FSI2 and the 3d benchmark. The matrix-free exact
Jacobian moves to a research module. aneurism-fsi is out of scope and is not touched.

## Decisions (from the user, 2026-12-04)

- The incompressible solid is a model in `FSIForms`; `u_s_condensed` is internal to the forms.
- `DisplacementUpdate` (not `KinematicUpdate`): the kinematic u_s update and the ALE u_f update.
- `FSINewtonSolver` sets up all its hooks from options.
- `interface_ale` stays public; the exact Jacobian is internal, research only.
- Natural boundary terms take a required measure from the application.
- `DisplacementUpdate.extend()` uses the mesh motion's own KSP, direct or iterative, as `mesh_motion_options` sets.

## Verification

A harness, `notes/library-refactor/refs.py` (references kept untracked in `output/library_refactor_refcheck/`), runs 16 configurations (8 fsi2_simplified, 4
fsi2_incompressible, 2 research modes of `incompressible_pressure_fsi2`, 2 threeDfsi_simplified on 4 ranks) and
compares QoI files, Newton logs (without the wall time), the returned statistics and the printed summary.
Two runs of the unchanged code are identical, except the 3d statistics (det F range), which differ by 2e-16
relative (MUMPS on 4 ranks).

## Log

## 2026-12-04 evening: paused (workstation handed over)

Done, uncommitted in this worktree:
- fsi2_incompressible ported (build_problem + solve); scripts/incompressible_pressure_fsi2.py gets run_mode,
  exact Jacobian only via xfsi_solver.research.exact_jacobian.
- Harness (scratchpad refcheck, new2): all 8 s_* and both t_* IDENTICAL to ref_a; i_* and r_* agree to
  print precision except solid_area_change at ~1e-17 absolute (round-off), same Newton iteration counts,
  recorder norms to 3e-14. Summary text differences: "Solid:" -> "Solid material:", added Range of J line,
  fewer blank lines between steps.
- taylor_green_ale, test_fsi_forms (rewritten, + Stokes, MR3 coefficient checks, incompressible model),
  test_interface_pressure_traction adapted; those three files pass.
- Lint clean on new code.

Remaining: test_fsi2_simplified (qoi monkeypatch ~l.588), test_fsi2_incompressible (jacobian_blocks
monkeypatch -> xfsi_solver.fsi.newton), test_incompressible_pressure_fsi2; new unit tests for domain,
fields, displacement (extend), NewtonOptions; fast + slow suites; commit sequence; library inbox entries
(topic fsi-library-refactor); delete notes/; final report.
