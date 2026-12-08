#!/bin/bash
# The approximate Jacobians of fsi2_simplified (J_0, J_0 with the interface pressure traction terms, and
# interface ALE) as condensations of the full Jacobian of fsi2_harmonic_fulljacobian_initialguess, by
# xfsi_solver.scripts.interface_condensation_fsi2_harmonic, in the groups (v, p), u_s, u_i, u_f, at
# several outlet pressures, on mesh_sec from a developed fsi2_simplified state:
#
#   analysis/P<P0>/    one step with the full Jacobian, the matrices, their condensations, the exact
#                      condensation of all displacements, the contraction factors, analysis.json, and
#                      spy and block norm plots at PLOT_PRESSURES (one rank each, so the spy plots
#                      keep the mesh order within each group)
#   analysis/full_P0/  the Jacobian without the solid condensed in UFL, at P0 = 0
#   shift/P<P>/        the analysis at the state of P0 = 0 with P added to the pressure everywhere, which
#                      isolates the mean pressure (an outlet pressure applied at once leaves a pressure
#                      gradient of its size in the first step, and reaches the interface only in part);
#                      plotted at SHIFT_PLOT_PRESSURES
#   newton/<variant>_P<P0>/  STEPS steps with Newton on each Jacobian, to snes_atol 1e-10
#   dennis_more/<variant>_P<P0>/  the same with the Jacobian made from the full one at each iterate, and the
#                      action of what each approximation leaves out on the steps (--dennis-more), at
#                      DENNIS_MORE_PRESSURES
#   summary/, summary_shift/  the contraction factors and the parts each approximation leaves out
#                      against the outlet pressure or the shift, and the terms of C
#
# Every run is one rank, and they run at once: with the defaults 14 analysis, 12 Newton and 12 Dennis-More
# runs, so 38 cores, and about 3 GB per analysis run for the exact condensation. The solvers run from the
# source of COMMIT, exported into a temporary directory, so the results stay tied to it. The mesh and the start
# state are read from the checkout. OUT_DIR, by default output/interface_condensation/<short hash>/, must
# not exist. Run it on a workstation from anywhere, detached for a run longer than a few minutes:
#
#   setsid nohup jobs/fsi2_interface_condensation.sh > output/logs/interface_condensation.txt 2>&1 &
#
# Harmonic mesh motion from this state inverts the fluid mesh within about 10 steps, so keep STEPS small.
# An empty pressure list, such as NEWTON_PRESSURES="", leaves out those runs.

set -euo pipefail

REPO=$(cd "$(dirname "$0")/.." && pwd)
COMMIT=${COMMIT:-HEAD}
COMMIT=$(git -C "$REPO" rev-parse --verify "$COMMIT^{commit}")
OUT_DIR=${OUT_DIR:-$REPO/output/interface_condensation/${COMMIT:0:7}}
MESH=${MESH:-$REPO/data/meshes/fsi2/mesh_sec.xdmf}
INITIAL_STATE=${INITIAL_STATE:-$REPO/output/snapshots/fsi2_simplified/t16.0000}
T0=${T0:-16.0}
PLOT_PRESSURES=${PLOT_PRESSURES-0 11200 89600}
OTHER_PRESSURES=${OTHER_PRESSURES-2800 5600 22400 44800}
NEWTON_PRESSURES=${NEWTON_PRESSURES-0 11200 89600}
SHIFT_PLOT_PRESSURES=${SHIFT_PLOT_PRESSURES-11200 89600}
SHIFT_PRESSURES=${SHIFT_PRESSURES-2800 5600 22400 44800}
DENNIS_MORE_PRESSURES=${DENNIS_MORE_PRESSURES-0 11200 89600}
STEPS=${STEPS:-3}

[[ -f $MESH ]] || { echo "Mesh $MESH not found" >&2; exit 1; }
[[ -d $INITIAL_STATE ]] || { echo "No start state in $INITIAL_STATE" >&2; exit 1; }
if [[ -e $OUT_DIR ]]; then
    echo "$OUT_DIR exists; remove it or choose another OUT_DIR" >&2
    exit 1
fi
WORK_DIR=$(mktemp -d)
trap 'rm -rf "$WORK_DIR"' EXIT
trap 'exit 1' INT TERM HUP
git -C "$REPO" archive "$COMMIT" src | tar -x -C "$WORK_DIR"
mkdir -p "$OUT_DIR/logs"
{
    echo "=== $(hostname), $(date -Iseconds)"
    git -C "$REPO" log -1 --format="%H %s" "$COMMIT"
    echo "mesh: $MESH"
    echo "start state: $INITIAL_STATE (t0 = $T0)"
} | tee "$OUT_DIR/run_info.txt"

export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 PYTHONPATH=$WORK_DIR/src
cd "$REPO"
run() {
    local name=$1
    shift
    conda run --no-capture-output -n fenicsx-env "$REPO/.venv/bin/python" -u \
        -m xfsi_solver.scripts.interface_condensation_fsi2_harmonic \
        --mesh "$MESH" --initial-state-dir "$INITIAL_STATE" --t0 "$T0" "$@" > "$OUT_DIR/logs/$name.txt" 2>&1 \
        || { echo "Run $name failed; the end of its log:" >&2; tail -n 20 "$OUT_DIR/logs/$name.txt" >&2; return 1; }
}
pids=()
for P in $PLOT_PRESSURES; do
    run "analysis_P$P" --outlet-pressure "$P" --out-dir "$OUT_DIR/analysis/P$P" & pids+=($!)
done
for P in $OTHER_PRESSURES; do
    run "analysis_P$P" --outlet-pressure "$P" --no-plots --out-dir "$OUT_DIR/analysis/P$P" & pids+=($!)
done
for P in $SHIFT_PLOT_PRESSURES; do
    run "shift_P$P" --pressure-shift "$P" --out-dir "$OUT_DIR/shift/P$P" & pids+=($!)
done
for P in $SHIFT_PRESSURES; do
    run "shift_P$P" --pressure-shift "$P" --no-plots --out-dir "$OUT_DIR/shift/P$P" & pids+=($!)
done
run analysis_full_P0 --no-condense-solid --out-dir "$OUT_DIR/analysis/full_P0" & pids+=($!)
for P in $NEWTON_PRESSURES; do
    for V in full J_0 traction interface_ale; do
        run "newton_${V}_P$P" --newton-variant "$V" --steps "$STEPS" --outlet-pressure "$P" \
            --out-dir "$OUT_DIR/newton/${V}_P$P" & pids+=($!)
    done
done
for P in $DENNIS_MORE_PRESSURES; do
    for V in full J_0 traction interface_ale; do
        run "dennis_more_${V}_P$P" --newton-variant "$V" --dennis-more --steps "$STEPS" --outlet-pressure "$P" \
            --snes-max-it 100 --out-dir "$OUT_DIR/dennis_more/${V}_P$P" & pids+=($!)
    done
done
failed=0
for pid in "${pids[@]}"; do
    wait "$pid" || failed=1
done
[[ $failed == 0 ]] || { echo "Some runs failed" >&2; exit 1; }
run summary --summarize "$OUT_DIR"/analysis/P* --out-dir "$OUT_DIR/summary"
if [[ -d $OUT_DIR/shift && -d $OUT_DIR/analysis/P0 ]]; then
    run summary_shift --summarize "$OUT_DIR"/analysis/P0 "$OUT_DIR"/shift/P* --out-dir "$OUT_DIR/summary_shift"
fi
echo "Done: $OUT_DIR"
