#!/bin/bash -l
# Run the FSI2i benchmark (FSI2 with an incompressible Mooney-Rivlin solid, Wichrowski et al. 2023) with
# xfsi_solver.solvers.fsi2_incompressible.solve() on one eX3 node, with the settings of the solver's main():
# mesh_sec_solid2x, dt = 0.0025 up to t = 15, interface ALE on the momentum rows, MUMPS LU.
#
#   sbatch jobs/fsi2_incompressible.sh
#
# The arguments of solve() are set below. Each can be overridden at submission without editing this file:
#   sbatch --export=ALL,RESTART=True jobs/fsi2_incompressible.sh
#   sbatch --export=ALL,RUN_NAME=fsi2_incompressible_short,T=0.1 jobs/fsi2_incompressible.sh
# Values are inserted as Python expressions: True/False, None, numbers or arithmetic.
#
# The run directory RUN_DIR holds the QoIs, the Newton log, the checkpoints and a record of the code version and
# arguments. The QoIs are not plotted here: plot_incompressible_qois in xfsi_solver.scripts.plot_qois draws them
# against the reference ranges of Wichrowski et al. from a copy of the QoI file.
#SBATCH -J fsi2-incompressible
#SBATCH -p defq
#SBATCH -N 1
#SBATCH --ntasks=16
#SBATCH --hint=nomultithread
#SBATCH -o /home/hellanottar/xfsi/logs/%x_%j.txt

# FEniCSx and PETSc come from the Spack environment fenicsx-v011-25112026, as in jobs/threeDfsi_c0ip.sh,
# which describes it. Before set -u, since the Spack shell setup may read unset variables
module use /cm/shared/spack-modules/modulefiles
module load spack
spack env activate fenicsx-v011-25112026

set -euo pipefail

REPO=/home/hellanottar/code/xfsi_solver
RUNS=/home/hellanottar/xfsi/runs
RUN_NAME=${RUN_NAME:-fsi2_incompressible}
RUN_DIR=$RUNS/$RUN_NAME

# Arguments of solve()
MESH=${MESH:-$REPO/data/meshes/fsi2/mesh_sec_solid2x.xdmf}
T=${T:-15.0}
DT=${DT:-0.0025}
CHECKPOINT_EVERY=${CHECKPOINT_EVERY:-400}
GAMMA_REASSEMBLE=${GAMMA_REASSEMBLE:-0.05}
MAX_QUADRATURE_DEGREE=${MAX_QUADRATURE_DEGREE:-None}
INTERFACE_ALE=${INTERFACE_ALE:-True}
RESTART=${RESTART:-False}

if [[ ! -f $MESH ]]; then
    echo "Mesh $MESH not found; copy it to the checkout first" >&2
    exit 1
fi

# A fresh run must not overwrite an earlier one; a restart needs its checkpoints.
if [[ $RESTART == True ]]; then
    if [[ ! -d $RUN_DIR/checkpoints ]]; then
        echo "No checkpoints in $RUN_DIR to restart from" >&2
        exit 1
    fi
elif [[ -e $RUN_DIR ]]; then
    echo "$RUN_DIR exists; set RESTART=True or choose another RUN_NAME" >&2
    exit 1
fi

mkdir -p "$RUN_DIR"/{pv,qoi,checkpoints}
cd "$RUN_DIR"

# Every rank runs the call from -c; a script on stdin would only reach rank 0
PY=$(cat <<EOF
from xfsi_solver.petsc_options.fsi2d import DEFAULT_DIRECT_SOLVER_OPTIONS
from xfsi_solver.solvers.fsi2_incompressible import solve

solve(
    mesh_path="$MESH",
    T=$T,
    dt_val=$DT,
    output_path="$RUN_DIR/pv/$RUN_NAME.vtkhdf",
    qoi_path="$RUN_DIR/qoi/$RUN_NAME.txt",
    newton_log_path="$RUN_DIR/qoi/${RUN_NAME}_newton.txt",
    checkpoint_dir="$RUN_DIR/checkpoints",
    checkpoint_every=$CHECKPOINT_EVERY,
    output_every=None,
    restart=$RESTART,
    gamma_reassemble=$GAMMA_REASSEMBLE,
    max_quadrature_degree=$MAX_QUADRATURE_DEGREE,
    interface_ale=$INTERFACE_ALE,
    interface_ale_quadrature_degree=2,
    interface_ale_rows=("momentum",),
    solver_options=DEFAULT_DIRECT_SOLVER_OPTIONS,
)
EOF
)

# Record which code and arguments this run (or restart) used
{
    echo "=== job ${SLURM_JOB_ID:-none} on $(hostname), $(date -Iseconds), ${SLURM_NTASKS:-?} ranks"
    git -C "$REPO" log -1 --format="%H %s"
    git -C "$REPO" status --short
    echo "$PY"
} >> run_info.txt
echo "$PY"

export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
export PYTHONPATH=$REPO/src${PYTHONPATH:+:$PYTHONPATH}
# FFCx JIT cache on node-local disk, one per job
export XDG_CACHE_HOME=/tmp/$USER/fenics-cache-$SLURM_JOB_ID
export OMPI_MCA_pml=ucx

# srun binds the ranks to the cores Slurm allocated (see jobs/threeDfsi_c0ip.sh)
srun --mpi=pmix --cpu-bind=cores python -u -c "$PY"
