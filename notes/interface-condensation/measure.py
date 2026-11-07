"""One period of fsi2_biharmonic_fulljacobian_initialguess on a mesh of the refinement study, with the
given Jacobian, from the settled state of notes/newton-mesh-refinement at t = 16.5525.

    mpirun -n <ranks> python -u notes/interface-condensation/measure.py <jacobian> <refinement>

with <jacobian> one of full, J0 and J0_interface, and <refinement> 0, 1 or 2 for the meshes of mesh
size h, h/2 and h/4. Run from the root of the repository, where the meshes and settled states are,
and writes to output/newton_refinement/<run>_ref<refinement>/.

The tolerances are snes_rtol 1e-9, snes_atol 1e-13 and snes_stol 0, as in fsi2_simplified. Not the
snes_rtol 1e-11 of the measurements of notes/newton-mesh-refinement/report.md: in this formulation,
whose solid stress is in terms of u, the residual has a round-off floor of 0.5e-9 to 0.7e-9 on h/2
and 1e-9 to 1.5e-9 on h/4, above 1e-11 ||R_0||, so with snes_stol 0 the first step stalled at the
floor until snes_max_it. The contraction rates are taken only between residuals above
1e-9 ||R_0||, so they lose nothing by it.
"""

import argparse

from xfsi_solver.solvers.fsi2_biharmonic_fulljacobian_initialguess import solve

RUN_NAMES = {"full": "full_lu_pred", "J0": "j0_lu_pred", "J0_interface": "j0_interface_lu_pred"}

parser = argparse.ArgumentParser()
parser.add_argument("jacobian", choices=list(RUN_NAMES))
parser.add_argument("refinement", type=int, choices=[0, 1, 2])
args = parser.parse_args()

name = f"{RUN_NAMES[args.jacobian]}_ref{args.refinement}"
output_dir = f"output/newton_refinement/{name}"
solve(
    mesh_path=f"data/meshes/fsi2/refinement/mesh_sec_ref{args.refinement}.xdmf",
    T=17.0525,
    dt_val=0.0025,
    output_path=f"{output_dir}/pv/{name}.bp",
    output_path_p=f"{output_dir}/pv/{name}_p.bp",
    qoi_path=f"{output_dir}/{name}_qoi.txt",
    newton_log_path=f"{output_dir}/{name}_newton.txt",
    initial_state_dir=f"output/newton_refinement/settle_ref{args.refinement}/checkpoints",
    jacobian=args.jacobian,
    snes_rtol=1e-9,
    snes_atol=1e-13,
    snes_stol=0.0,
)
