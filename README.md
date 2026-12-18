# FEniCSx FSI Solver

A monolithic arbitrary Lagrangian-Eulerian (ALE) fluid-structure interaction solver built on
[FEniCSx](https://fenicsproject.org/) (dolfinx), for 2D and 3D problems in parallel with MPI.

![Tip y-displacement over time on the FSI2 benchmark, harmonic and biharmonic mesh motion against the reference values](docs/figures/y-disp.svg)

## Capabilities

- **Formulation.** Fully monolithic ALE in velocity-pressure form. The solid displacement is eliminated through
  the time scheme, so Newton's method solves for the velocity and pressure only. Time stepping is shifted
  Crank-Nicolson, second order on a moving mesh.
- **Models.** Navier-Stokes or Stokes fluid; St. Venant-Kirchhoff, compressible three-term Mooney-Rivlin or
  incompressible Mooney-Rivlin solid.
- **Mesh motion.** Harmonic, biharmonic (mixed form) or biharmonic (C0 interior penalty) extension, factorized
  once per run.
- **Discretization.** Triangles, quadrilaterals, tetrahedra and hexahedra, with any dolfinx element, e.g.
  `P2-P2-P1` or `Q2-Q2-DPC1`. The pressure lives on a submesh of the fluid.
- **Linear solvers.** MUMPS LU, or FGMRES with a block Schur complement preconditioner (AMG on the velocity and
  pressure blocks, optionally an exact solve on the solid velocity).
- **Newton.** Jacobian reuse across iterations and time steps, a displacement predictor, optional interface
  ALE terms in the Jacobian, separate momentum and mass tolerances, and a cap on the quadrature degree.
- **I/O.** Restart checkpoints (on any number of ranks), snapshots, starting from another run's state, and
  output in VTKHDF for ParaView. Quantities of interest are written each step, with a det(F) check that stops the
  run if the solid or the fluid mesh inverts.

## Benchmarks

| Benchmark | Solver | Result |
|---|---|---|
| FSI2, Turek & Hron (2006) | `fsi2_simplified` | Periodic state reached; means and amplitudes of drag, lift and tip displacement within 2-9% of the reference values. |
| FSI2 with an incompressible Mooney-Rivlin solid | `fsi2_incompressible` | Second order in time for the tip displacement. |
| 3D elastic beam in a channel, Failer & Richter (2020) | `threeDfsi_simplified` | Fine mesh, dt down to 0.001: mean drag 181 against the reference 185.5. |
| Moving-domain Taylor-Green vortex, Kjeldsberg et al. (2023) | `FSIForms` (fluid part) | Optimal spatial rates (Q2-Q1 and Q2-DPC1), second order in time. |

The CSM, CFD and FSI1-3 tests of Turek & Hron (2006) can be run and compared with published values with the
scripts in `xfsi_solver.component_benchmarks`.

## Using the library

A solver is assembled from the pieces in `xfsi_solver.fsi`. The FSI2 benchmark, as in
`xfsi_solver.solvers.fsi2_simplified`:

```python
from xfsi_solver.benchmarks import channel
from xfsi_solver.fsi.displacement import DisplacementUpdate
from xfsi_solver.fsi.fields import FSIFields
from xfsi_solver.fsi.forms import FSIForms, NavierStokes, StVenantKirchhoff
from xfsi_solver.fsi.newton import FSINewtonSolver, NewtonOptions
from xfsi_solver.fsi.time_loop import RunOptions, run_time_loop
from xfsi_solver.mesh_motion import biharmonic_mixed_mesh_motion
from xfsi_solver.petsc_options.fsi2d import DEFAULT_DIRECT_SOLVER_OPTIONS

dt, theta = 0.0025, 0.5 + 0.0025
run = RunOptions(T=15.0, dt=dt, output_path="output/pv/fsi2.vtkhdf", qoi_path="output/qoi/fsi2.txt",
                 output_every=40, checkpoint_dir="output/checkpoints/fsi2", checkpoint_every=400)

domain = channel.read_domain("data/meshes/fsi2/mesh_sec.xdmf")
forms = FSIForms(domain.mesh, fluid=NavierStokes(rho=1e3, nu=1e-3),
                 solid=StVenantKirchhoff(rho=1e4, mu=5e5, lambda_=2e6), dt=dt, theta=theta)
elements = {"U": ("P", 2, (2,)), "V": ("P", 2, (2,)), "P": ("P", 1)}
fields = FSIFields.create(domain, elements, forms.unknowns)

inflow = channel.VelocityBCs(domain, fields.V, channel.FSI2Inflow(U_bar=1.0, H=0.41))
displacements = DisplacementUpdate(domain, fields, channel.solid_bcs(domain, fields.U_s), theta, dt,
                                   mesh_motion_type=biharmonic_mixed_mesh_motion)
newton = FSINewtonSolver(domain, fields, forms, forms.build_residual(fields, domain), inflow.bcs,
                         displacements, DEFAULT_DIRECT_SOLVER_OPTIONS, NewtonOptions())
qois = channel.ChannelQoIs(domain, fields, forms, channel.FSI2_POINT, None)

stats = run_time_loop(domain, fields, forms, displacements, newton, qois, run, before_step=inflow.update)
```

| Piece | Role |
|---|---|
| `FSIDomain` | Parent mesh with fluid and solid submeshes and the measures of the forms. Build it from any tagged mesh with `FSIDomain.from_meshtags(mesh, cell_tags, facet_tags, fluid_tag=..., solid_tag=..., interface_tag=...)`. |
| `FSIFields` | Function spaces and functions for the given elements. |
| `FSIForms` | The residual of one time step, from a fluid and a solid model (`xfsi_solver.fsi.models`). |
| `DisplacementUpdate` | Sets the solid and mesh displacements from the velocity, with a mesh motion from `xfsi_solver.mesh_motion`. |
| `FSINewtonSolver`, `NewtonOptions` | Newton's method for one time step, with PETSc options from `xfsi_solver.petsc_options`. |
| `RunOptions`, `run_time_loop` | Time loop, output, checkpoints, restarts and QoIs. |

For a new geometry, replace `xfsi_solver.benchmarks.channel` with your own markers, boundary conditions and a
subclass of `xfsi_solver.fsi.time_loop.QoIs`.

The ready-made solvers run directly, e.g. on 8 ranks:

```bash
mpiexec -n 8 python -m xfsi_solver.solvers.fsi2_simplified            # FSI2
mpiexec -n 8 python -m xfsi_solver.solvers.fsi2_simplified --restart  # continue from the latest checkpoint
```

Meshes are generated with the scripts in `xfsi_solver.scripts` (`create_mesh_FSI2`, `create_mesh_FSI3D`).

## Installation

The dependencies come from conda (`environment.yml`); a few packages not yet on conda-forge are in
`requirements-pip.txt`.

```bash
conda env create -n fenicsx-env -f environment.yml
conda run -n fenicsx-env pip install --no-deps -r requirements-pip.txt
```

Then install the package into a virtualenv on top of that environment:

```bash
~/miniforge3/envs/fenicsx-env/bin/python -m venv --clear --system-site-packages .venv
.venv/bin/pip install --no-deps -e .
```

Adjust the path to your conda installation (`conda run -n fenicsx-env which python`). Use it with
`conda activate fenicsx-env && source .venv/bin/activate`, or prefix commands with
`conda run --no-capture-output -n fenicsx-env .venv/bin/python`.

## Tests

```bash
python -m xfsi_solver.scripts.create_test_meshes   # once, writes the coarse meshes to data/
python -m pytest                                   # the 3D runs, marked slow, are left out
python -m pytest -m slow                           # only the slow tests
```

## License

MIT, see `LICENSE`. Parts of the code are modified from code by Jørgen S. Dokken; their licensing and copyright
are given in the relevant files.
