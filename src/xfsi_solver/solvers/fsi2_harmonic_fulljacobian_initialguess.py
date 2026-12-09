# Copyright (C) 2026 Ottar Hellan
#
# SPDX-License-Identifier: MIT

"""fsi2_harmonic_fulljacobian with the solid displacement predicted from the velocity as the initial
guess of each Newton solve, an option to condense the solid displacement out of the solid stress in
UFL, the approximate Jacobians of fsi2_simplified (J_0 with the interface ALE terms or the interface
pressure traction terms), an outlet pressure, and the Jacobian copied into a MatNest over the groups of
dofs (v, p, u_s, u_int, u_f) for experiments on condensation (see ``jacobian_callback``)."""

import gc
import sys
import warnings
from timeit import default_timer as timer

import dolfinx
import dolfinx.fem.petsc
import numpy as np
import ufl
from mpi4py import MPI
from mpi4py.MPI import COMM_WORLD as comm
from petsc4py import PETSc

from xfsi_solver.mesh_motion import harmonic_mesh_motion
from xfsi_solver.scripts.plot_qois import plot_run_qois
from xfsi_solver.solvers.fsi2_biharmonic_fulljacobian_initialguess import FluidALEDerivative
from xfsi_solver.tools.checkpoint import check_start_options, load_start_state, start_time
from xfsi_solver.tools.condensation import (  # noqa: F401
    DISPLACEMENT_GROUPS,
    FLUID_ROWS,
    J_0_jacobian_hook,
    diagonal_schur_mesh_jacobian_hook,
    exact_solid_condensation_hook,
    interface_ale_jacobian_hook,
    schur_mesh_jacobian_hook,
    schur_u_s_jacobian_hook,
    zero_entries,
)
from xfsi_solver.tools.convergence import check_converged
from xfsi_solver.tools.interface_ale import InterfaceALE, check_interface_ale_rows, interface_ale_description
from xfsi_solver.tools.interface_pressure_traction import (
    check_interface_pressure_traction_jacobian,
    interface_pressure_traction_description,
    interface_pressure_traction_form,
    jacobian_blocks,
)
from xfsi_solver.tools.matrix_nest import NestView
from xfsi_solver.tools.newton_log import NewtonLog, field_blocks
from xfsi_solver.tools.parameters import lame_lambda, theta_value
from xfsi_solver.tools.qoi import (
    append_qoi_row,
    assemble_force,
    drag_lift_forms,
    find_point_dof,
    init_qoi_file,
    point_value,
)
from xfsi_solver.tools.quadrature import fix_quadrature_degree, quadrature_description
from xfsi_solver.tools.submesh import all_cells

PHYSICAL_MARKERS = {
    "solid": 1,
    "ALE_fluid": 2,
    "solid_fluid_interface": 11,
    "obstacle": 21,  # no-slip for fluid
    "inflow": 22,  # parabolic inflow for fluid
    "outflow": 23,  # do-nothing for fluid
    "channel_side": 24,  # no-slip for fluid
    "solid_obstacle_interface": 25,  # homogeneous Dirichlet BC for solid
}

# The groups of dofs of the nest Jacobian, in the order of its blocks.
NEST_GROUPS = ("v", "p", "u_s", "u_int", "u_f")

# The terms of the fluid rows, (v, p), on the fluid cells that depend on the displacement u, so that their
# derivatives with respect to u are the fluid ALE derivatives (see "fluid_ale" under ``jacobian_callback``).
FLUID_ALE_TERMS = ("fluid inertia", "mesh transport", "fluid convection", "fluid viscous", "pressure", "mass")


def _relabelling(mesh, V, v, F_u, J_mat, first_row, off_own):
    """A function ``relabelling(average=True)`` that returns, at the current state, the matrix G in the layout
    of the Jacobian that relabels the velocity when the mesh nodes move: if node k moves by du_k while the
    flow in space stays the same, the velocity at node k changes by grad_x v(x_k) du_k, with
    grad_x v = grad(v) F(u)^-1 the gradient in the current configuration. G holds these blocks, in the rows
    of v and the columns of u at each owned node, which the same element numbers alike in both.

    grad_x v is discontinuous across cells. With ``average`` it is the mean at each node of its values in
    the cells around the node, each cell weighted alike; without, it is interpolated into V, which takes
    the value at each node from one of its cells."""
    gdim = mesh.geometry.dim
    grad_x_v = ufl.grad(v) * ufl.inv(F_u)
    points = V.element.interpolation_points
    expressions = [dolfinx.fem.Expression(grad_x_v[:, b], points) for b in range(gdim)]
    gradient = dolfinx.fem.Expression(grad_x_v, points)
    columns = [dolfinx.fem.Function(V) for _ in range(gdim)]
    weights = dolfinx.fem.Function(V)
    num_nodes = V.dofmap.index_map.size_local
    num_rows = J_mat.getLocalSize()[0]
    cells = np.arange(mesh.topology.index_map(mesh.topology.dim).size_local, dtype=np.int32)
    # The dofs of V of each owned cell, in the order of the interpolation points
    cell_dofs = V.dofmap.list[cells]

    def averaged() -> None:
        """columns[b] = the mean of d v_a / d x_b at each node over the owned cells of all ranks."""
        values = gradient.eval(mesh, cells).reshape(len(cells), points.shape[0], gdim, gdim)
        weights.x.array[:] = 0.0
        for b, column in enumerate(columns):
            column.x.array[:] = 0.0
            sums = column.x.array.reshape(-1, gdim)
            np.add.at(sums, cell_dofs.ravel(), values[:, :, :, b].reshape(-1, gdim))
        np.add.at(weights.x.array.reshape(-1, gdim), cell_dofs.ravel(), 1.0)
        for function in (*columns, weights):
            function.x.scatter_reverse(dolfinx.la.InsertMode.add)
        for column in columns:
            nonzero = weights.x.array > 0
            column.x.array[nonzero] /= weights.x.array[nonzero]
            column.x.scatter_forward()

    def relabelling(average: bool = True) -> PETSc.Mat:
        if average:
            averaged()
        else:
            for column, expression in zip(columns, expressions, strict=True):
                column.interpolate(expression)
        # Row (k, a) of v holds d v_a / d x_b at node k in the column (k, b) of u, for each b
        rows_v = off_own[1] + gdim * np.arange(num_nodes)[:, None] + np.arange(gdim)
        counts = np.zeros(num_rows, dtype=PETSc.IntType)
        counts[rows_v.ravel()] = gdim
        indptr = np.concatenate([[0], np.cumsum(counts)]).astype(PETSc.IntType)
        node_of_row = np.repeat(np.arange(num_nodes), gdim)
        indices = (first_row + off_own[0] + gdim * node_of_row[:, None] + np.arange(gdim)).ravel()
        # The rows of v are contiguous, in the order of rows_v
        values = np.stack([column.x.array[: gdim * num_nodes] for column in columns], axis=1).ravel()
        G = PETSc.Mat().createAIJ(
            J_mat.getSizes(), csr=(indptr, indices.astype(PETSc.IntType), values), comm=J_mat.getComm()
        )
        G.assemble()
        return G

    return relabelling


def solve(
    mesh_path,
    T,
    dt_val,
    output_path,
    output_path_p,
    qoi_path,
    elements={  # noqa: B006
        "U": ("P", 2, (2,)),
        "V": ("P", 2, (2,)),
        "P": ("P", 1),
    },
    rho_f=1.0e3,
    nu_f=1.0e-3,
    rho_s=1.0e4,
    mu_s=5.0e5,
    nu_s=None,
    lambda_s=None,
    U_bar=1.0,
    H=0.41,
    absolute_theta_shift=None,
    relative_theta_shift=None,
    checkpoint_dir=None,
    checkpoint_every=None,
    vtx_save_every=None,
    plot_matrices=False,
    plot_matrices_dir=None,
    restart=False,
    initial_state_dir=None,
    move_reference_domain=False,
    max_quadrature_degree=None,
    newton_log_path=None,
    predict_displacements=True,
    condense_solid=False,
    snes_converged_reason_on=True,
    snes_atol=1.0e-7,
    snes_rtol=1.0e-12,
    snes_max_it=20,
    snes_stol=1.0e-8,
    jacobian_callback=None,
    outlet_pressure=0.0,
    outlet_pressure_ramp=None,
    interface_ale=False,
    interface_ale_rows=("momentum", "mass"),
    interface_ale_quadrature_degree=None,
    interface_pressure_traction_jacobian=False,
    interface_pressure_traction_quadrature_degree=None,
    theta_weighted_ale=False,
):
    """Solve the FSI2 benchmark with harmonic mesh motion and restricted displacement test
    functions, with Newton's method on the full Jacobian and MUMPS LU on the whole system.

    This is fsi2_harmonic_fulljacobian.py, without its mesh motion scaling, with a prediction of the
    solid displacement as the initial guess, an option to condense the solid displacement out of the
    solid stress, and a nest copy of the Jacobian for experiments. That solver is
    fsi2_biharmonic_fulljacobian.py with harmonic mesh motion instead of biharmonic:
    the unknowns are (u, v, p), the mesh equation is (grad u, grad psi)_f on the reference
    fluid domain, without a scaling or an interface flux term, and the interface rows of the
    displacement test functions hold the solid kinematic equation, as in the biharmonic
    solver. The mesh rows of the Jacobian are A_IS and A_II of the harmonic case of
    docs/restricted-iterative-solver.md.

    The benchmark is solved up to time ``T``, in ``round((T - t0) / dt_val)`` time
    steps, writing the initial state at ``t0`` as the first QoI row and, with
    ``vtx_save_every``, as the first VTX snapshot. With ``vtx_save_every=None``, no VTX
    output is written; otherwise a snapshot is written every ``vtx_save_every`` steps.

    With ``checkpoint_dir`` and ``checkpoint_every``, a restart checkpoint of
    the state is saved in ``checkpoint_dir`` every ``checkpoint_every`` time
    steps (replacing checkpoints there from earlier runs). With
    ``restart=True``, the run instead continues from the latest checkpoint in
    ``checkpoint_dir``, on any number of MPI ranks: QoI rows after the
    checkpoint time are dropped from ``qoi_path`` before appending, and the
    VTX output is written to new files with a ``_from_t<time>`` suffix, since
    ``VTXWriter`` cannot append.

    With ``initial_state_dir``, the run instead starts from the state in the latest checkpoint
    in ``initial_state_dir``, written by another run, possibly with another ``dt_val``. ``t0`` is
    the time of that checkpoint, the run writes its own QoI file, VTX output and checkpoints,
    and it only reads from ``initial_state_dir``. A restart of such a run continues it from
    the same ``t0``.

    With ``move_reference_domain=True``, the mesh motion acts on the displacement since the start
    state instead of on the whole displacement: the mesh equation is that of u - u_ref, with u_ref
    the u of the start state, fixed through the run. The start state then satisfies the mesh
    equation, so a run from the state of a solver with another mesh motion, such as fsi2_simplified,
    starts without a jump in the mesh velocity (u - u_old) / dt in the fluid. The other equations
    still use the whole displacement u. u_ref is stored in the checkpoints and read back on a
    restart, which must also pass ``move_reference_domain=True``; a restart without it would measure
    the mesh motion against the original domain again. On a run from rest, u_ref = 0, and the run is
    the same as without it.

    The function spaces are given by ``elements``, a dict from the name of each space ("U", "V", "P") to
    the element passed to ``dolfinx.fem.functionspace``. The default is quadratic vector Lagrange for
    u, v and linear Lagrange for p.

    The physical constants are ``rho_f``, ``nu_f`` (fluid density and kinematic viscosity), ``rho_s``,
    ``mu_s`` (solid density and shear modulus), ``U_bar`` (mean inflow speed scale) and ``H`` (channel
    height), with defaults 1e3, 1e-3, 1e4, 5e5, 1.0 and 0.41. The first Lamé parameter of the solid is
    ``lambda_s``, or computed from the Poisson ratio ``nu_s``; giving both raises ``ValueError``, and
    with neither, ``nu_s = 0.4``. Theta of the time stepping is 0.5 + ``absolute_theta_shift``, or
    0.5 + ``relative_theta_shift`` * ``dt_val``; giving both raises ``ValueError``, and with neither,
    ``relative_theta_shift = 1.0``.

    With ``plot_matrices=True``, a spy plot and a block norm plot of the Jacobian at the
    final state are saved in ``plot_matrices_dir``, by default
    ``output/figures/matrix_blocks/fsi2_harmonic_fulljacobian_initialguess/``, with the dofs ordered
    by the storage blocks [u, v, p], by the blocks (u_S, v, p, u_I) of the harmonic version
    of eq. (1) of docs/restricted-iterative-solver.md, in the order (v, p, u_S, u_I) in which
    the fieldsplit of fsi2_harmonic_condensed.py solves them, and by the groups of the nest
    Jacobian (see ``jacobian_callback``). It is the Jacobian Newton would solve with there, after
    ``jacobian_callback``, which is called once more for it. The matrix is gathered on rank 0.

    If ``max_quadrature_degree`` is given, the quadrature degree of the residual and of the drag and
    lift is capped at it: integrals for which UFL estimates a higher degree are integrated inexactly
    at that degree, and the others keep their estimate. With the default None, every integral of the
    residual keeps the degree UFL estimates for it. The Jacobian, and the terms derived from the
    residual for ``interface_ale`` and ``jacobian_callback``, are integrated with the quadrature of the
    residual (by ``xfsi_solver.tools.quadrature.fix_quadrature_degree``), so that they are its exact
    derivatives; UFL alone would estimate higher degrees for most of them.

    With ``newton_log_path``, every Newton iterate is recorded in that file by
    ``xfsi_solver.tools.newton_log.NewtonLog``: the norms of the residual and of the Newton update,
    in total and on each block u, v and p, whether the Jacobian of the step was assembled anew, and
    the wall time of each iteration. A restart drops the rows after the checkpoint time, as it
    does from the QoI file.

    With ``predict_displacements=True``, the default, the initial guess of each Newton solve is not
    the state of the previous step but u = u_old + dt * v_old at the dofs of the solid cells, the
    interface included, and on the fluid u_old plus the harmonic extension of the increment
    dt * v_old on the interface, zero on the outer boundary, with v and p of the previous step. With
    v = v_old, this solves the solid kinematic relation, which the rows of u on the solid hold, and,
    when u_old does, the mesh equation, exactly. The fluid has to move with the solid: predicting the
    solid alone, with u_old on the fluid, deforms the fluid cells at the interface by the jump of the
    increment there, and from the fsi2_simplified snapshots at t = 10 and 16 on mesh_sec Newton then
    diverges in the first step. The extension is solved on the fluid submesh, by MUMPS LU, factorized
    once for the whole run. The prediction is set in an initial-guess hook of the SNES, which runs
    once per Newton solve, before the residual of the initial guess is evaluated. It needs the same
    element for u and v.

    With ``condense_solid=True``, the solid stress of the momentum equation at the new time is taken
    at u_old + dt * (theta * v + (1 - theta) * v_old) instead of at u, as the solid kinematic
    relation gives it: the solid displacement is condensed out of it in UFL, so its derivative is in
    the (v, v) block of the Jacobian instead of the (v, u) block on the solid. u stays an unknown on
    the solid, held by the kinematic relation, since the fluid uses it on the interface. As the
    relation is linear, Newton satisfies it from its first step on, so the discrete solution is the
    same as without the option, up to the Newton tolerance.

    With ``jacobian_callback``, the Jacobian is copied after each assembly, in every Newton
    iteration, into a MatNest over the groups of dofs in ``NEST_GROUPS``, (v, p, u_s, u_int, u_f):
    v and p all their dofs, u_s the dofs of u on the solid cells off the interface, u_int those on
    the solid-fluid interface, and u_f the other dofs of u, those of the fluid cells off the
    interface, the outer fluid boundary included. Dofs with Dirichlet conditions stay in their
    group, with their identity rows. The Jacobian is the one Newton solves with: the interface rows
    of u hold the solid kinematic relation. Then ``jacobian_callback(snes, nest_view)`` is called,
    with the SNES, whose ``getSolution()`` is the iterate and ``getFunction()[0]`` its residual, and
    the ``xfsi_solver.tools.matrix_nest.NestView``: its ``nest`` is the MatNest, ``block(row, col)``
    gives a block by the names of its groups, and ``index_sets`` the rows of each group in the
    global numbering of the Jacobian, which the nest keeps, so that it acts on the vectors of the
    SNES. With the same element for u and v, ``nest_view.data["v_rows"]`` holds the rows of v at
    the dofs of the rows of u_s and u_int, for ``xfsi_solver.tools.condensation``. The nest is only
    a copy: Newton still solves with the assembled Jacobian, by MUMPS LU. The callback must be
    collective, as the blocks are distributed. The callback is called after the Jacobian has been
    made the approximate one of ``interface_ale`` or ``interface_pressure_traction_jacobian``, if one
    of them is set.

    With ``jacobian_callback``, ``nest_view.data`` also holds assemblers of parts of the Jacobian, each
    a ``FluidALEDerivative`` whose ``assemble()`` returns a dict from the name of each term to a matrix
    in the layout of the Jacobian, at the current state, with the rows and columns of the Dirichlet dofs
    zeroed:

    - "fluid_ale": the fluid ALE derivative C, the derivatives with respect to u of the terms of the
      fluid rows in ``FLUID_ALE_TERMS``, momentum rows multiplied by dt as in the residual. With
      ``condense_solid=True``, their sum is the whole (v, p) x u part of the Jacobian.
    - "pressure_traction": the derivative with respect to u of dt times the fluid pressure's traction
      on the interface, -p cof(F(u)) N . dv on the fluid side, with N the outward normal from the fluid
      and cof(F) = det(F) F^-T: by the Piola identity, the boundary part of the pressure term, so the
      derivative of the pressure's force on the interface through the interface's motion, in the
      columns of u_int.
    - "pressure_traction_v": the derivative with respect to v of the interface pressure traction terms
      of ``interface_pressure_traction_jacobian``, the same derivative moved to the columns of v by the
      kinematic relation, which the Jacobian holds with that option.

    With the same element for u and v, it also holds "relabelling", a function ``relabelling(average=True)``
    that returns, at the current state, the matrix G in the layout of the Jacobian that relabels the
    velocity when the mesh nodes move (``_relabelling``). It also holds "coordinates", a dict from "V" and
    "P" to the coordinates of the owned nodes of V and dofs of P in the reference configuration.

    With ``condense_solid=True``, it also holds "interface_ale", the
    ``xfsi_solver.tools.interface_ale.InterfaceALE`` of ``interface_ale``, whose ``add(J)`` adds its
    terms to a matrix J in the layout of the Jacobian.

    With a nonzero ``outlet_pressure`` P0, in Pa, the outflow boundary has the traction -P0 n in place
    of the zero traction of the do-nothing condition, which shifts the fluid pressure by P0, as the
    mean pressure of a vessel would. The outflow boundary does not move, so n is that of the reference
    domain. With ``outlet_pressure_ramp`` T_r, in s, the outlet pressure rises as
    P0 (1 - cos(pi (t - t0) / T_r)) / 2 from the start time t0 of the run to t0 + T_r, and stays at P0;
    with None it is P0 from the first step.

    ``interface_ale`` and ``interface_pressure_traction_jacobian`` make Newton solve with the
    approximate Jacobians of fsi2_simplified, built as that solver builds them, and need
    ``condense_solid=True``: the (v, p) x (u_s, u_int, u_f) blocks are zeroed, which gives J_0, the
    Jacobian of fsi2_simplified, and then

    - with ``interface_ale=True``, the interface ALE terms theta * dt * C K are added to the (v, v) and
      (p, v) blocks, those of ``interface_ale_rows``, by ``xfsi_solver.tools.interface_ale.InterfaceALE``,
      with C the derivative of the residual with respect to u at the interface nodes and K the dof
      injection from v, integrated with ``interface_ale_quadrature_degree`` if given. The kinematic
      relation of the solid makes the interface update theta * dt times that of v, so these are the
      columns of u_int of the Jacobian moved to the columns of v: the Jacobian of the condensation of u_s
      and u_int by the kinematic relation, with the derivatives through u_f dropped. Newton then takes
      the steps it takes with ``jacobian_callback=interface_ale_jacobian_hook``.
    - with ``interface_pressure_traction_jacobian=True``, the form the Jacobian is derived from gets the
      interface pressure traction terms of ``xfsi_solver.tools.interface_pressure_traction``,
      dt * (-p) (cof(F(u_interface)) - cof(F(u))) N . dv on the fluid side of the interface, with
      u_interface = u_old + dt * (theta * v + (1 - theta) * v_old), with the weight 1 in place of theta,
      since the pressure term here takes its geometric factor at the new time level (theta with
      ``theta_weighted_ale``). Their derivative
      with respect to v stays in the (v, v) block, integrated with
      ``interface_pressure_traction_quadrature_degree`` if given. The residual is unchanged.

    The two do not go together, since the interface ALE terms already hold the derivative of the
    pressure traction.

    With ``theta_weighted_ale=False``, the default, the mesh transport term and the geometric factor
    J F^-T of the pressure term are taken at the new time level only, which makes the scheme first order
    in time on a moving mesh. With ``theta_weighted_ale=True`` both are theta-weighted between the new
    and the old time level, as in ``xfsi_solver.fsi.forms.FSIForms`` of fsi2_simplified, which makes it
    second order: the mesh transport -rho_f (theta J grad(v) F^-1 + (1 - theta) J_old grad(v_old)
    F_old^-1) w, with the mesh velocity w = (u - u_old) / dt of the step in both, and the pressure term
    -p (theta cof(F) + (1 - theta) cof(F_old)) : grad(dv).

    ``snes_atol``, ``snes_rtol``, ``snes_max_it`` and ``snes_stol`` are the stopping tolerances of the
    SNES, with the defaults of fsi2_simplified, and PETSc's for ``snes_stol``, which stops Newton once
    the update is smaller than ``snes_stol`` times the solution; 0 turns that test off, to follow
    the residual to a strict ``snes_atol``. The momentum equation is multiplied by dt, as in fsi2_simplified,
    and the mass, mesh and solid kinematic equations are not, so the tolerances apply to the same
    norm of the momentum and mass residuals there. fsi2_harmonic_fulljacobian does not multiply it,
    so with the same tolerances its Newton solves stop later. With a direct solver, the scaling does
    not change the Newton steps.

    With ``snes_converged_reason_on=False``, the SNES does not print why each Newton solve stopped.
    Printing it makes PETSc keep a stdout viewer for the communicator of the mesh, in a table of
    fixed size, until PetscFinalize, so a process that creates a few hundred meshes, such as the
    test suite, which turns it off in tests/conftest.py, overflows the table and crashes.
    """
    check_start_options(restart, checkpoint_dir, checkpoint_every, initial_state_dir)
    check_interface_ale_rows(interface_ale_rows)
    check_interface_pressure_traction_jacobian(
        interface_pressure_traction_jacobian, interface_ale, interface_pressure_traction_quadrature_degree
    )
    approximate_jacobian = interface_ale or interface_pressure_traction_jacobian
    if approximate_jacobian and not condense_solid:
        raise ValueError(
            "interface_ale and interface_pressure_traction_jacobian need condense_solid=True, so that zeroing the "
            "(v, p) x u blocks leaves the solid stress derivative in the (v, v) block"
        )
    theta_val = theta_value(dt_val, absolute_theta_shift, relative_theta_shift, 1.0)
    if nu_s is None and lambda_s is None:
        nu_s = 0.4
    lambda_s_val = lame_lambda(mu_s, nu_s, lambda_s)

    # load mesh and meshtags

    with dolfinx.io.XDMFFile(comm, mesh_path, "r") as infile:
        mesh = infile.read_mesh()
        cell_tags = infile.read_meshtags(mesh, name="Cell tags")
        mesh.topology.create_connectivity(1, 2)
        facet_tags = infile.read_meshtags(mesh, name="Facet tags")

    assert (
        len(
            np.setdiff1d(
                np.union1d(cell_tags.values, facet_tags.values), [PHYSICAL_MARKERS[i] for i in PHYSICAL_MARKERS]
            )
        )
        == 0
    ), "Physical markers and cell tags do not match"

    # create submesh for fluid

    fluid_mesh, fluid_cell_map, fluid_vertex_map, _ = dolfinx.mesh.create_submesh(
        mesh, mesh.topology.dim, cell_tags.find(PHYSICAL_MARKERS["ALE_fluid"])
    )

    # create entity maps for mixed mesh integration

    entity_maps = [fluid_cell_map]

    # Create measure with  meshtags

    dx = ufl.Measure("dx", domain=mesh, subdomain_data=cell_tags)
    ds = ufl.Measure("ds", domain=mesh, subdomain_data=facet_tags)

    dx_fluid = dx(PHYSICAL_MARKERS["ALE_fluid"])
    dx_solid = dx(PHYSICAL_MARKERS["solid"])

    # Create measure for interface / solid-fluid boundary

    import scifem

    new_tag_fluid = 101
    interface_facets = facet_tags.find(PHYSICAL_MARKERS["solid_fluid_interface"])
    idata = scifem.compute_interface_data(cell_tags, interface_facets)
    if idata.shape[0] > 0 and cell_tags.values[idata[0, 0]] == PHYSICAL_MARKERS["ALE_fluid"]:
        fluid_entities = idata[:, :2]
    else:
        fluid_entities = idata[:, 2:]
    new_measure_fluid = ufl.Measure("ds", domain=mesh, subdomain_data=[(new_tag_fluid, fluid_entities.flatten())])
    ds_interface_fluid = new_measure_fluid(new_tag_fluid)

    # create problem parameters

    rho_f = dolfinx.fem.Constant(mesh, rho_f)
    nu_f = dolfinx.fem.Constant(mesh, nu_f)

    rho_s = dolfinx.fem.Constant(mesh, rho_s)
    mu_s = dolfinx.fem.Constant(mesh, mu_s)
    lambda_s = dolfinx.fem.Constant(mesh, lambda_s_val)

    t0 = start_time(mesh, restart, checkpoint_dir, initial_state_dir)
    dt = dolfinx.fem.Constant(mesh, dt_val)

    theta = dolfinx.fem.Constant(mesh, theta_val)

    num_steps = round((T - t0) / dt_val)
    if vtx_save_every is not None and num_steps < vtx_save_every:
        warnings.warn(
            f"vtx_save_every ({vtx_save_every}) is larger than the total number of time "
            f"steps ({num_steps}); at most one VTX snapshot will be written to "
            f"{output_path!r} or {output_path_p!r}, which is not a usable time "
            f"series in ParaView.",
            stacklevel=2,
        )

    # create function spaces

    U = dolfinx.fem.functionspace(mesh, elements["U"])
    V = dolfinx.fem.functionspace(mesh, elements["V"])
    P = dolfinx.fem.functionspace(fluid_mesh, elements["P"])
    W = ufl.MixedFunctionSpace(U, V, P)

    # create functions

    u, v, p = (
        dolfinx.fem.Function(U, name="u"),
        dolfinx.fem.Function(V, name="v"),
        dolfinx.fem.Function(P, name="p"),
    )
    u_old, v_old = dolfinx.fem.Function(U), dolfinx.fem.Function(V)
    # The u of the start state, which the mesh motion is measured against with
    # move_reference_domain=True, set once the start state is read
    u_ref = dolfinx.fem.Function(U, name="u_ref")

    du, dv, dp = ufl.TestFunctions(W)

    # create Dirichlet boundary condition

    from functools import reduce

    inflow_bc_func = dolfinx.fem.Function(V)
    inflow_bc_func.x.array[:] = 0.0
    inflow_bc_facets = reduce(
        np.union1d,
        [
            facet_tags.find(PHYSICAL_MARKERS["inflow"]),
        ],
    )
    inflow_bc_dofs = dolfinx.fem.locate_dofs_topological(V, mesh.geometry.dim - 1, inflow_bc_facets)

    inflow_bc = dolfinx.fem.dirichletbc(inflow_bc_func, inflow_bc_dofs)

    class InflowFunc:
        def __init__(self, t: float = 0.0):
            self.t = t

        def __call__(self, x: np.ndarray) -> np.ndarray:
            values = np.zeros((2, x.shape[1]), dtype=x.dtype)
            values[0] = 1.5 * U_bar * 4 * x[1] * (H - x[1]) / H**2
            if self.t < 2.0:
                values[0] *= 0.5 * (1.0 - np.cos(0.5 * np.pi * self.t))
            return values

    noslip_bc_func = dolfinx.fem.Function(V)
    noslip_bc_func.x.array[:] = 0.0
    noslip_bc_facets = reduce(
        np.union1d,
        [
            facet_tags.find(PHYSICAL_MARKERS["obstacle"]),
            facet_tags.find(PHYSICAL_MARKERS["solid_obstacle_interface"]),
            facet_tags.find(PHYSICAL_MARKERS["channel_side"]),
        ],
    )
    noslip_bc_dofs = dolfinx.fem.locate_dofs_topological(V, mesh.geometry.dim - 1, noslip_bc_facets)

    noslip_bc = dolfinx.fem.dirichletbc(noslip_bc_func, noslip_bc_dofs)

    # Create fluid ALE Dirichlet boundary condition

    u_f_bc_func = dolfinx.fem.Function(U)
    u_f_bc_func.x.array[:] = 0.0
    u_f_bc_facets = reduce(
        np.union1d,
        [
            facet_tags.find(PHYSICAL_MARKERS["inflow"]),
            facet_tags.find(PHYSICAL_MARKERS["obstacle"]),
            facet_tags.find(PHYSICAL_MARKERS["channel_side"]),
            facet_tags.find(PHYSICAL_MARKERS["outflow"]),
        ],
    )
    u_f_bc_dofs = dolfinx.fem.locate_dofs_topological(U, mesh.geometry.dim - 1, u_f_bc_facets)
    u_f_bc = dolfinx.fem.dirichletbc(u_f_bc_func, u_f_bc_dofs)

    # Create solid Dirichlet boundary condition

    u_s_bc_func = dolfinx.fem.Function(U)
    u_s_bc_func.x.array[:] = 0.0
    u_s_bc_facets = reduce(
        np.union1d,
        [
            facet_tags.find(PHYSICAL_MARKERS["solid_obstacle_interface"]),
        ],
    )
    u_s_bc_dofs = dolfinx.fem.locate_dofs_topological(U, mesh.geometry.dim - 1, u_s_bc_facets)
    u_s_bc = dolfinx.fem.dirichletbc(u_s_bc_func, u_s_bc_dofs)

    # Create Dirichlet boundary condition for restricting test functions.

    total_interface_facets_found = mesh.comm.allreduce(interface_facets.size, op=MPI.SUM)
    assert total_interface_facets_found > 0, "Interface not found."
    dofs_interface = dolfinx.fem.locate_dofs_topological(U, mesh.topology.dim - 1, interface_facets)
    bc_deactivate = dolfinx.fem.dirichletbc(dolfinx.fem.Constant(mesh, (0.0, 0.0)), dofs_interface, U)

    # Collect Dirichlet boundary conditions to pass to NonlinearProblem

    bcs = [u_f_bc, inflow_bc, noslip_bc]

    # DESCRIBE FSI PROBLEM
    # FLUID: Parabolic inflow on left side, no-slip on top, bottom, and obstacle, do-nothing on right side
    # SOLID: Homogeneous Dirichlet on left side

    from xfsi_solver.fsi.materials import Fluid, Solid

    # create residual form

    def mesh_transport(u, u_old, v, v_old):
        """The ALE mesh transport rho_f J grad(v) F^-1 w, w = (u - u_old) / dt, at the new time level, or
        theta-weighted between the new and the old one with ``theta_weighted_ale``."""
        w = (u - u_old) / dt
        F = ufl.Identity(mesh.geometry.dim) + ufl.grad(u)
        new = rho_f * ufl.det(F) * ufl.inner(ufl.grad(v) * ufl.inv(F) * w, dv) * dx_fluid
        if not theta_weighted_ale:
            return new
        F_old = ufl.Identity(mesh.geometry.dim) + ufl.grad(u_old)
        old = rho_f * ufl.det(F_old) * ufl.inner(ufl.grad(v_old) * ufl.inv(F_old) * w, dv) * dx_fluid
        return theta * new + (1.0 - theta) * old

    def pressure_geometry(u, u_old):
        """The geometric factor J F^-T = cof(F) of the pressure term, at the new time level, or
        theta-weighted between the new and the old one with ``theta_weighted_ale``."""
        F = ufl.Identity(mesh.geometry.dim) + ufl.grad(u)
        if not theta_weighted_ale:
            return ufl.det(F) * ufl.inv(F).T
        F_old = ufl.Identity(mesh.geometry.dim) + ufl.grad(u_old)
        return theta * ufl.det(F) * ufl.inv(F).T + (1.0 - theta) * ufl.det(F_old) * ufl.inv(F_old).T

    def A_T(u, u_old, v, v_old):
        F = ufl.Identity(mesh.geometry.dim) + ufl.grad(u)
        J = ufl.det(F)
        F_old = ufl.Identity(mesh.geometry.dim) + ufl.grad(u_old)
        J_old = ufl.det(F_old)
        J_mid = 0.5 * (J + J_old)

        residual = rho_f * J_mid * ufl.inner((v - v_old) / dt, dv) * dx_fluid

        residual -= mesh_transport(u, u_old, v, v_old)

        residual += rho_s * ufl.inner((v - v_old) / dt, dv) * dx_solid

        return residual

    def A_I(u, v):
        F = ufl.Identity(mesh.geometry.dim) + ufl.grad(u)
        J = ufl.det(F)

        # Harmonic mesh motion on the reference fluid domain, of the displacement since the start
        # state with move_reference_domain. The interface rows of du are restricted, so no
        # interface flux term is needed.
        u_mesh = u - u_ref if move_reference_domain else u
        residual = ufl.inner(ufl.grad(u_mesh), ufl.grad(du)) * dx_fluid

        residual += ufl.div(J * ufl.inv(F) * v) * dp * dx_fluid

        return residual

    def A_E(u, v, u_solid):
        F = ufl.Identity(mesh.geometry.dim) + ufl.grad(u)
        J = ufl.det(F)

        residual = rho_f * J * ufl.inner(ufl.grad(v) * ufl.inv(F) * v, dv) * dx_fluid

        residual += ufl.inner(J * Fluid.NS_velocity(u, v, nu_f, rho_f) * ufl.inv(F).T, ufl.grad(dv)) * dx_fluid

        # This one stays because the test function is dv, not du. The solid displacement is u_solid,
        # which is u, or what the kinematic relation gives with condense_solid.
        F_s = ufl.Identity(mesh.geometry.dim) + ufl.grad(u_solid)
        J_s = ufl.det(F_s)
        residual += ufl.inner(J_s * Solid.STVK(u_solid, lambda_s, mu_s) * ufl.inv(F_s).T, ufl.grad(dv)) * dx_solid

        return residual

    def A_P(u, p):
        residual = ufl.inner(Fluid.NS_pressure(p) * pressure_geometry(u, u_old), ufl.grad(dv)) * dx_fluid

        return residual

    # With condense_solid, the solid displacement of the solid stress is condensed out by the solid
    # kinematic relation, (u - u_old) / dt = theta * v + (1 - theta) * v_old.
    u_solid = u_old + dt * (theta * v + (1.0 - theta) * v_old) if condense_solid else u
    # The outlet pressure, the traction -p_outlet n on the outflow boundary, only with a nonzero
    # outlet_pressure, so that the forms are those without it otherwise.
    p_outlet = dolfinx.fem.Constant(mesh, float(outlet_pressure))

    def outlet_pressure_at(t):
        if outlet_pressure_ramp is None:
            return outlet_pressure
        s = min((t - t0) / outlet_pressure_ramp, 1.0)
        return outlet_pressure * 0.5 * (1.0 - np.cos(np.pi * s))

    # The momentum equation is multiplied by dt, and the mass equation and the mesh equation are not, as
    # in FSIForms.build_residual of fsi2_simplified, so that the SNES tolerances measure the same norm.
    momentum = A_T(u, u_old, v, v_old)
    momentum += A_P(u, p)
    momentum += theta * A_E(u, v, u_solid)
    momentum += (1.0 - theta) * A_E(u_old, v_old, u_old)
    if outlet_pressure != 0.0:
        n_outflow = ufl.FacetNormal(mesh)
        momentum += p_outlet * ufl.inner(n_outflow, dv) * ds(PHYSICAL_MARKERS["outflow"])
    residual = dt * momentum
    residual += A_I(u, v)

    # Add in u_s with zero constants for correct sparsity patterns
    residual += dolfinx.fem.Constant(mesh, 0.0) * ufl.inner(u, du) * dx_solid
    residual += dolfinx.fem.Constant(mesh, 0.0) * ufl.inner(v, du) * dx_solid

    # --------------------------------------------

    # Do-nothing condition
    # residual -= rho_f * nu_f * ufl.inner(ufl.grad(v).T * n, dv) * ds(PHYSICAL_MARKERS["outflow"])

    residual_blocked = ufl.extract_blocks(residual)
    # Set the quadrature degree before the Jacobian is derived from the residual, so that the Jacobian and
    # the interface ALE terms are integrated with the quadrature of the residual.
    residual_blocked = [fix_quadrature_degree(form, max_quadrature_degree) for form in residual_blocked]

    # The interface pressure traction terms change only the Jacobian, so they are not in the residual. Their
    # weight is that of the geometric factor at the new time level in the pressure term.
    traction_weight = theta if theta_weighted_ale else 1.0
    traction = None
    if interface_pressure_traction_jacobian:
        traction = interface_pressure_traction_form(
            dv,
            dt,
            theta,
            v,
            v_old,
            p,
            u,
            u_old,
            ds_interface_fluid,
            interface_pressure_traction_quadrature_degree,
            weight=traction_weight,
        )
    jacobian = jacobian_blocks(residual_blocked, [u, v, p], traction, max_quadrature_degree, momentum_block=1)

    pc_options = {
        "pc_type": "lu",
        "pc_factor_mat_solver_type": "mumps",
        "mat_mumps_icntl_14": 80,
        "mat_mumps_cntl_1": 1e-4,
    }

    problem = dolfinx.fem.petsc.NonlinearProblem(
        residual_blocked,
        [u, v, p],
        J=jacobian,
        bcs=bcs,
        petsc_options_prefix="fsi2_harmonic_fulljacobian_initialguess_",
        entity_maps=entity_maps,
        petsc_options={
            "ksp_type": "preonly",
            **pc_options,
            "snes_linesearch_type": "none",
            "snes_max_it": snes_max_it,
            "snes_atol": snes_atol,
            "snes_rtol": snes_rtol,
            "snes_stol": snes_stol,
            "snes_error_if_not_converged": False,
            "ksp_error_if_not_converged": False,
            # "snes_monitor": "ascii:output/logs/fsi2_harmonic_fulljacobian_initialguess_snes_log.txt",
            **({"snes_converged_reason": None} if snes_converged_reason_on else {}),
        },
    )

    # The checkpoints of a run with move_reference_domain also hold u_ref, which a restart reads
    # back; a run from another run's state takes u_ref from u instead.
    checkpointed = [u, v, p, u_ref] if move_reference_domain else [u, v, p]

    # (t, step) are the time and number of completed steps of the current state
    t, step, checkpointer, (output_path, output_path_p) = load_start_state(
        mesh,
        checkpointed if restart else [u, v, p],
        t0=t0,
        T=T,
        dt=dt_val,
        num_steps=num_steps,
        restart=restart,
        checkpoint_dir=checkpoint_dir,
        checkpoint_every=checkpoint_every,
        initial_state_dir=initial_state_dir,
        submeshes=[(fluid_mesh, fluid_cell_map)],
        output_paths=[output_path, output_path_p],
        write_vtx=vtx_save_every is not None,
    )
    if move_reference_domain and not restart:
        u_ref.x.array[:] = u.x.array

    writers = []
    if vtx_save_every is not None:
        writers = [dolfinx.io.VTXWriter(comm, output_path, [u, v]), dolfinx.io.VTXWriter(comm, output_path_p, [p])]

    # Quantities of interest: the displacement at the tip of the structure, and the drag and
    # lift on the obstacle and on the fluid side of the solid-fluid interface.
    spot_dof = find_point_dof(U, np.array([0.6, 0.2, 0.0], dtype=np.float64))
    drag_forms, lift_forms = drag_lift_forms(
        mesh,
        u,
        v,
        p,
        nu_f,
        rho_f,
        [ds(PHYSICAL_MARKERS["obstacle"]), ds_interface_fluid],
        entity_maps,
        max_quadrature_degree=max_quadrature_degree,
    )

    def write_output(t, step):
        """Write the QoI row, and every vtx_save_every steps the VTX snapshot, of the state at time t."""
        if vtx_save_every is not None and step % vtx_save_every == 0:
            for writer in writers:
                writer.write(t)

        u_spot = point_value(u, spot_dof)
        drag = assemble_force(drag_forms, comm)
        lift = assemble_force(lift_forms, comm)
        append_qoi_row(qoi_path, comm, t, drag, lift, u_spot)

    # Add extra callbacks to change how residual and jacobian is assembled,
    # to account for test function restriction on the interface.

    problem: dolfinx.fem.petsc.NonlinearProblem

    solver = problem.solver
    b_vec, (fem_residual, res_args, res_kargs) = solver.getFunction()
    J_mat, P_mat, (fem_jacobian, jac_args, jac_kargs) = solver.getJacobian()

    # Prevent possibly overwriting the sparsity pattern on zeroRows.
    problem.A.setOption(PETSc.Mat.Option.KEEP_NONZERO_PATTERN, True)

    # The quadrature degree set as for the residual above, before the derivatives are taken.
    res_miss_ufl = fix_quadrature_degree(
        rho_s * ufl.inner((u - u_old) / dt - theta * v - (1 - theta) * v_old, du) * dx_solid, max_quadrature_degree
    )
    res_miss = dolfinx.fem.form(res_miss_ufl)
    jac_uu = dolfinx.fem.form(ufl.derivative(res_miss_ufl, u, ufl.TrialFunction(U)))
    jac_uv = dolfinx.fem.form(ufl.derivative(res_miss_ufl, v, ufl.TrialFunction(V)))

    # Global rows of the interface u-dofs owned by this process. The owned rows
    # of the block matrix are numbered [u, v, p] from the start of the
    # ownership range, and every interface row is owned by a process that
    # located it, so zeroing owned rows covers all of them.
    dofs_d, num_owned_d = bc_deactivate.dof_indices()
    off_own, _ = problem.b.getAttr("_blocks")
    rows_d = (J_mat.getOwnershipRange()[0] + off_own[0] + dofs_d[:num_owned_d]).astype(PETSc.IntType)

    # The groups of NEST_GROUPS, as the global rows of the owned dofs in each. locate_dofs_topological
    # also finds the owned dofs on entities that only other ranks have marked, so each group has all
    # its owned rows.
    first_row = J_mat.getOwnershipRange()[0]

    def owned_rows(block: int, space: dolfinx.fem.FunctionSpace, dofs: np.ndarray | None = None) -> np.ndarray:
        """The global rows of the owned dofs among the (blocked) local ``dofs`` of ``space``, all
        of them if None, which is block ``block`` of [u, v, p]."""
        num_owned = space.dofmap.index_map.size_local
        dofs = np.arange(num_owned) if dofs is None else dofs[dofs < num_owned]
        bs = space.dofmap.index_map_bs
        return (first_row + off_own[block] + bs * dofs[:, None] + np.arange(bs)).ravel().astype(PETSc.IntType)

    solid_dofs_u = dolfinx.fem.locate_dofs_topological(U, mesh.topology.dim, cell_tags.find(PHYSICAL_MARKERS["solid"]))
    all_dofs_u = np.arange(U.dofmap.index_map.size_local)
    u_s_dofs = np.setdiff1d(solid_dofs_u, dofs_interface)
    groups = {
        "v": owned_rows(1, V),
        "p": owned_rows(2, P),
        "u_s": owned_rows(0, U, u_s_dofs),
        "u_int": owned_rows(0, U, dofs_interface),
        "u_f": owned_rows(0, U, np.setdiff1d(all_dofs_u, np.union1d(solid_dofs_u, dofs_interface))),
    }
    # With the same element for u and v, their dofs are numbered alike, and nest_data["v_rows"] holds the
    # rows of v at the dofs of the rows of u_s and u_int, in the same order, for the condensation of the solid.
    nest_data = {}
    if elements["U"] == elements["V"]:
        nest_data["v_rows"] = {"u_s": owned_rows(1, V, u_s_dofs), "u_int": owned_rows(1, V, dofs_interface)}
    nest_view = None  # made at the first assembly of the Jacobian, since blocks are only taken of an assembled matrix

    def zero_block(test_space, trial_space, **kwargs):
        return dolfinx.fem.form(
            ufl.ZeroBaseForm((ufl.TestFunction(test_space), ufl.TrialFunction(trial_space))),
            **kwargs,
        )

    res_post = [
        res_miss,  # rho_s[(u-u_old)/dt - θv - (1-θ)v_old]·du_u dx_solid
        dolfinx.fem.form(ufl.ZeroBaseForm((dv,))),
        dolfinx.fem.form(ufl.ZeroBaseForm((dp,))),
    ]

    jac_post = [
        [jac_uu, jac_uv, None],
        [None, zero_block(V, V), None],
        [None, None, zero_block(P, P)],
    ]

    bcs_post = [u_s_bc, *bcs]

    # The interface ALE terms of interface_ale, from the momentum and mass rows of the residual, with the
    # Dirichlet conditions of v. Made also for the callback, which may add them to a copy of the Jacobian.
    interface_ale_terms = None
    if condense_solid and (interface_ale or jacobian_callback is not None):
        interface_ale_terms = InterfaceALE(
            residual_blocked[1:],
            u,
            V,
            cell_tags,
            facet_tags,
            PHYSICAL_MARKERS["ALE_fluid"],
            PHYSICAL_MARKERS["solid_fluid_interface"],
            entity_maps,
            bcs=[inflow_bc, noslip_bc],
            theta=theta_val,
            dt=dt_val,
            quadrature_degree=interface_ale_quadrature_degree,
            rows=interface_ale_rows,
            block_spaces=(U, V, P),
            v_block=1,
        )
        nest_data["interface_ale"] = interface_ale_terms

    if jacobian_callback is not None:
        spaces = (U, V, P)
        diagonal = [zero_block(space, space) for space in spaces]

        def layout(blocks: dict) -> list:
            """Blocked bilinear forms over (U, V, P) with the forms ``blocks[(row, col)]`` and zero diagonal
            blocks elsewhere, so that the matrix has the layout of the Jacobian."""
            forms = [[diagonal[i] if i == j else None for j in range(3)] for i in range(3)]
            for (i, j), form in blocks.items():
                forms[i][j] = dolfinx.fem.form(form, entity_maps=entity_maps)
            return forms

        # The fluid terms of the (v, p) rows that depend on u, as the residual has them: the momentum
        # terms multiplied by dt, and the theta-weighted terms of the new state only, since those of the
        # old state do not depend on u; the mesh transport whole, since with ``theta_weighted_ale`` its old
        # part depends on u through the mesh velocity. Each is one integral of the residual, written as there, so that
        # fix_quadrature_degree gives it the degree it has in the residual and their derivatives sum to
        # those of the residual.
        F_u = ufl.Identity(mesh.geometry.dim) + ufl.grad(u)
        J_u = ufl.det(F_u)
        J_old = ufl.det(ufl.Identity(mesh.geometry.dim) + ufl.grad(u_old))
        momentum_terms = {
            "fluid inertia": rho_f * (0.5 * (J_u + J_old)) * ufl.inner((v - v_old) / dt, dv) * dx_fluid,
            "mesh transport": -mesh_transport(u, u_old, v, v_old),
            "fluid convection": theta * rho_f * J_u * ufl.inner(ufl.grad(v) * ufl.inv(F_u) * v, dv) * dx_fluid,
            "fluid viscous": theta
            * ufl.inner(J_u * Fluid.NS_velocity(u, v, nu_f, rho_f) * ufl.inv(F_u).T, ufl.grad(dv))
            * dx_fluid,
            "pressure": ufl.inner(Fluid.NS_pressure(p) * pressure_geometry(u, u_old), ufl.grad(dv)) * dx_fluid,
        }
        du_trial = ufl.TrialFunction(U)

        def fixed_derivative(form):
            return ufl.derivative(fix_quadrature_degree(form, max_quadrature_degree), u, du_trial)

        fluid_ale_forms = {name: layout({(1, 0): fixed_derivative(dt * form)}) for name, form in momentum_terms.items()}
        mass_term = ufl.div(J_u * ufl.inv(F_u) * v) * dp * dx_fluid
        fluid_ale_forms["mass"] = layout({(2, 0): fixed_derivative(mass_term)})
        nest_data["fluid_ale"] = FluidALEDerivative(fluid_ale_forms, bcs_post)

        # dt times the pressure's traction on the interface, from the fluid side; FacetNormal is the outward
        # normal of the fluid cell of each facet of ds_interface_fluid. In the columns of u, and, as the
        # interface pressure traction terms give it, in those of v.
        normal = ufl.FacetNormal(mesh)
        pressure_traction = fix_quadrature_degree(
            dt * traction_weight * ufl.inner(-p * ufl.cofac(F_u) * normal, dv) * ds_interface_fluid,
            max_quadrature_degree,
        )
        nest_data["pressure_traction"] = FluidALEDerivative(
            {"pressure traction": layout({(1, 0): ufl.derivative(pressure_traction, u, du_trial)})}, bcs_post
        )
        traction_terms = fix_quadrature_degree(
            interface_pressure_traction_form(
                dv,
                dt,
                theta,
                v,
                v_old,
                p,
                u,
                u_old,
                ds_interface_fluid,
                interface_pressure_traction_quadrature_degree,
                weight=traction_weight,
            ),
            max_quadrature_degree,
        )
        nest_data["pressure_traction_v"] = FluidALEDerivative(
            {"pressure traction": layout({(1, 1): ufl.derivative(traction_terms, v, ufl.TrialFunction(V))})},
            bcs_post,
        )

        if elements["U"] == elements["V"]:
            nest_data["relabelling"] = _relabelling(mesh, V, v, F_u, J_mat, first_row, off_own)
        # The coordinates of the owned nodes of V and dofs of P, in the reference configuration
        gdim = mesh.geometry.dim
        nest_data["coordinates"] = {
            space_name: space.tabulate_dof_coordinates()[: space.dofmap.index_map.size_local, :gdim]
            for space_name, space in (("V", V), ("P", P))
        }

    # The rows of (v, p) and the columns of the displacement, whose entries J_0 zeroes.
    fluid_rows = np.concatenate([groups[name] for name in FLUID_ROWS])
    displacement_cols = np.concatenate([groups[name] for name in DISPLACEMENT_GROUPS])
    bcs_rows = dolfinx.fem.bcs_by_block(dolfinx.fem.extract_function_spaces(res_post), bcs_post)
    bcs_cols = dolfinx.fem.bcs_by_block(dolfinx.fem.extract_function_spaces(jac_post, 1), bcs_post)

    def pre_jacobian(x: PETSc.Vec, J: PETSc.Mat) -> None:
        pass

    def post_jacobian(x: PETSc.Vec, J: PETSc.Mat) -> None:
        J.zeroRows(rows_d, diag=0.0)

        dolfinx.fem.petsc.assemble_matrix(J, jac_post, bcs=[u_s_bc, *bcs])
        J.assemble()

    def wrapped_jacobian(snes: PETSc.SNES, x: PETSc.Vec, J: PETSc.Mat, P: PETSc.Mat) -> None:
        pre_jacobian(x, J)
        fem_jacobian(snes, x, J, P, *jac_args, **jac_kargs)
        post_jacobian(x, J)
        if approximate_jacobian:
            # J_0, then the interface ALE terms; the interface pressure traction terms are in the (v, v) block
            # already, from the form the Jacobian is derived from.
            zero_entries(J, fluid_rows, displacement_cols)
            if interface_ale:
                interface_ale_terms.add(J)
        if jacobian_callback is not None:
            nonlocal nest_view
            if nest_view is None:
                nest_view = NestView(J, [groups[name] for name in NEST_GROUPS], list(NEST_GROUPS), nest_data)
            else:
                nest_view.update()
            jacobian_callback(snes, nest_view)

    def pre_residual(x: PETSc.Vec, b: PETSc.Vec) -> None:
        pass

    def post_residual(x: PETSc.Vec, b: PETSc.Vec) -> None:

        dolfinx.fem.petsc.set_bc(b, [[bc_deactivate], [], []], alpha=0.0)  # zero restricted rows

        with b.localForm() as bl:
            # Remove ghost-entries.
            bl.array[b.getLocalSize() :] = 0.0

        dolfinx.fem.petsc.assemble_vector(
            b,
            res_post,
        )
        dolfinx.fem.petsc.apply_lifting(b, jac_post, bcs=bcs_cols, x0=x, alpha=-1.0)

        b.ghostUpdate(PETSc.InsertMode.ADD, PETSc.ScatterMode.REVERSE)

        dolfinx.fem.petsc.set_bc(b, bcs_rows, x0=x, alpha=-1.0)

        b.ghostUpdate(PETSc.InsertMode.INSERT, PETSc.ScatterMode.FORWARD)

        pass

    def wrapped_residual(snes: PETSc.SNES, x: PETSc.Vec, b: PETSc.Vec) -> None:
        pre_residual(x, b)  # x is not yet assigned to u here
        fem_residual(snes, x, b, *res_args, **res_kargs)
        post_residual(x, b)  # u is now updated and b assembled (BCs applied)

    solver.setJacobian(wrapped_jacobian, J_mat, P_mat)
    solver.setFunction(wrapped_residual, b_vec)

    if predict_displacements:
        if elements["U"] != elements["V"]:
            raise ValueError(
                f"The prediction needs the same element for U and V, not {elements['U']} and {elements['V']}"
            )
        # U and V have the same element on the same mesh, so their dofs are numbered alike, and the
        # prediction u = u_old + dt * v_old holds dof by dof on the solid cells, the interface
        # included. The solid dofs hold the owned ones, also where the owner has no solid cell.
        block_size = U.dofmap.index_map_bs

        def unrolled(dofs: np.ndarray) -> np.ndarray:
            return (block_size * dofs[:, None] + np.arange(block_size)).ravel()

        solid_u = unrolled(solid_dofs_u)

        # The increment w of the fluid displacement lives on the fluid submesh, with the element of
        # u, zero on the outer fluid boundary and dt * v_old on the interface. The dofmaps of the
        # fluid cells give the dof of u at each local dof of w. Every dof of w on a rank lies in one
        # of its fluid cells, so this covers the owned and ghost dofs.
        U_f = dolfinx.fem.functionspace(fluid_mesh, elements["U"])
        w = dolfinx.fem.Function(U_f, name="w")
        w_bc_func = dolfinx.fem.Function(U_f)
        fluid_mesh.topology.create_connectivity(fluid_mesh.topology.dim - 1, fluid_mesh.topology.dim)
        w_bc = dolfinx.fem.dirichletbc(
            w_bc_func,
            dolfinx.fem.locate_dofs_topological(
                U_f, fluid_mesh.topology.dim - 1, dolfinx.mesh.exterior_facet_indices(fluid_mesh.topology)
            ),
        )
        extension = harmonic_mesh_motion(
            w,
            [w_bc],
            petsc_options_prefix="fsi2_harmonic_fulljacobian_initialguess_extension_",
            max_quadrature_degree=max_quadrature_degree,
        )
        fluid_cells = all_cells(fluid_mesh)
        fluid_parent_cells = fluid_cell_map.sub_topology_to_topology(fluid_cells, inverse=False)
        u_dof_of_w = np.empty(U_f.dofmap.index_map.size_local + U_f.dofmap.index_map.num_ghosts, dtype=np.int32)
        u_dof_of_w[U_f.dofmap.list[fluid_cells]] = U.dofmap.list[fluid_parent_cells]
        u_of_w = unrolled(u_dof_of_w)  # the dof of u at each unrolled dof of w
        fluid_facet_tags = dolfinx.mesh.transfer_meshtags_to_submesh(
            facet_tags, fluid_mesh, fluid_vertex_map, fluid_cell_map
        )
        interface_w = unrolled(
            dolfinx.fem.locate_dofs_topological(
                U_f,
                fluid_mesh.topology.dim - 1,
                fluid_facet_tags.find(PHYSICAL_MARKERS["solid_fluid_interface"]),
                remote=True,
            )
        )

        def predict(snes: PETSc.SNES, x: PETSc.Vec) -> None:
            """Set the initial guess x of the Newton solve to the predicted displacement, with v and p
            of the previous step. Called by SNES before the residual of the initial guess, when the
            functions still hold the previous step."""
            # From v_old, not u: a rank may hold an interface dof only through a fluid cell.
            w_bc_func.x.array[interface_w] = dt_val * v_old.x.array[u_of_w[interface_w]]
            extension.solve()
            u.x.array[u_of_w] = u_old.x.array[u_of_w] + w.x.array
            u.x.array[solid_u] = u_old.x.array[solid_u] + dt_val * v_old.x.array[solid_u]
            u.x.scatter_forward()
            dolfinx.fem.petsc.assign([u, v, p], x)

        solver.setInitialGuess(predict)

    init_qoi_file(qoi_path, comm, restart, t, dt_val)
    if newton_log_path is not None:
        newton_log = NewtonLog(newton_log_path, field_blocks(problem, ["u", "v", "p"]), comm, restart, t, dt_val)
        solver.setMonitor(newton_log)

    if not restart:
        write_output(t, step)

    if mesh.comm.rank == 0:
        print("", flush=True)
    mesh.comm.barrier()

    first_step = step
    start = timer()
    while step < num_steps:
        t = t0 + (step + 1) * dt_val
        inflow_bc_func.interpolate(InflowFunc(t))
        p_outlet.value = outlet_pressure_at(t)
        inflow_bc_func.x.scatter_forward()

        u_old.x.array[:] = u.x.array[:]
        v_old.x.array[:] = v.x.array[:]

        if comm.rank == 0:
            print(f"\n{t = :.3f}")

        if newton_log_path is not None:
            newton_log.start_step(t)
        problem.solve()
        check_converged(problem, f"t = {t:.4f}", writers=writers)

        if comm.rank == 0:
            sys.stdout.flush()

        step += 1
        write_output(t, step)

        if checkpoint_every is not None and step % checkpoint_every == 0:
            checkpointer.write(checkpointed, t, step, dt_val, t0)

    end = timer()
    if comm.rank == 0:
        print(f"\n{comm.size = }")
        print(f"Elapsed time: {end - start:.3f} s")
        print(f"Time per step: {(end - start) / max(step - first_step, 1):.3f} s")
        print(f"\nSolver setup:\n  Quadrature degree: {quadrature_description(max_quadrature_degree)}")
        initial_guess = "the previous step"
        if predict_displacements:
            initial_guess = "u = u_old + dt * v_old on the solid, and its harmonic extension on the fluid"
        print(f"  Initial guess: {initial_guess}")
        print(f"  Solid displacement condensed out of the solid stress: {condense_solid}")
        ale = interface_ale_description(interface_ale, interface_ale_quadrature_degree, interface_ale_rows)
        print(f"  Interface ALE: {ale}")
        print(
            "  Interface pressure traction terms: "
            + interface_pressure_traction_description(
                interface_pressure_traction_jacobian, interface_pressure_traction_quadrature_degree
            )
        )
        if outlet_pressure != 0.0:
            ramp = "at once" if outlet_pressure_ramp is None else f"over {outlet_pressure_ramp:g} s"
            print(f"  Outlet pressure: {outlet_pressure:g} Pa, applied {ramp}")

    for writer in writers:
        writer.close()

    if plot_matrices:
        from xfsi_solver.tools.matrix_blocks import matrix_blocks_dir, plot_matrix_blocks

        # The Jacobian Newton would solve with at the final state, after jacobian_callback, which may
        # change it, such as J_0_jacobian_hook.
        dolfinx.fem.petsc.assign([u, v, p], problem.x)
        wrapped_jacobian(solver, problem.x, J_mat, P_mat)

        # The owned u dofs supported on solid cells, the interface included, are u_S in eq. (1); the
        # others are u_I.
        rows_u = np.union1d(np.union1d(groups["u_s"], groups["u_int"]), groups["u_f"])
        rows_u_solid = np.union1d(groups["u_s"], groups["u_int"])
        rows_v, rows_p, rows_u_fluid = groups["v"], groups["p"], groups["u_f"]
        partitions = {
            "storage": ([rows_u, rows_v, rows_p], ["$u$", "$v$", "$p$"]),
            "eq1": ([rows_u_solid, rows_v, rows_p, rows_u_fluid], ["$u_S$", "$v$", "$p$", "$u_I$"]),
            "split": ([rows_v, rows_p, rows_u_solid, rows_u_fluid], ["$v$", "$p$", "$u_S$", "$u_I$"]),
            "nest": ([groups[name] for name in NEST_GROUPS], ["$v$", "$p$", "$u_s$", "$u_{int}$", "$u_f$"]),
        }
        if plot_matrices_dir is None:
            plot_matrices_dir = matrix_blocks_dir(__file__)
        title = "Full Jacobian" if jacobian_callback is None else f"Jacobian after {jacobian_callback.__name__}"
        plot_matrix_blocks(J_mat, partitions, title, plot_matrices_dir, t)

    # Destroying the MUMPS factorization is collective, so destroy it on all ranks here instead of leaving it
    # to garbage collection, which can run at different points on different ranks, such as after rank 0 has
    # plotted the matrices. Collect garbage first, on all ranks at once, so that no rank keeps a petsc4py
    # wrapper of the SNES, its KSP or PC alive in a reference cycle, which a later collection would destroy
    # on that rank alone, and reset the KSP, which destroys the factorizations of its PC, also those of a
    # fieldsplit set up by jacobian_callback, at the same point on all ranks, whatever still refers to it.
    gc.collect()
    solver.getKSP().reset()
    solver.destroy()
    if predict_displacements:
        extension.destroy()
    if nest_view is not None:
        nest_view.destroy()
    for name in ("fluid_ale", "pressure_traction", "pressure_traction_v"):
        if name in nest_data:
            nest_data[name].destroy()

    return


def main():
    import argparse

    parser = argparse.ArgumentParser()
    parser.add_argument("--restart", action="store_true", help="continue from the latest checkpoint")
    parser.add_argument("--initial-state-dir", help="start from the latest checkpoint of another run in this directory")
    args = parser.parse_args()

    mesh_path = "data/meshes/fsi2/mesh_sec.xdmf"
    dt_val = 0.0025
    T = 16.0 + 2 * dt_val
    output_path = "output/pv/fsi2_harmonic_fulljacobian_initialguess.bp"
    output_path_p = "output/pv/fsi2_harmonic_fulljacobian_initialguess_p.bp"
    qoi_path = "output/qoi/fsi2_harmonic_fulljacobian_initialguess.txt"
    newton_log_path = "output/qoi/fsi2_harmonic_fulljacobian_initialguess_newton.txt"
    checkpoint_dir = "output/checkpoints/fsi2_harmonic_fulljacobian_initialguess"
    checkpoint_every = None
    vtx_save_every = None
    max_quadrature_degree = None  # Default None, no cap.
    # With condense_solid and J_0_jacobian_hook, the Newton iteration is that of fsi2_simplified, with
    # harmonic mesh motion.
    condense_solid = True
    # condense_solid = False
    restart = args.restart
    # A snapshot of the biharmonic mesh motion of fsi2_simplified, so the mesh motion is measured
    # against its domain, with move_reference_domain.
    initial_state_dir = args.initial_state_dir or "output/snapshots/fsi2_simplified/t16.0000"
    solve(
        mesh_path=mesh_path,
        T=T,
        dt_val=dt_val,
        output_path=output_path,
        output_path_p=output_path_p,
        qoi_path=qoi_path,
        newton_log_path=newton_log_path,
        checkpoint_dir=checkpoint_dir,
        checkpoint_every=checkpoint_every,
        vtx_save_every=vtx_save_every,
        max_quadrature_degree=max_quadrature_degree,
        restart=restart,
        initial_state_dir=initial_state_dir,
        move_reference_domain=True,
        condense_solid=condense_solid,
        jacobian_callback=J_0_jacobian_hook,
        # jacobian_callback=interface_ale_jacobian_hook,  # J_0 with the ALE derivatives at the interface kept
        # jacobian_callback=schur_u_s_jacobian_hook,
        # jacobian_callback=exact_solid_condensation_hook,
        # jacobian_callback=schur_mesh_jacobian_hook,  # about 65 s and 70M nonzeros per Jacobian on mesh_sec
        # jacobian_callback=diagonal_schur_mesh_jacobian_hook,
        plot_matrices=True,
    )

    if MPI.COMM_WORLD.rank == 0:
        plot_run_qois(qoi_path, T)


if __name__ == "__main__":
    main()
