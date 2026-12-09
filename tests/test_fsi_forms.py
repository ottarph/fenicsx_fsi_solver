"""The residual of FSIForms with the solid materials, on a unit square (2D, plane strain) and a unit cube (3D),
each split into a fluid and a solid half."""

import dolfinx
import dolfinx.fem.petsc
import numpy as np
import pytest
import ufl
from mpi4py import MPI

from xfsi_solver.fsi.forms import FSIForms
from xfsi_solver.fsi.materials import MR3_FSI2_MATCHED

FLUID, SOLID = 1, 2
DT, THETA = 0.0025, 0.5025
LAMBDA_S, MU_S = 2.0e6, 5.0e5
MR3 = MR3_FSI2_MATCHED | {"D1": 2.0 / (LAMBDA_S + 2.0 * MU_S / 3.0)}


def fields(dim, *components):
    """The interpolation callable of the 2D vector field ``components`` (functions of x), with in 3D a third
    component that couples z, so that the 3D deformations are not plane."""
    third = {
        "u_s_old": lambda x: 0.1 * x[0] * x[2] - 0.05 * x[1],
        "u_f_old": lambda x: 0.01 * x[0] * x[2],
        "u_f": lambda x: 0.011 * x[0] * x[2],
        "v_old": lambda x: 0.3 * (x[1] - 0.5),
        "v": lambda x: 0.35 * (x[1] - 0.5) + 0.1 * x[2] ** 2,
    }

    def make(name):
        if dim == 2:
            return lambda x: np.stack([c(x) for c in components])
        return lambda x: np.stack([*(c(x) for c in components), third[name](x)])

    return make


@pytest.fixture(params=[2, 3], ids=["2d", "3d"])
def setup(request):
    dim = request.param
    if dim == 2:
        mesh = dolfinx.mesh.create_unit_square(MPI.COMM_SELF, 4, 4)
    else:
        mesh = dolfinx.mesh.create_unit_cube(MPI.COMM_SELF, 2, 2, 2)
    num_cells = mesh.topology.index_map(dim).size_local
    midpoints = dolfinx.mesh.compute_midpoints(mesh, dim, np.arange(num_cells, dtype=np.int32))
    cell_tags = dolfinx.mesh.meshtags(
        mesh, dim, np.arange(num_cells, dtype=np.int32), np.where(midpoints[:, 0] < 0.5, FLUID, SOLID)
    )
    dx = ufl.Measure("dx", domain=mesh, subdomain_data=cell_tags)
    V = dolfinx.fem.functionspace(mesh, ("Lagrange", 2, (dim,)))
    P = dolfinx.fem.functionspace(mesh, ("Lagrange", 1))
    dv, dp = ufl.TestFunctions(ufl.MixedFunctionSpace(V, P))
    v, v_old, u_f, u_f_old, u_s_old = (dolfinx.fem.Function(V) for _ in range(5))
    p = dolfinx.fem.Function(P)

    # A bending-like finite deformation with J in about [0.85, 1.15], the velocity of a rotation, and a pressure
    f = fields(dim, lambda x: 0.15 * x[0] * x[1] - 0.05 * x[1] ** 2, lambda x: 0.2 * x[0] ** 2 + 0.1 * x[1])
    u_s_old.interpolate(f("u_s_old"))
    u_f_old.interpolate(fields(dim, lambda x: 0.02 * x[0] * x[1], lambda x: -0.01 * x[0] ** 2)("u_f_old"))
    u_f.interpolate(fields(dim, lambda x: 0.021 * x[0] * x[1], lambda x: -0.011 * x[0] ** 2)("u_f"))
    v_old.interpolate(fields(dim, lambda x: -(x[1] - 0.5), lambda x: x[0] - 0.5)("v_old"))
    v.interpolate(
        fields(dim, lambda x: -1.1 * (x[1] - 0.5) + 0.3 * x[0] ** 2, lambda x: (x[0] - 0.5) - 0.2 * x[1])("v")
    )
    p.interpolate(lambda x: 100.0 * x[0])

    def forms(rho_f=1e3, rho_s=1e4, quadrature_degree=None, mass_geometry_weight=0.5, **material):
        measure = dx if quadrature_degree is None else dx(metadata={"quadrature_degree": quadrature_degree})
        values = dict(rho_f=rho_f, nu_f=1e-3, rho_s=rho_s, mu_s=MU_S, lambda_s=LAMBDA_S, dt=DT, theta=THETA)
        constants = {name: dolfinx.fem.Constant(mesh, value) for name, value in values.items()}
        if "mooney_rivlin_3" in material:
            material["mooney_rivlin_3"] = {
                k: dolfinx.fem.Constant(mesh, val) for k, val in material["mooney_rivlin_3"].items()
            }
        return FSIForms(
            dv=dv,
            dp=dp,
            dx_fluid=measure(FLUID),
            dx_solid=measure(SOLID),
            mass_geometry_weight=mass_geometry_weight,
            **constants,
            **material,
        )

    return forms, v, v_old, p, u_f, u_f_old, u_s_old


def assemble_momentum(residual):
    """The momentum block of the residual, as an array."""
    return dolfinx.fem.assemble_vector(dolfinx.fem.form(ufl.extract_blocks(residual)[0])).array.copy()


@pytest.mark.parametrize("C11", [MR3["C11"], 0.0], ids=["C11", "C11_0"])
def test_mooney_rivlin_3_residual_jacobian_in_v_through_the_condensed_displacement(setup, C11):
    """The momentum residual, with u_s = u_s_old + dt ((1 - theta) v_old + theta v), is differentiated in v,
    so the solid stress enters the Jacobian through the condensed displacement. With rho_f = rho_s = 0, the
    momentum residual depends on v only through it, and the Taylor remainder ||R(v + h dv) - R(v) - h J dv||
    is O(h^2); with the stress cut off from v, J dv would vanish and the remainder be O(h)."""
    forms, v, v_old, p, u_f, u_f_old, u_s_old = setup
    fsi_forms = forms(solid_material="mooney_rivlin_3", mooney_rivlin_3=MR3 | {"C11": C11}, rho_f=0.0, rho_s=0.0)
    residual = fsi_forms.build_residual(v, v_old, p, u_f, u_f_old, u_s_old)
    direction = dolfinx.fem.Function(v.function_space)
    direction.interpolate(
        lambda x: np.stack([np.sin(3 * x[1]) * x[0], np.cos(2 * x[0]) * x[1], x[0] * x[2]][: v.ufl_shape[0]])
    )
    tangent = dolfinx.fem.form(ufl.derivative(ufl.extract_blocks(residual)[0], v, direction))
    J_direction = dolfinx.fem.assemble_vector(tangent).array.copy()

    R0 = assemble_momentum(residual)
    v0 = v.x.array.copy()
    remainders, first_order = [], []
    for h in (0.4, 0.2, 0.1):
        v.x.array[:] = v0 + h * direction.x.array
        difference = assemble_momentum(residual) - R0
        first_order.append(np.linalg.norm(difference))
        remainders.append(np.linalg.norm(difference - h * J_direction))
    v.x.array[:] = v0
    # The tangent carries the change of the residual, which is nonzero and first order in h
    assert np.linalg.norm(J_direction) > 0
    assert remainders[-1] < 1e-2 * first_order[-1]
    rates = np.log2(np.array(remainders[:-1]) / np.array(remainders[1:]))
    np.testing.assert_allclose(rates, 2.0, atol=0.1)


def test_mooney_rivlin_3_c11_changes_the_solid_residual_at_finite_strain(setup):
    """At the finite deformation of the fixture, the third term changes the solid stress noticeably."""
    forms, v, v_old, p, u_f, u_f_old, u_s_old = setup
    with_c11 = assemble_momentum(forms(solid_material="mooney_rivlin_3", mooney_rivlin_3=MR3).A_E_solid(u_s_old))
    without = assemble_momentum(
        forms(solid_material="mooney_rivlin_3", mooney_rivlin_3=MR3 | {"C11": 0.0}).A_E_solid(u_s_old)
    )
    assert np.linalg.norm(with_c11 - without) > 0.01 * np.linalg.norm(without)


def test_stvk_is_the_default_solid(setup):
    forms, v, v_old, p, u_f, u_f_old, u_s_old = setup
    default = assemble_momentum(forms().build_residual(v, v_old, p, u_f, u_f_old, u_s_old))
    stvk = assemble_momentum(forms(solid_material="stvk").build_residual(v, v_old, p, u_f, u_f_old, u_s_old))
    np.testing.assert_array_equal(default, stvk)
    mr3 = assemble_momentum(
        forms(solid_material="mooney_rivlin_3", mooney_rivlin_3=MR3).build_residual(v, v_old, p, u_f, u_f_old, u_s_old)
    )
    assert not np.allclose(mr3, default)


@pytest.mark.parametrize(
    "material",
    [
        {"solid_material": "neo_hookean"},
        {"solid_material": "mooney_rivlin_3"},
        {"solid_material": "mooney_rivlin_3", "mooney_rivlin_3": {"C10": 0.0, "C01": 1.0, "C11": 0.0}},
        {"mooney_rivlin_3": MR3},
    ],
    ids=["unknown", "no_coefficients", "no_D1", "coefficients_without_material"],
)
def test_fsi_forms_reject_an_inconsistent_material(setup, material):
    forms = setup[0]
    with pytest.raises(ValueError):
        forms(**material)


def reference_residual(f, v, v_old, p, u_f, u_f_old, u_s_old):
    """The FSI residual with the St. Venant-Kirchhoff solid, written out directly from the Cauchy stresses
    pulled back with J (.) F^-T, the inverse deformation gradients and div(J F^-1 v), independently of the
    cofactor forms of FSIForms."""
    dim = v.ufl_shape[0]
    Id = ufl.Identity(dim)
    dt, theta, rho_f, nu_f = f.dt, f.theta, f.rho_f, f.nu_f

    def kinematics(u):
        F = Id + ufl.grad(u)
        return F, ufl.det(F), ufl.inv(F)

    def fluid(v, u, w):
        F, J, Fi = kinematics(u)
        sigma = rho_f * nu_f * (ufl.grad(v) * Fi + Fi.T * ufl.grad(v).T)
        viscous = ufl.inner(J * sigma * Fi.T, ufl.grad(f.dv))
        convection = rho_f * J * ufl.inner(ufl.grad(v) * Fi * (v - w), f.dv)
        return (viscous + convection) * f.dx_fluid

    def solid(u):
        F, J, Fi = kinematics(u)
        E = 0.5 * (F.T * F - Id)
        sigma = F * (f.lambda_s * ufl.tr(E) * Id + 2.0 * f.mu_s * E) * F.T / J
        return ufl.inner(J * sigma * Fi.T, ufl.grad(f.dv)) * f.dx_solid

    F, J, Fi = kinematics(u_f)
    F_old, J_old, Fi_old = kinematics(u_f_old)
    w = (u_f - u_f_old) / dt
    acceleration = ufl.inner((v - v_old) / dt, f.dv)
    residual = dt * rho_f * 0.5 * (J + J_old) * acceleration * f.dx_fluid + dt * f.rho_s * acceleration * f.dx_solid
    residual += ufl.div(J * Fi * v) * f.dp * f.dx_fluid
    geometry = theta * J * Fi.T + (1.0 - theta) * J_old * Fi_old.T
    residual += dt * ufl.inner(-p * Id * geometry, ufl.grad(f.dv)) * f.dx_fluid
    residual += dt * theta * fluid(v, u_f, w) + dt * (1.0 - theta) * fluid(v_old, u_f_old, w)
    u_s = u_s_old + dt * ((1.0 - theta) * v_old + theta * v)
    residual += dt * theta * solid(u_s) + dt * (1.0 - theta) * solid(u_s_old)
    return residual


def test_residual_and_jacobian_match_the_reference_formulation(setup):
    """The residual and its derivatives in v and p agree with the directly written formulation to rounding,
    when both are integrated with the same quadrature rule: the cofactor forms are pointwise identities."""
    forms, v, v_old, p, u_f, u_f_old, u_s_old = setup
    fsi_forms = forms(quadrature_degree=8)
    args = (v, v_old, p, u_f, u_f_old, u_s_old)
    new, reference = fsi_forms.build_residual(*args), reference_residual(fsi_forms, *args)

    direction_v = dolfinx.fem.Function(v.function_space)
    direction_v.interpolate(
        lambda x: np.stack([np.sin(3 * x[1]) * x[0], np.cos(2 * x[0]) * x[1], x[0] * x[2]][: v.ufl_shape[0]])
    )
    direction_p = dolfinx.fem.Function(p.function_space)
    direction_p.interpolate(lambda x: np.cos(2 * x[1]) + x[0])

    def assemble(residual):
        blocks = ufl.extract_blocks(residual)
        vectors = []
        for block in blocks:
            for form in (block, ufl.derivative(block, v, direction_v), ufl.derivative(block, p, direction_p)):
                form = ufl.algorithms.expand_derivatives(form)
                if form.empty():
                    vectors.append(None)
                    continue
                vectors.append(dolfinx.fem.assemble_vector(dolfinx.fem.form(form)).array.copy())
        return vectors

    for a, b in zip(assemble(new), assemble(reference), strict=True):
        assert (a is None) == (b is None)
        if a is not None:
            np.testing.assert_allclose(a, b, rtol=1e-12, atol=1e-12 * np.abs(b).max())


def test_mass_geometry_weight_sets_the_time_derivative_geometry(setup):
    """The fluid time derivative is rho_f (a J + (1 - a) J_old) (v - v_old) / dt: a = 1/2 by default (the
    midpoint), and a = 1 takes J at the new time level."""
    forms, v, v_old, p, u_f, u_f_old, u_s_old = setup
    fsi_forms = forms()
    J, J_old = (ufl.det(ufl.Identity(v.ufl_shape[0]) + ufl.grad(u)) for u in (u_f, u_f_old))

    def expected(J_a):
        fluid = fsi_forms.rho_f * J_a * ufl.inner((v - v_old) / fsi_forms.dt, fsi_forms.dv) * fsi_forms.dx_fluid
        solid = fsi_forms.rho_s * ufl.inner((v - v_old) / fsi_forms.dt, fsi_forms.dv) * fsi_forms.dx_solid
        return assemble_momentum(fluid + solid)

    default = assemble_momentum(fsi_forms.A_T_mass(v, v_old, u_f, u_f_old))
    np.testing.assert_allclose(default, expected(0.5 * (J + J_old)), rtol=1e-12, atol=1e-9)
    new = assemble_momentum(forms(mass_geometry_weight=1.0).A_T_mass(v, v_old, u_f, u_f_old))
    np.testing.assert_allclose(new, expected(J), rtol=1e-12, atol=1e-9)
    # J differs from J_old on the fixture, so the weight is seen
    assert not np.allclose(new, default)
