"""The residual of FSIForms with the solid materials, on a unit square (2D, plane strain) and a unit cube (3D),
each split into a fluid and a solid half."""

import dolfinx
import dolfinx.fem.petsc
import numpy as np
import pytest
import ufl
from mpi4py import MPI

from xfsi_solver.fsi.forms import (
    FSIForms,
    IncompressibleMooneyRivlin,
    MooneyRivlin3,
    NavierStokes,
    Stokes,
    StVenantKirchhoff,
)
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

    def forms(rho_f=1e3, rho_s=1e4, quadrature_degree=None, solid=None, fluid=None):
        measure = dx if quadrature_degree is None else dx(metadata={"quadrature_degree": quadrature_degree})
        if solid is None:
            solid = StVenantKirchhoff(rho=rho_s, mu=MU_S, lambda_=LAMBDA_S)
        if fluid is None:
            fluid = NavierStokes(rho=rho_f, nu=1e-3)
        fsi_forms = FSIForms(mesh, fluid=fluid, solid=solid, dt=DT, theta=THETA)
        return Forms(fsi_forms, fsi_forms.terms({"v": dv, "p": dp}, measure(FLUID), measure(SOLID)))

    return forms, v, v_old, p, u_f, u_f_old, u_s_old


class Forms:
    """The FSIForms ``fsi_forms`` with the terms ``terms`` of the test functions of the fixture."""

    def __init__(self, fsi_forms, terms):
        self.fsi_forms, self.terms = fsi_forms, terms
        self.dt, self.theta = fsi_forms.dt, fsi_forms.theta
        self.dv, self.dp = terms.tests["v"], terms.tests["p"]
        self.dx_fluid, self.dx_solid = terms.dx_fluid, terms.dx_solid
        for name, constant in fsi_forms.constants.items():
            setattr(self, name, constant)

    def build_residual(self, v, v_old, p, u_f, u_f_old, u_s_old):
        return self.fsi_forms.residual(self.terms, v, v_old, p, u_f, u_f_old, u_s_old)

    def A_E_solid(self, u):
        return self.terms.A_E_solid(u)


def mooney_rivlin_3(rho_s=1e4, **changes):
    return MooneyRivlin3.from_coefficients(rho_s, MR3 | changes)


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
    fsi_forms = forms(solid=mooney_rivlin_3(rho_s=0.0, C11=C11), rho_f=0.0)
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
    with_c11 = assemble_momentum(forms(solid=mooney_rivlin_3()).A_E_solid(u_s_old))
    without = assemble_momentum(forms(solid=mooney_rivlin_3(C11=0.0)).A_E_solid(u_s_old))
    assert np.linalg.norm(with_c11 - without) > 0.01 * np.linalg.norm(without)


def test_mooney_rivlin_3_differs_from_stvk(setup):
    forms, v, v_old, p, u_f, u_f_old, u_s_old = setup
    stvk = assemble_momentum(forms().build_residual(v, v_old, p, u_f, u_f_old, u_s_old))
    mr3 = assemble_momentum(forms(solid=mooney_rivlin_3()).build_residual(v, v_old, p, u_f, u_f_old, u_s_old))
    assert not np.allclose(mr3, stvk)


@pytest.mark.parametrize(
    "coefficients",
    [
        {"C10": 0.0, "C01": 1.0, "C11": 0.0},
        MR3 | {"D1": 0.0},
        MR3 | {"C20": 1.0},
    ],
    ids=["no_D1", "D1_zero", "unknown_coefficient"],
)
def test_mooney_rivlin_3_rejects_inconsistent_coefficients(coefficients):
    with pytest.raises(ValueError):
        MooneyRivlin3.from_coefficients(1e4, coefficients)


def test_stokes_drops_only_the_convection_of_v(setup):
    """Stokes is Navier-Stokes without the convection of v: the difference of their residuals is the
    convection term rho J grad(v) F^-1 v, theta-weighted, and the mesh transport -w is kept in both."""
    forms, v, v_old, p, u_f, u_f_old, u_s_old = setup
    args = (v, v_old, p, u_f, u_f_old, u_s_old)
    navier_stokes = forms(quadrature_degree=8)
    stokes = forms(quadrature_degree=8, fluid=Stokes(rho=1e3, nu=1e-3))
    difference = assemble_momentum(navier_stokes.build_residual(*args)) - assemble_momentum(
        stokes.build_residual(*args)
    )

    def convection(v, u):
        F = ufl.Identity(len(v)) + ufl.grad(u)
        return ufl.inner(ufl.grad(v) * ufl.det(F) * ufl.inv(F) * v, stokes.dv)

    f = stokes
    expected = assemble_momentum(
        DT * f.rho_f * (THETA * convection(v, u_f) + (1.0 - THETA) * convection(v_old, u_f_old)) * f.dx_fluid
    )
    assert np.linalg.norm(expected) > 0
    np.testing.assert_allclose(difference, expected, rtol=1e-10, atol=1e-10 * np.abs(expected).max())

    # With v = v_old = 0, only the transport by the mesh velocity remains, and it is the same in both
    zero = dolfinx.fem.Function(v.function_space)
    still = (zero, zero, p, u_f, u_f_old, u_s_old)
    np.testing.assert_allclose(
        assemble_momentum(navier_stokes.build_residual(*still)),
        assemble_momentum(stokes.build_residual(*still)),
        rtol=1e-13,
        atol=1e-13,
    )


def test_incompressible_mooney_rivlin_adds_the_solid_pressure(setup):
    """The incompressible solid has the unknown p_S, with the constraint det(F) = 1 in its own block, and is
    stress free at rest: with u_s_old = 0, v = v_old = 0 and p_S = 0, its residual on the solid vanishes."""
    forms, v, v_old, p, u_f, u_f_old, u_s_old = setup
    mesh = v.function_space.mesh
    solid = IncompressibleMooneyRivlin(rho=1e4, c1=0.0, c2=2.5e5)
    assert [unknown.name for unknown in solid.unknowns] == ["p_S"]
    P_S = dolfinx.fem.functionspace(mesh, ("Lagrange", 1))
    p_S = dolfinx.fem.Function(P_S)
    V, P = v.function_space, p.function_space
    dv, dp, dp_S = ufl.TestFunctions(ufl.MixedFunctionSpace(V, P, P_S))
    fsi_forms = FSIForms(mesh, fluid=NavierStokes(rho=1e3, nu=1e-3), solid=solid, dt=DT, theta=THETA)
    dx = ufl.Measure("dx", domain=mesh, subdomain_data=forms().terms.dx_solid.subdomain_data())
    terms = fsi_forms.terms({"v": dv, "p": dp, "p_S": dp_S}, dx(FLUID), dx(SOLID))
    zero = dolfinx.fem.Function(V)

    def blocks(*args):
        residual = fsi_forms.residual(terms, *args, extra={"p_S": p_S})
        return [dolfinx.fem.assemble_vector(dolfinx.fem.form(b)).array.copy() for b in ufl.extract_blocks(residual)]

    # At rest: zero residual in every block
    for block in blocks(zero, zero, dolfinx.fem.Function(P), zero, zero, zero):
        np.testing.assert_allclose(block, 0.0, atol=1e-10)
    # Deformed: the constraint block is det(F) - 1 of the condensed displacement, nonzero
    constraint = blocks(v, v_old, p, u_f, u_f_old, u_s_old)[2]
    assert np.linalg.norm(constraint) > 0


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
