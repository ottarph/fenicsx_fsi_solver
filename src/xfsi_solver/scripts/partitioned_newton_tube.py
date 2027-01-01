"""Stagnation of the partitioned quasi-Newton method of Fernandez & Moubachir on the straight tube.

M. A. Fernandez and M. Moubachir, "A Newton method using exact Jacobians for solving fluid-structure coupling", INRIA
RR-5085 (2004), solve R(d) = d - S(F(d)) = 0 for the solid displacement d. F is the ALE fluid solver (P1-bubble/P1,
implicit Euler, semi-implicit convection, so linear in (u, p)) and S the solid solver (linear elasticity, P1, midpoint
rule). The tangent problem is solved with GMRES. "exact" keeps the shape derivatives of the fluid, "quasi" drops them.
"interface" is not in the paper: it keeps the shape derivatives with respect to the wall nodes and drops those through
the interior mesh, so its tangent needs no mesh solve.
With dt = 1e-3 s their quasi-Newton residual stagnates at 2e-7 to 6e-7 in the third time step (figures 11 and 12).

This script reproduces the algorithm with inner solvers of adjustable accuracy. With accurate inner solves quasi-Newton
converges linearly. It stagnates when the fluid solver starts from its previous solution and tests its residual
against the right-hand side: once Newton's updates are small the old solution passes the test, the solver does no
iteration, and R(d) is evaluated with a stale fluid state. Serial, CGS units.

Modes: "trace" runs step 3 with each tangent without a stopping test, "march" counts the iterations per step at the
paper's tolerance 1e-7, "plot" draws the traces of the given JSON files.

    python partitioned_newton_tube.py trace out.json --fluid-rtol 1e-6 --start warm --pc first
"""

import argparse
import json

import basix.ufl
import dolfinx
import dolfinx.fem.petsc
import gmsh
import numpy as np
import scipy.sparse as sp
import scipy.sparse.linalg as spl
import ufl
from dolfinx.io import gmsh as gmshio
from mpi4py import MPI
from petsc4py import PETSc
from scipy.spatial import cKDTree

RHO, MU, RHOS, E, NU = 1.0, 0.003, 1.2, 3e6, 0.3
R0, L, H, PIN, TPULSE = 0.5, 5.0, 0.1, 1.3332e4, 3e-3

TANGENTS = ("exact", "quasi", "interface")


def make_mesh(nc=20, nz=20):
    gmsh.initialize()
    gmsh.option.setNumber("General.Terminal", 0)
    o = gmsh.model.occ
    a = o.addDisk(0, 0, 0, R0, R0)
    b = o.addDisk(0, 0, 0, R0 + H, R0 + H)
    o.fragment([(2, b)], [(2, a)])
    o.synchronize()
    s = [t for _, t in gmsh.model.getEntities(2)]
    s.sort(key=lambda t: o.getMass(2, t))  # annulus area 0.346 < disc 0.785
    for _, c in gmsh.model.getEntities(1):
        gmsh.model.mesh.setTransfiniteCurve(c, nc + 1)
    ext = o.extrude([(2, s[0]), (2, s[1])], 0, 0, L, numElements=[nz])
    o.synchronize()
    vols = [t for d, t in ext if d == 3]
    m = {v: o.getMass(3, v) for v in vols}
    gmsh.model.addPhysicalGroup(3, [max(m, key=m.get)], 1)
    gmsh.model.addPhysicalGroup(3, [min(m, key=m.get)], 2)
    gmsh.model.mesh.generate(3)
    md = gmshio.model_to_mesh(gmsh.model, MPI.COMM_SELF, 0, gdim=3)
    gmsh.finalize()
    f = dolfinx.mesh.create_submesh(md.mesh, 3, md.cell_tags.find(1))[0]
    s = dolfinx.mesh.create_submesh(md.mesh, 3, md.cell_tags.find(2))[0]
    return f, s


def csr(form):
    A = dolfinx.fem.petsc.assemble_matrix(form)
    A.assemble()
    A.convert("aij")
    i, j, v = A.getValuesCSR()
    M = sp.csr_matrix((v.copy(), j.copy(), i.copy()), shape=A.getSize())
    A.destroy()
    return M


class LU:
    def __init__(self, A):
        A = A.tocsr()
        A.sort_indices()
        self.M = PETSc.Mat().createAIJ(A.shape, csr=(A.indptr.astype(np.int32), A.indices.astype(np.int32), A.data))
        self.k = PETSc.KSP().create(PETSc.COMM_SELF)
        self.k.setOperators(self.M)
        self.k.setType("preonly")
        self.k.getPC().setType("lu")
        self.k.getPC().setFactorSolverType("mumps")
        self.x, self.b = self.M.createVecs()

    def __del__(self):
        self.k.destroy()
        self.M.destroy()

    def __call__(self, r):
        self.b.array[:] = r
        self.k.solve(self.b, self.x)
        return self.x.array.copy()


class Shell:
    """Python context that applies a function as a PETSc matrix (mult) or preconditioner (apply)."""

    def __init__(self, f):
        self.f = f

    def mult(self, _, x, y):
        y.array[:] = self.f(x.array_r.copy())

    apply = mult


class KrylovError(RuntimeError):
    """An inner iterative solve did not converge."""


def krylov(A, b, rtol, x0=None, atol=0.0, M=None, method="gmres", maxit=200):
    """Solve A x = b with a PETSc KSP; returns the solution and the number of iterations.

    A is a PETSc matrix or a function, M a function that applies the preconditioner, the name of a PETSc one, or None.
    GMRES is preconditioned from the right and not restarted. The true residual is tested, ||r|| <= max(rtol ||b||,
    atol), also with an initial guess x0: this is PETSc's default, and the solver does no iteration if x0 passes.
    """
    shell = None
    if not isinstance(A, PETSc.Mat):
        A = shell = PETSc.Mat().createPython((len(b), len(b)), Shell(A), comm=PETSc.COMM_SELF)
        A.setUp()
    k = PETSc.KSP().create(PETSc.COMM_SELF)
    k.setOperators(A)
    k.setType(method)
    if method == "gmres":
        k.setGMRESRestart(maxit)
        k.setPCSide(PETSc.PC.Side.RIGHT)
    k.setNormType(PETSc.KSP.NormType.UNPRECONDITIONED)
    k.setTolerances(rtol=rtol, atol=atol, max_it=maxit)
    if callable(M):
        k.getPC().setType("python")
        k.getPC().setPythonContext(Shell(M))
    else:
        k.getPC().setType(M or "none")
    x, rhs = A.createVecs()
    rhs.array[:] = b
    if x0 is not None:
        x.array[:] = x0
        k.setInitialGuessNonzero(True)
    k.solve(rhs, x)
    if k.getConvergedReason() < 0:
        raise KrylovError(f"{method} did not converge, PETSc reason {k.getConvergedReason()}")
    out = x.array_r.copy(), k.getIterationNumber()
    for o in (k, x, rhs, shell):
        if o is not None:
            o.destroy()
    return out


class FSI:
    def __init__(
        self,
        dt,
        pin=PIN,
        fluid_rtol=None,
        solid_rtol=None,
        start="cold",
        pc="step",
        tp=TPULSE,
        interface_degree=2,
        **mesh,
    ):
        self.pctype, self.tp = pc, tp
        self.dt, self.pin, self.frtol, self.srtol, self.start = dt, pin, fluid_rtol, solid_rtol, start
        mf, ms = make_mesh(**mesh)
        self.mf, self.ms = mf, ms
        P1, B = basix.ufl.element("P", "tetrahedron", 1), basix.ufl.element("Bubble", "tetrahedron", 4)
        Pb = basix.ufl.blocked_element(basix.ufl.enriched_element([P1, B]), shape=(3,))
        W = dolfinx.fem.functionspace(mf, basix.ufl.mixed_element([Pb, P1]))
        D = dolfinx.fem.functionspace(mf, ("P", 1, (3,)))
        Ds = dolfinx.fem.functionspace(ms, ("P", 1, (3,)))
        self.w, self.un, self.d, self.dn = (dolfinx.fem.Function(X) for X in (W, W, D, D))
        dtc, self.pc = dt, dolfinx.fem.Constant(mf, 0.0)
        u, p = ufl.split(self.w)
        un, _ = ufl.split(self.un)
        v, q = ufl.TestFunctions(W)
        I = ufl.Identity(3)
        F = I + ufl.grad(self.d)
        Fn = I + ufl.grad(self.dn)
        J, Jn = ufl.det(F), ufl.det(Fn)
        Fi = ufl.inv(F)
        G = lambda a: ufl.grad(a) * Fi
        beta = un - (self.d - self.dn) / dtc
        sig = -p * I + MU * (G(u) + G(u).T)
        dx = ufl.dx(mf, metadata={"quadrature_degree": 6})
        inl = dolfinx.mesh.locate_entities_boundary(mf, 2, lambda x: np.isclose(x[2], 0))
        ft = dolfinx.mesh.meshtags(mf, 2, np.sort(inl), np.ones(len(inl), np.int32))
        ds = ufl.Measure("ds", mf, subdomain_data=ft)
        n = ufl.FacetNormal(mf)
        integrand = (
            RHO / dtc * ufl.inner(J * u - Jn * un, v)
            + RHO * J * ufl.inner(G(u) * beta + u * ufl.tr(G(beta)), v)
            + J * ufl.inner(sig, G(v))
            - J * q * ufl.tr(G(u))
        )
        Rf = integrand * dx + self.pc * ufl.inner(n, v) * ds(1)
        fm = dolfinx.fem.form
        self.fR, self.fA, self.fC = fm(Rf), fm(ufl.derivative(Rf, self.w)), fm(ufl.derivative(Rf, self.d))
        # numbering: velocity vertex dofs, matched by coordinates to the P1 spaces
        Xd, Xs = D.tabulate_dof_coordinates(), Ds.tabulate_dof_coordinates()
        nD = len(Xd)
        nW = W.dofmap.index_map.size_global * W.dofmap.index_map_bs
        U = np.zeros((nD, 3), int)
        nc_ = mf.topology.index_map(3).size_local
        for k in range(3):
            dm = W.sub(0).sub(k).dofmap
            loc = [dm.dof_layout.entity_dofs(0, i)[0] for i in range(4)]
            lp = [D.dofmap.dof_layout.entity_dofs(0, i)[0] for i in range(4)]
            for c in range(nc_):
                cd = dm.cell_dofs(c)
                U[D.dofmap.cell_dofs(c)[lp], k] = cd[loc]
        self.U = U
        r = np.hypot(Xd[:, 0], Xd[:, 1])
        wall = np.where(r > R0 - 1e-6)[0]
        dist, js = cKDTree(Xs).query(Xd[wall])
        assert dist.max() < 1e-9
        self.Gu = U[wall].ravel()
        self.Gd = (3 * wall[:, None] + np.arange(3)).ravel()
        self.Gs = (3 * js[:, None] + np.arange(3)).ravel()
        self.fr = np.setdiff1d(np.arange(nW), self.Gu)
        # shape derivatives with respect to the wall nodes: nonzero only in cells with a vertex on the wall
        # a low quadrature degree is enough: it changes the tangent and so Newton's rate, not the converged solution
        near = np.where(np.isin(D.dofmap.list, wall).any(axis=1))[0].astype(np.int32)
        ct = dolfinx.mesh.meshtags(mf, 3, near, np.ones(len(near), np.int32))
        dxi = ufl.Measure("dx", mf, subdomain_data=ct, metadata={"quadrature_degree": interface_degree})
        self.fCi = fm(ufl.derivative(integrand * dxi(1), self.d))
        # harmonic extension (zero on inlet and outlet)
        tr, te = ufl.TrialFunction(D), ufl.TestFunction(D)
        K = csr(fm(ufl.inner(ufl.grad(tr), ufl.grad(te)) * ufl.dx))
        ends = np.where((Xd[:, 2] < 1e-9) | (Xd[:, 2] > L - 1e-9))[0]
        bd = np.union1d(self.Gd, (3 * ends[:, None] + np.arange(3)).ravel())
        self.Di = np.setdiff1d(np.arange(3 * nD), bd)
        self.Kii, self.KiG = LU(K[self.Di][:, self.Di]), K[self.Di][:, self.Gd]
        self.nD = 3 * nD
        # solid
        a, b = ufl.TrialFunction(Ds), ufl.TestFunction(Ds)
        ep = lambda x: ufl.sym(ufl.grad(x))
        lam, mu = E * NU / (1 + NU) / (1 - 2 * NU), E / 2 / (1 + NU)
        self.Ms = csr(fm(RHOS * ufl.inner(a, b) * ufl.dx))
        self.Ks = csr(fm((2 * mu * ufl.inner(ep(a), ep(b)) + lam * ufl.div(a) * ufl.div(b)) * ufl.dx))
        zs = Xs[:, 2]
        fs = np.where((zs > 1e-9) & (zs < L - 1e-9))[0]
        self.sf = (3 * fs[:, None] + np.arange(3)).ravel()
        self.nS = 3 * len(Xs)
        self.Xs = Xs
        self.As = 2 / dt**2 * self.Ms + 0.5 * self.Ks
        self.Asf = self.As[self.sf][:, self.sf].tocsr()
        self.Aslu = LU(self.Asf)
        self.ds_n = np.zeros(self.nS)
        self.ws_n = np.zeros(self.nS)
        self.ws_nm = np.zeros(self.nS)
        self.t = 0.0
        self.flog = []
        self.x_warm = None
        self.s_warm = None
        self.lagLU = None
        print(f"fluid cells {nc_} fluid dofs {nW} solid dofs {self.nS} interface dofs {len(self.Gs)}", flush=True)

    def ext(self, g):
        d = np.zeros(self.nD)
        d[self.Gd] = g
        d[self.Di] = -self.Kii(self.KiG @ g)
        return d

    def solve_solid(self, rhs, exact, warm=None):
        """rhs on all solid dofs; returns the full vector (zero on the clamped ends)."""
        x = np.zeros(self.nS)
        if exact or self.srtol is None:
            x[self.sf] = self.Aslu(rhs[self.sf])
        else:
            x0 = warm[self.sf] if warm is not None else None
            x[self.sf] = krylov(self.Aslu.M, rhs[self.sf], self.srtol, x0=x0, M="jacobi", method="cg", maxit=10000)[0]
        return x

    def fluid(self, ds, exact_solves=False):
        """Fluid solver F(ds): returns the load on the solid (residual at the interface rows)."""
        g = ds[self.Gs]
        self.d.x.array[:] = self.ext(g)
        ug = (g - self.ds_n[self.Gs]) / self.dt
        self.w.x.array[:] = 0
        b0 = dolfinx.fem.assemble_vector(self.fR).array.copy()  # the form is affine in w
        A = csr(self.fA)
        self.A = A
        self.Aff, self.AfG, self.AGf, self.AGG = (
            A[self.fr][:, self.fr],
            A[self.fr][:, self.Gu],
            A[self.Gu][:, self.fr],
            A[self.Gu][:, self.Gu],
        )
        rhs = -b0[self.fr] - self.AfG @ ug
        self.lu = LU(self.Aff)
        if self.frtol is None or exact_solves:
            x = self.lu(rhs)
        else:  # inexact: GMRES, preconditioned with factors of an earlier matrix
            if self.lagLU is None:
                self.lagLU = (
                    self.lu
                    if self.pctype != "ilu"
                    else spl.spilu(self.Aff.tocsc(), drop_tol=1e-5, fill_factor=20).solve
                )
            x0 = self.x_warm if self.start != "cold" and self.x_warm is not None else np.zeros_like(rhs)
            if self.start == "correction":  # tolerance relative to the initial residual
                x, its = krylov(self.lu.M, rhs - self.Aff @ x0, self.frtol, M=self.lagLU)
                x = x + x0
            else:
                x, its = krylov(self.lu.M, rhs, self.frtol, x0=x0, M=self.lagLU)
            self.flog.append(its)
        self.x_warm = x.copy()
        self.w.x.array[self.fr] = x
        self.w.x.array[self.Gu] = ug
        return b0[self.Gu] + self.AGf @ x + self.AGG @ ug

    def solid(self, load, exact_solves=False):
        r = self.Ms @ (2 / self.dt**2 * (self.ds_n + self.dt * self.ws_n)) - 0.5 * self.Ks @ self.ds_n
        np.subtract.at(r, self.Gs, load)
        s = self.solve_solid(r, exact_solves, self.s_warm if self.start != "cold" else None)
        self.s_warm = s.copy()
        return s

    def residual(self, ds, exact_solves=False):
        return ds - self.solid(self.fluid(ds, exact_solves), exact_solves)

    def tangent(self, kind):
        """Action of DR at the last fluid state.

        kind: "exact" (all shape derivatives), "interface" (those of the wall nodes only) or "quasi" (none).
        """
        if kind not in TANGENTS:
            raise ValueError(f"unknown tangent {kind!r}, choose from {TANGENTS}")
        if kind != "quasi":
            C = csr(self.fC) if kind == "exact" else csr(self.fCi)[:, self.Gd]
            Cf, CG = C[self.fr], C[self.Gu]

        def op(z):
            g = z[self.Gs]
            ug = g / self.dt
            rf = self.AfG @ ug
            l = self.AGG @ ug
            if kind != "quasi":
                dd = self.ext(g) if kind == "exact" else g  # mesh displacement caused by the wall displacement g
                rf += Cf @ dd
                l += CG @ dd
            x = -self.lu(rf)
            l += self.AGf @ x
            r = np.zeros(self.nS)
            np.subtract.at(r, self.Gs, l)
            return z - self.solve_solid(r, True)

        return op

    def begin(self):
        self.t += self.dt
        self.pc.value = self.pin if self.t <= self.tp + 1e-12 else 0.0
        if self.pctype != "first":
            self.lagLU = None
        return self.ds_n + self.dt * (1.5 * self.ws_n - 0.5 * self.ws_nm)

    def newton(self, ds, kind, tol=1e-7, maxit=20, gtol=1e-4, damp=1.0, exact_solves=False, gatol=0.0):
        hist, its = [], []
        for k in range(maxit + 1):
            R = self.residual(ds, exact_solves)
            hist.append(np.abs(R).max())
            if hist[-1] < tol or k == maxit or not np.isfinite(hist[-1]) or hist[-1] > 1e3:
                break
            dz, n = krylov(self.tangent(kind), -R, gtol, atol=gatol)
            its.append(n)
            ds = ds + damp * dz
        return ds, hist, its

    def accept(self, ds):
        self.fluid(ds, True)
        self.ws_nm = self.ws_n
        self.ws_n = 2 / self.dt * (ds - self.ds_n) - self.ws_n
        self.ds_n = ds.copy()
        self.un.x.array[:] = self.w.x.array
        self.dn.x.array[:] = self.d.x.array

    def check(self, ds, eps=1e-4):
        """Compare the tangents at ds with a central finite difference of the residual, in one random direction.

        Returns the relative differences by tangent. The exact one falls as eps^2 until roundoff takes over, which
        grows as 1/eps; the smallest differences are at eps of about 1e-3 to 1e-4. The others do not go to zero: they
        are the size of the neglected shape derivatives in this direction.
        """
        # random nodal displacement (cm) of the free solid nodes; the clamped ends stay zero
        z = np.zeros(self.nS)
        z[self.sf] = np.random.default_rng(0).standard_normal(len(self.sf)) * 1e-3
        # called for its side effect: assembles and factors the fluid problem at ds, which the tangents are taken at
        self.residual(ds, True)
        # apply the tangents before the residuals below, which move that fluid state to ds +- eps z
        Jz = {kind: self.tangent(kind)(z) for kind in TANGENTS}
        fd = (self.residual(ds + eps * z, True) - self.residual(ds - eps * z, True)) / 2 / eps
        n = np.linalg.norm
        return {kind: n(Jz[kind] - fd) / n(fd) for kind in TANGENTS}

    def rho(self, ds, kind="quasi", k=6):
        """Largest eigenvalues of I - B^{-1} J, B the tangent of the given kind: its asymptotic contraction."""
        self.residual(ds, True)
        J, B = self.tangent("exact"), self.tangent(kind)

        def op(y):
            z = np.zeros(self.nS)
            z[self.sf] = y
            return y - krylov(B, J(z), 1e-10)[0][self.sf]

        A = spl.LinearOperator((len(self.sf),) * 2, matvec=op, dtype=float)
        e = spl.eigs(A, k=k, tol=1e-3, return_eigenvectors=False)
        return e[np.argsort(-abs(e))]


def trace(P, nq, ne, want_rho=False):
    """March to step 3 with accurate exact Newton, then run the methods without a stopping test."""
    out = {}
    for n in range(3):
        g = P.begin()
        if n == 2:
            for kind, k in (("exact", ne), ("quasi", nq), ("interface", nq)):
                P.x_warm = P.s_warm = None
                P.flog = []
                _, h, its = P.newton(g, kind, tol=0, maxit=k)
                out[kind] = h
                out[kind + "_gmres"] = its
                out[kind + "_fluid_its"] = P.flog
        if n < 2 or want_rho:
            d = P.newton(g, "exact", tol=1e-12, maxit=10, exact_solves=True, gtol=1e-6)[0]
            if n == 2:
                out["fd_check"] = P.check(d)
                out["rho"] = {kind: [abs(x) for x in P.rho(d, kind)] for kind in ("quasi", "interface")}
            P.accept(d)
    return out


def march(P, steps, kind, maxit=25):
    """Newton iterations per time step at tolerance 1e-7; stops after a step that fails, which is recorded as -maxit."""
    its = []
    for _ in range(steps):
        try:
            d, h, _ = P.newton(P.begin(), kind, maxit=maxit)
        except KrylovError:
            h = [np.inf]
        if not h[-1] < 1e-7:
            its.append(-maxit)
            break
        P.accept(d)
        its.append(len(h) - 1)
    return {"iterations": its}


def plot(files, labels, output):
    import matplotlib.pyplot as plt

    fig, axs = plt.subplots(
        1, len(files), figsize=(4.2 * len(files), 3.4), sharey=True, layout="constrained", squeeze=False
    )
    for ax, f, lab in zip(axs[0], files, labels):
        o = json.load(open(f))["result"]
        ax.axhspan(1.7e-7, 6e-7, color="0.88", label="paper's quasi-Newton band")
        ax.axhline(1e-7, color="0.5", lw=0.8, ls=":")
        ax.semilogy(o["quasi"], color="#1b7f5c", lw=1.3, label="quasi-Newton")
        if "interface" in o:
            ax.semilogy(o["interface"], color="#2c6fbb", lw=1.3, label="interface shape derivatives")
        ax.semilogy(o["exact"][:4], color="#c0392b", marker="o", ms=3, lw=1.3, label="exact Newton")
        ax.set(title=lab, xlabel="Newton iteration", ylim=(1e-10, 1e-1), xlim=(-2, 100))
    axs[0, 0].set_ylabel("max |R(d)| (cm)")
    axs[0, 0].legend(fontsize=8, loc="upper right")
    fig.savefig(output, dpi=160)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("mode", choices=["trace", "march", "plot"])
    ap.add_argument("output")
    ap.add_argument("files", nargs="*")
    ap.add_argument("--labels", nargs="*")
    ap.add_argument("--dt", type=float, default=1e-3)
    ap.add_argument("--pin", type=float, default=PIN)
    ap.add_argument("--fluid-rtol", type=float, help="default: direct solves")
    ap.add_argument("--solid-rtol", type=float, help="default: direct solves")
    ap.add_argument(
        "--start",
        choices=["cold", "warm", "correction"],
        default="cold",
        help="inner initial guess: zero, previous solution, or that with the tolerance relative to the initial residual",
    )
    ap.add_argument(
        "--pc",
        choices=["step", "first", "ilu"],
        default="step",
        help="fluid preconditioner: LU of the step's or the run's first matrix, or an ILU of the step's first",
    )
    ap.add_argument(
        "--interface-degree", type=int, default=2, help="quadrature degree of the interface tangent's shape derivatives"
    )
    ap.add_argument("--nq", type=int, default=100)
    ap.add_argument("--ne", type=int, default=8)
    ap.add_argument("--rho", action="store_true")
    ap.add_argument("--steps", type=int, default=10)
    ap.add_argument("--tangent", choices=TANGENTS, default="quasi", help="tangent of the march mode")
    ap.add_argument("--nc", type=int, default=20)
    ap.add_argument("--nz", type=int, default=20)
    a = ap.parse_args()
    if a.mode == "plot":
        plot(a.files, a.labels or a.files, a.output)
    else:
        P = FSI(
            a.dt,
            pin=a.pin,
            fluid_rtol=a.fluid_rtol,
            solid_rtol=a.solid_rtol,
            start=a.start,
            pc=a.pc,
            interface_degree=a.interface_degree,
            nc=a.nc,
            nz=a.nz,
        )
        res = trace(P, a.nq, a.ne, a.rho) if a.mode == "trace" else march(P, a.steps, a.tangent)
        json.dump({"options": vars(a), "result": res}, open(a.output, "w"), default=float)
        print(json.dumps(res, default=float))
