"""Symbolic Einstein–Cartan equations for FLRW with isotropic torsion.

Conventions match the v3 paper and Kranas et al. 2019 (up to the sign of the
vector mode, which is an orientation convention):

    ∇_μ V^λ = ∂_μ V^λ + Γ^λ_{μν} V^ν
    T^λ_{μν} = Γ^λ_{μν} - Γ^λ_{νμ}
    R^ρ_{σμν} = ∂_μ Γ^ρ_{νσ} - ∂_ν Γ^ρ_{μσ} + Γ^ρ_{μλ} Γ^λ_{νσ} - Γ^ρ_{νλ} Γ^λ_{μσ}
    R_{σν} = R^ρ_{σρν}

The most general torsion compatible with homogeneity and isotropy is

    T_λμν = A(t) (h_λμ u_ν - h_λν u_μ) + B(t) ε_λμνρ u^ρ.

The field equation used here is G_{(μν)}[Γ] = κ T_μν - Λ g_μν, signature
(-+++), c = 1. Λ is not part of the connection; it is added when the
geometric Einstein tensor is set equal to matter.
"""

from __future__ import annotations

import itertools
from dataclasses import dataclass

import sympy as sp

from helical_vortex import __version__


@dataclass
class ECFRWEquations:
    """Geometric Einstein tensor of FLRW plus isotropic torsion, and its reduction."""

    g00: sp.Expr
    g_spatial: sp.Expr
    acceleration: sp.Expr
    antisymmetric_vanishes: bool
    off_diagonal_vanish: bool
    symbols: dict


def derive() -> ECFRWEquations:
    """Derive G_00, the spatial Einstein equation, and ä/a."""

    t, x, y, z, kappa = sp.symbols("t x y z kappa")
    lam = sp.symbols("Lambda", real=True)
    coords = [t, x, y, z]
    a = sp.Function("a")(t)
    A = sp.Function("A")(t)
    B = sp.Function("B")(t)
    n = 4
    g = sp.diag(-1, a**2, a**2, a**2)
    gi = g.inv()
    u_up = [1, 0, 0, 0]
    u = [sum(g[i, j] * u_up[j] for j in range(n)) for i in range(n)]
    h = [[g[i, j] + u[i] * u[j] for j in range(n)] for i in range(n)]

    def eps(i, j, k, r):
        # ε_0123 = +√(-g) = +a^3.
        return sp.LeviCivita(i, j, k, r) * a**3

    torsion = [
        [
            [
                A * (h[i][j] * u[k] - h[i][k] * u[j])
                + B * sum(eps(i, j, k, r) * u_up[r] for r in range(n))
                for k in range(n)
            ]
            for j in range(n)
        ]
        for i in range(n)
    ]
    # Contortion K_λμν = 1/2 (T_λμν + T_μλν + T_νλμ), all indices down.
    contortion = [
        [
            [
                sp.Rational(1, 2)
                * (torsion[i][j][k] + torsion[j][i][k] + torsion[k][i][j])
                for k in range(n)
            ]
            for j in range(n)
        ]
        for i in range(n)
    ]
    for i, j, k in itertools.product(range(n), repeat=3):
        if sp.simplify(contortion[i][j][k] + contortion[k][j][i]) != 0:
            raise RuntimeError("contortion breaks metric compatibility")
        if sp.simplify(contortion[i][j][k] - contortion[i][k][j] - torsion[i][j][k]) != 0:
            raise RuntimeError("contortion does not reproduce the torsion")

    christoffel = [
        [
            [
                sum(
                    gi[i, d]
                    * (
                        sp.diff(g[d, j], coords[k])
                        + sp.diff(g[d, k], coords[j])
                        - sp.diff(g[j, k], coords[d])
                    )
                    for d in range(n)
                )
                / 2
                for k in range(n)
            ]
            for j in range(n)
        ]
        for i in range(n)
    ]
    gamma = [
        [
            [
                sp.simplify(
                    christoffel[i][j][k]
                    + sum(gi[i, d] * contortion[d][j][k] for d in range(n))
                )
                for k in range(n)
            ]
            for j in range(n)
        ]
        for i in range(n)
    ]

    def riemann(rho, sigma, mu, nu):
        return sp.diff(gamma[rho][nu][sigma], coords[mu]) - sp.diff(
            gamma[rho][mu][sigma], coords[nu]
        ) + sum(
            gamma[rho][mu][lam_] * gamma[lam_][nu][sigma]
            - gamma[rho][nu][lam_] * gamma[lam_][mu][sigma]
            for lam_ in range(n)
        )

    ricci = sp.Matrix(
        n,
        n,
        lambda sigma, nu: sp.simplify(sum(riemann(rho, sigma, rho, nu) for rho in range(n))),
    )
    scalar = sp.simplify(sum(gi[i, j] * ricci[i, j] for i in range(n) for j in range(n)))
    einstein = sp.simplify(ricci - scalar * g / 2)
    antisymmetric_vanishes = sp.simplify(einstein - einstein.T) == sp.zeros(n)

    h_sym, hdot = sp.symbols("H Hdot")
    rho, pressure = sp.symbols("rho p", real=True)

    def reduce_derivatives(expr):
        expr = expr.subs(sp.diff(a, t, 2), (hdot + h_sym**2) * a)
        expr = expr.subs(sp.diff(a, t), h_sym * a)
        return sp.expand(sp.simplify(expr))

    g00 = reduce_derivatives(einstein[0, 0])
    g_spatial = reduce_derivatives(einstein[1, 1] / a**2)
    off = []
    for i in range(n):
        for j in range(n):
            if i == j:
                continue
            component = reduce_derivatives(einstein[i, j])
            if component != 0:
                off.append(component)
    off_diagonal_vanish = len(off) == 0

    h2 = sp.solve(sp.Eq(g00, kappa * rho + lam), h_sym**2)[0]
    hdot_sol = sp.solve(sp.Eq(g_spatial, kappa * pressure - lam), hdot)[0]
    acceleration = sp.simplify(sp.expand(hdot_sol + h_sym**2).subs(h_sym**2, h2))

    return ECFRWEquations(
        g00=g00,
        g_spatial=g_spatial,
        acceleration=acceleration,
        antisymmetric_vanishes=bool(antisymmetric_vanishes),
        off_diagonal_vanish=off_diagonal_vanish,
        symbols={
            "H": h_sym,
            "Hdot": hdot,
            "A": A,
            "B": B,
            "kappa": kappa,
            "Lambda": lam,
            "rho": rho,
            "p": pressure,
        },
    )


def format_report(equations: ECFRWEquations | None = None) -> str:
    """Plain-text report of the reduced equations."""

    equations = equations or derive()
    return "\n".join(
        [
            "Einstein–Cartan FLRW with isotropic torsion A(t) (vector) and B(t) (axial)",
            f"helical_vortex {__version__}",
            "",
            f"G_00 = {equations.g00}",
            "field equation: G_00 = kappa*rho + Lambda",
            "",
            f"G_xx/a^2 = {equations.g_spatial}",
            "field equation: G_xx/a^2 = kappa*p - Lambda",
            "",
            f"addot/a = {equations.acceleration}",
            "",
            f"antisymmetric part of G vanishes: {equations.antisymmetric_vanishes}",
            f"off-diagonal G vanishes: {equations.off_diagonal_vanish}",
            "A = B = 0 recovers flat FLRW. B drops out of ä/a.",
            "Axial torsion with A = 0 contributes -3 B^2/4 to G_00, i.e. +B^2/4 in H^2.",
        ]
    )


def main() -> None:
    print(format_report())


if __name__ == "__main__":
    main()
