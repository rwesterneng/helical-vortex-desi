"""Symbolic EC–FRW reduction against the v3 paper."""

import pytest
import sympy as sp

from helical_vortex.derivation import derive, format_report


@pytest.fixture(scope="module")
def equations():
    return derive()


def test_friedmann_equation(equations):
    H = equations.symbols["H"]
    A = equations.symbols["A"]
    B = equations.symbols["B"]
    expected = 3 * H**2 - 6 * H * A + 3 * A**2 - sp.Rational(3, 4) * B**2
    assert sp.expand(equations.g00 - expected) == 0
    assert equations.g00.subs(A, 0).subs(B, 0) == 3 * H**2


def test_spatial_equation_reduces_to_gr(equations):
    H = equations.symbols["H"]
    Hdot = equations.symbols["Hdot"]
    A = equations.symbols["A"]
    B = equations.symbols["B"]
    spatial = sp.simplify(equations.g_spatial.subs(A, 0).subs(B, 0))
    assert sp.simplify(spatial + (2 * Hdot + 3 * H**2)) == 0


def test_acceleration_is_independent_of_axial_torsion(equations):
    H = equations.symbols["H"]
    A = equations.symbols["A"]
    B = equations.symbols["B"]
    kappa = equations.symbols["kappa"]
    lam = equations.symbols["Lambda"]
    rho = equations.symbols["rho"]
    pressure = equations.symbols["p"]
    time = A.args[0]
    expected = -kappa * (rho + 3 * pressure) / 6 + lam / 3 + sp.diff(A, time) + H * A
    assert sp.simplify(equations.acceleration - expected) == 0
    assert not equations.acceleration.has(B)


def test_einstein_tensor_is_symmetric_and_diagonal(equations):
    assert equations.antisymmetric_vanishes
    assert equations.off_diagonal_vanish


def test_report_mentions_the_axial_term():
    text = format_report()
    assert "G_00" in text
    assert "3*B" in text or "B(t)**2" in text
    assert "antisymmetric part of G vanishes: True" in text
