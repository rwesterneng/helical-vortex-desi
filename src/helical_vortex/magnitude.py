"""Minimal Einstein–Cartan amplitude of helicity-sourced axial torsion.

Equation (magnitude) of the v3 paper, with |H_rel| <= 1::

    B / (H0/c) = (Ω_m / 2) (H0 R / c) (v/c)^2 H_rel

The two small factors H0 R/c ~ 10^{-3} and (v/c)^2 ~ 10^{-6} are generic for
cosmic flows. Ω_B = [B / (H0/c)]^2 / 4 is then far below a DESI-scale 10^{-3}
term. An observable background requires a coupling enhanced by ≳ 10^8 relative
to minimal Einstein–Cartan, or propagating torsion.
"""

from __future__ import annotations

import numpy as np

from helical_vortex.constants import C_KM_S, MPC_M, PLANCK2018_H0


def b_over_h0c(
    omega_m: float = 0.31,
    r_mpc: float = 10.0,
    v_kms: float = 300.0,
    helicity_rel: float = 1.0,
    h0: float = PLANCK2018_H0,
) -> float:
    """B / (H0/c) sourced by an eddy of size R and speed v."""

    return float(
        0.5
        * omega_m
        * (r_mpc * h0 / C_KM_S)
        * (v_kms / C_KM_S) ** 2
        * helicity_rel
    )


def omega_b0_from_b(b_over_h0_over_c: float) -> float:
    """Ω_B0 = B0^2 / (4 H0^2)."""

    return float(b_over_h0_over_c) ** 2 / 4.0


def eddy_rate_s(r_mpc: float = 10.0, v_kms: float = 300.0) -> float:
    """v/R in s^{-1}. The v1 global-ω quote is this order of magnitude."""

    return float((v_kms * 1e3) / (r_mpc * MPC_M))


def minimal_ec(
    omega_m: float = 0.31,
    r_mpc: float = 10.0,
    v_kms: float = 300.0,
    helicity_rel: float = 1.0,
    h0: float = PLANCK2018_H0,
) -> dict[str, float]:
    """Reference minimal-EC estimate quoted in the v3 paper."""

    amplitude = b_over_h0c(omega_m, r_mpc, v_kms, helicity_rel, h0)
    return {
        "B_over_H0c": amplitude,
        "omega_b0": omega_b0_from_b(amplitude),
        "v_over_R_s": eddy_rate_s(r_mpc, v_kms),
        "R_Mpc": float(r_mpc),
        "v_kms": float(v_kms),
        "omega_m": float(omega_m),
        "helicity_rel": float(helicity_rel),
        "h0": float(h0),
    }


def coupling_enhancement(omega_b_target: float, **minimal_kwargs) -> float:
    """Factor ξ = G_T/G by which minimal EC must be enhanced to reach a target Ω_B.

    B scales linearly with the coupling and Ω_B scales as B^2, so
    ξ = sqrt(Ω_B,target / Ω_B,minimal).
    """

    if omega_b_target <= 0.0:
        raise ValueError("omega_b_target must be positive")
    baseline = minimal_ec(**minimal_kwargs)["omega_b0"]
    return float(np.sqrt(omega_b_target / baseline))
