"""Consistency checks of the withdrawn v1/v2 helical-vortex claims.

Nothing here uses unreleased DESI data. The numbers that come from outside
(CMB vorticity limits, DESI Ω_k, Planck H0) are the ones cited in
``constants``. v3 does not use a global rotation, a preferred axis, or
120 Mpc branes; these checks record why those readings of v1/v2 fail.
"""

from __future__ import annotations

import numpy as np
import sympy as sp
from scipy import stats

from helical_vortex.constants import (
    C_M_S,
    CHI_STAR_MPC,
    DESI_DR2_CMB_OMEGA_K,
    GYR_S,
    HBARC_GEV_M,
    MPC_M,
    PLANCK2015_OMEGA_OVER_H,
    PLANCK2018_H0,
    SAADEH2016_OMEGA_OVER_H,
    V1_OMEGA_S,
    WITHDRAWN_TABLE1,
)

WITHDRAWN_NOTE = (
    "The 6.2% DESI DR1 filament skewness in v1/v2 is withdrawn. "
    "With r in Mpc the published estimator is the skewness of n(z), "
    "the quoted errors sit below the Gaussian sampling error of a skewness, "
    "and the analysis code was not released."
)


def h0_si(h0_kms: float = PLANCK2018_H0) -> float:
    """H0 in s^{-1}."""

    return h0_kms * 1e3 / MPC_M


def scale_comparisons(omega: float = V1_OMEGA_S, h0_kms: float = PLANCK2018_H0) -> dict:
    """Compare the v1 rate ω = 1.2×10^{-18} s^{-1} with the Hubble scale.

    Read as a global rotation, ω/H0 ≈ 0.55 exceeds the Saadeh et al. 2016
    CMB limit by about ten orders of magnitude. v3 therefore treats a rate of
    this size as a local eddy velocity over an eddy scale, not as cosmic vorticity.
    """

    h0 = h0_si(h0_kms)
    nil_r3 = -2.0 * (omega / C_M_S) ** 2
    nil_omega_k = abs(nil_r3) * C_M_S**2 / (6.0 * h0**2)
    return {
        "H0_s": h0,
        "omega_s": omega,
        "omega_over_H0": omega / h0,
        "c_over_omega_Gpc": (C_M_S / omega) / MPC_M / 1e3,
        "c_over_H0_Gpc": (C_M_S / h0) / MPC_M / 1e3,
        "omega_rad_per_Gyr": omega * GYR_S,
        "omega_over_c_GeV": (omega / C_M_S) * HBARC_GEV_M,
        "cmb_vorticity_limit_saadeh2016": SAADEH2016_OMEGA_OVER_H,
        "cmb_vorticity_limit_planck2015_T": PLANCK2015_OMEGA_OVER_H,
        "orders_of_magnitude_above_saadeh2016": float(
            np.log10((omega / h0) / SAADEH2016_OMEGA_OVER_H)
        ),
        "nil_R3_m^-2": nil_r3,
        "nil_effective_Omega_k": nil_omega_k,
        "desi_dr2_cmb_Omega_k": list(DESI_DR2_CMB_OMEGA_K),
        "reading": (
            "A global-rotation reading of the v1 rate is excluded by the CMB. "
            "v3 drops that reading."
        ),
    }


def _ricci_3d(metric, coords):
    """Levi-Civita Ricci scalar of a 3-metric, and whether its torsion vanishes."""

    n = len(coords)
    inverse = metric.inv()
    gamma = [
        [
            [
                sp.simplify(
                    sum(
                        inverse[a, d]
                        * (
                            sp.diff(metric[d, b], coords[c])
                            + sp.diff(metric[d, c], coords[b])
                            - sp.diff(metric[b, c], coords[d])
                        )
                        for d in range(n)
                    )
                    / 2
                )
                for c in range(n)
            ]
            for b in range(n)
        ]
        for a in range(n)
    ]
    ricci = sp.zeros(n)
    for b in range(n):
        for c in range(n):
            ricci[b, c] = sp.simplify(
                sum(
                    sp.diff(gamma[a][b][c], coords[a])
                    - sp.diff(gamma[a][b][a], coords[c])
                    + sum(
                        gamma[a][a][d] * gamma[d][b][c] - gamma[a][c][d] * gamma[d][b][a]
                        for d in range(n)
                    )
                    for a in range(n)
                )
            )
    scalar = sp.simplify(
        sum(inverse[i, j] * ricci[i, j] for i in range(n) for j in range(n))
    )
    torsion_free = all(
        sp.simplify(gamma[a][b][c] - gamma[a][c][b]) == 0
        for a in range(n)
        for b in range(n)
        for c in range(n)
    )
    return scalar, torsion_free


def paper_metric_geometry() -> dict:
    """Curvature of the two dimensionally consistent readings of the v1 metric.

    Both are torsion-free Levi-Civita geometries. The literal form
    dz + α r dφ (α dimensionless) is singular on the axis. The Nil form
    dz + κ r^2 dφ has R_3 = -2 κ^2 < 0, so a static 4D lift needs negative
    energy density. Neither is the Einstein–Cartan torsion of v3.
    """

    r, phi, z = sp.symbols("r phi z", positive=True)
    alpha, kappa = sp.symbols("alpha kappa", positive=True)

    def spatial(shift):
        return sp.Matrix([[1, 0, 0], [0, r**2 + shift**2, shift], [0, shift, 1]])

    cases = {
        "singular_axis": alpha * r,
        "nil": kappa * r**2,
    }
    geometry = {}
    for name, shift in cases.items():
        scalar, torsion_free = _ricci_3d(spatial(shift), [r, phi, z])
        simplified = sp.simplify(scalar)
        geometry[name] = {
            "R3": str(simplified),
            "levi_civita_torsion_free": bool(torsion_free),
            "energy_density_sign": "negative" if simplified.is_negative else str(sp.sign(simplified)),
        }
    geometry["symbols"] = {"alpha": alpha, "kappa": kappa, "r": r}
    return geometry


def gaussian_skewness_se(n: int) -> float:
    """Sampling standard error of the skewness under a Gaussian null."""

    return float(np.sqrt(6.0 * (n - 2) / ((n + 1) * (n + 3))))


def withdrawn_table1() -> dict:
    """Sampling-error check of v1/v2 Table 1. The detection is withdrawn."""

    rows = {}
    for name, row in WITHDRAWN_TABLE1.items():
        se = gaussian_skewness_se(row["N"])
        signal = row["S"]
        rows[name] = {
            "N": row["N"],
            "S": signal,
            "sigma_paper": row["sigma"],
            "p_paper": row["p"],
            "S_over_sigma_paper": signal / row["sigma"],
            "skew_se_gaussian": se,
            "S_over_se_gaussian": signal / se,
            "p_two_sided_gaussian": float(2.0 * stats.norm.sf(signal / se)),
            "sigma_implied_by_p_one_sided": float(stats.norm.isf(row["p"])),
        }
    low, high = WITHDRAWN_TABLE1["z<0.6"], WITHDRAWN_TABLE1["0.6<z<1.2"]
    weights = np.array([1.0 / low["sigma"] ** 2, 1.0 / high["sigma"] ** 2])
    signals = np.array([low["S"], high["S"]])
    rows["inverse_variance_combination"] = {
        "S": float((weights * signals).sum() / weights.sum()),
        "sigma": float(weights.sum() ** -0.5),
    }
    rows["N_weighted_mean"] = float(
        (low["N"] * low["S"] + high["N"] * high["S"]) / WITHDRAWN_TABLE1["All"]["N"]
    )
    rows["note"] = WITHDRAWN_NOTE
    return rows


def v1_estimator_null(seed: int = 1, omega: float = V1_OMEGA_S) -> dict:
    """Null of v1 Eq. (3), θ = ω r φ + z, with no helicity injected.

    With r in megaparsecs the ω term is ~10^{-14}, so θ is the redshift and
    the skewness is a property of the selection, not of a spin field.
    """

    rng = np.random.default_rng(seed)
    zz = np.concatenate([rng.uniform(0.05, 0.6, 3214), rng.normal(0.9, 0.2, 20000)])
    zz = np.concatenate(
        [zz[:3214], zz[3214:][(zz[3214:] > 0.6) & (zz[3214:] < 1.2)][:5258]]
    )
    phi = rng.uniform(0, 2 * np.pi, zz.size)
    rr = 3000.0 * zz / (1.0 + 0.3 * zz)
    theta_mpc = omega * rr * phi + zz
    theta_si = omega * (rr * MPC_M) * phi / C_M_S + zz
    return {
        "skew_theta_r_in_Mpc": float(stats.skew(theta_mpc)),
        "skew_of_redshifts": float(stats.skew(zz)),
        "skew_theta_SI_over_c": float(stats.skew(theta_si)),
        "max_abs_omega_r_phi_Mpc": float(np.max(np.abs(omega * rr * phi))),
        "n": int(zz.size),
        "theta_mpc": theta_mpc,
    }


def v1_extrapolations(omega: float = V1_OMEGA_S) -> dict:
    """Sizes implied by reading v1 literally. Not predictions of the v3 model.

    The brane spacing is left for separate work in v3 and is not part of the
    pre-registered torsion tests.
    """

    return {
        "note": "v1 extrapolations. The v3 hypothesis does not predict branes or a global axis.",
        "brane_comb_k_1_per_Mpc": [2.0 * np.pi * n / 120.0 for n in (1, 2, 3)],
        "brane_comb_k_h_per_Mpc": [2.0 * np.pi * n / 120.0 / 0.674 for n in (1, 2, 3)],
        "bao_wiggle_dk_1_per_Mpc": 2.0 * np.pi / 147.0,
        "birefringence_degrees_per_g": float(
            np.degrees(omega / C_M_S * CHI_STAR_MPC * MPC_M)
        ),
        "distance_distortion_at_3400_Mpc": float((omega * 3400.0 * MPC_M / C_M_S) ** 2),
        "distance_distortion_at_rd": float((omega * 147.0 * MPC_M / C_M_S) ** 2),
    }


def filament_forecast(signal: float = 0.062) -> dict:
    """Gaussian-skewness forecast if the withdrawn S = 0.062 were real.

    Significance uses the large-N error √(6/N). This is the forecast for that
    old statistic, not a forecast for the pre-registered handedness estimator.
    """

    def significance(n: int) -> float:
        return float(signal / np.sqrt(6.0 / n))

    counts = (8472, 19500, 40000, 80000)
    return {
        "signal": signal,
        "sigma_by_n": {str(n): significance(n) for n in counts},
        "n_for_5sigma": float(6.0 * (5.0 / signal) ** 2),
    }


def run_checks(include_geometry: bool = True, seed: int = 1) -> dict:
    """All v1/v2 consistency checks, JSON-serializable (no sample arrays)."""

    null = v1_estimator_null(seed=seed)
    null_public = {key: value for key, value in null.items() if key != "theta_mpc"}
    payload = {
        "withdrawn": True,
        "note": WITHDRAWN_NOTE,
        "scales": scale_comparisons(),
        "withdrawn_table1": withdrawn_table1(),
        "v1_estimator_null": null_public,
        "v1_extrapolations": v1_extrapolations(),
        "filament_forecast_if_withdrawn_signal_real": filament_forecast(),
    }
    if include_geometry:
        geometry = paper_metric_geometry()
        payload["geometry"] = {
            name: {key: value for key, value in case.items()}
            for name, case in geometry.items()
            if name != "symbols"
        }
    return payload
