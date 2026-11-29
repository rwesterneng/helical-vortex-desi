"""Figures for the v3 baseline and the v1/v2 consistency checks."""

from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from helical_vortex.bao import OmegaBProfile
from helical_vortex.constants import PLANCK2015_OMEGA_OVER_H, SAADEH2016_OMEGA_OVER_H
from helical_vortex.cosmology import TorsionCosmology, w_torsion
from helical_vortex.magnitude import b_over_h0c, omega_b0_from_b
from helical_vortex.theory import run_checks, v1_estimator_null


def plot_torsion_baseline(
    profiles: dict[float, OmegaBProfile],
    path: Path,
    reference_omega_m: float = 0.30,
) -> Path:
    """Three-panel figure used in the v3 paper.

    Left: BAO-only Δχ² versus Ω_B0. Middle: D_M relative to ΛCDM at the same
    Ω_m0. Right: minimal-EC Ω_B against eddy scale, with a 10^{-3} line for
    the scale of current curvature sensitivity.
    """

    path = Path(path)
    fig, axes = plt.subplots(1, 3, figsize=(16, 4.6))

    axis = axes[0]
    for slope, profile in profiles.items():
        axis.plot(
            profile.grid,
            profile.delta_chi2,
            label=f"m={slope:g} (w_T={w_torsion(slope):+.2f})",
        )
    axis.axhline(3.84, color="k", ls=":", label=r"95% ($\Delta\chi^2=3.84$)")
    axis.set_ylim(0, 15)
    axis.set_xlabel(r"$\Omega_{B0}=B_0^2/(4H_0^2)$")
    axis.set_ylabel(r"$\Delta\chi^2$ (DESI DR2 BAO only)")
    axis.set_title("Torsion energy fraction")
    axis.legend(fontsize=8)

    axis = axes[1]
    redshifts = np.linspace(0.05, 2.5, 60)
    reference = TorsionCosmology(reference_omega_m, 0.0, m=1.0)
    for omega_b0, slope in ((0.05, 1.0), (0.05, 0.0), (0.05, -0.5)):
        model = TorsionCosmology(reference_omega_m, omega_b0, slope)
        ratio = [
            model.comoving_distance(z) / reference.comoving_distance(z) for z in redshifts
        ]
        axis.plot(redshifts, ratio, label=rf"$\Omega_{{B0}}={omega_b0}$, m={slope:g}")
    axis.set_xlabel("z")
    axis.set_ylabel(r"$D_M / D_M^{\Lambda\mathrm{CDM}}$ (same $\Omega_{m0}$)")
    axis.set_title("Distance signature, flat $D_M$")
    axis.legend(fontsize=8)

    axis = axes[2]
    radii = np.logspace(0, 2, 50)
    for speed in (100.0, 300.0, 1000.0):
        amplitudes = [
            omega_b0_from_b(b_over_h0c(r_mpc=radius, v_kms=speed)) for radius in radii
        ]
        axis.loglog(radii, amplitudes, label=f"v={speed:.0f} km/s")
    axis.axhline(2.3e-3, color="r", ls="--", label=r"DESI+CMB scale ($|\Omega|\sim10^{-3}$)")
    axis.set_xlabel("eddy scale R [Mpc]")
    axis.set_ylabel(r"$\Omega_B$ (minimal EC, $\mathcal{H}_{\mathrm{rel}}=1$)")
    axis.set_title(r"Minimal Einstein–Cartan amplitude")
    axis.legend(fontsize=8)

    fig.tight_layout()
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=130)
    plt.close(fig)
    return path


def plot_consistency_checks(path: Path, seed: int = 1) -> Path:
    """Four-panel check of the withdrawn v1/v2 claims."""

    path = Path(path)
    checks = run_checks(include_geometry=False, seed=seed)
    scales = checks["scales"]
    null = v1_estimator_null(seed=seed)
    fig, axes = plt.subplots(2, 2, figsize=(12, 9))

    axis = axes[0, 0]
    axis.barh(
        ["v1 ω/H0", "Planck 2015 T limit", "Saadeh+2016 T+P limit"],
        [scales["omega_over_H0"], PLANCK2015_OMEGA_OVER_H, SAADEH2016_OMEGA_OVER_H],
        color=["C3", "C0", "C0"],
    )
    axis.set_xscale("log")
    axis.set_title("Global-rotation reading of v1, excluded by the CMB")

    axis = axes[0, 1]
    skew = null["skew_theta_r_in_Mpc"]
    axis.hist(null["theta_mpc"], 60, density=True, alpha=0.7)
    axis.set_title(f"v1 estimator with no helicity: skew = {skew:.3f}")
    axis.set_xlabel(r"$\theta=\omega r\phi+z$ (r in Mpc)")

    axis = axes[1, 0]
    wavenumber = np.linspace(0.01, 0.3, 2000)
    axis.plot(wavenumber, np.sin(wavenumber * 147.0) / (wavenumber * 147.0), label="BAO, r_d = 147 Mpc")
    for harmonic in (1, 2, 3):
        axis.axvline(2.0 * np.pi * harmonic / 120.0, color="C3", ls="--", lw=1)
    axis.axvline(np.nan, color="C3", ls="--", label="v1 brane comb (not a v3 prediction)")
    axis.set_xlabel("k [1/Mpc]")
    axis.set_title("v1 brane spacing compared with BAO")
    axis.legend(fontsize=8)

    axis = axes[1, 1]
    counts = np.logspace(3, 5.3, 100)
    signal = 0.062
    axis.plot(counts, signal / np.sqrt(6.0 / counts), label="S=0.062, error √(6/N)")
    axis.axhline(5, color="k", lw=0.8)
    axis.axvline(8472, color="gray", lw=0.8, ls=":")
    axis.set_xscale("log")
    axis.set_xlabel("N filaments")
    axis.set_ylabel("significance (σ)")
    axis.set_title("Forecast only if the withdrawn signal were real")
    axis.legend(fontsize=8)

    fig.tight_layout()
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=130)
    plt.close(fig)
    return path
