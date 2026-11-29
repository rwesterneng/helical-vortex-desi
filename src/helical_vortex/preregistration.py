"""Pre-registered tests from the v3 paper.

These are the falsification criteria, not results. The filament measurement
has not been run: the catalog and the survey mocks are not in this repository.
The BAO row is the one test with a numerical baseline here (see ``bao``).
"""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class PreRegisteredTest:
    name: str
    observable: str
    baseline: str
    decisive_data: str
    prediction: str
    falsified_if: str


WITHDRAWN_DR1_CLAIM = (
    "The 6.2% helical skewness (about 2.5σ) reported for 8,472 DESI DR1 "
    "filaments in v1/v2 is withdrawn. It was not mock-validated."
)

TESTS: tuple[PreRegisteredTest, ...] = (
    PreRegisteredTest(
        name="filament_handedness",
        observable=(
            "h = sign(Omega_fil · e_hat from saddle to node); "
            "survey statistic is the mean of h"
        ),
        baseline="DESI DR1 large-scale structure, once public filament catalogs and mocks are wired in",
        decisive_data="DESI DR2 spectra (public 2027) and DR3",
        prediction="Mean h nonzero if the Universe has net kinetic helicity; isotropic monopole; sign stable in redshift",
        falsified_if=(
            "Mean h consistent with parity-symmetric mocks, or a dipole without a monopole"
        ),
    ),
    PreRegisteredTest(
        name="parity_odd_4pcf",
        observable="Parity-odd galaxy 4-point correlation",
        baseline="DESI DR1 LRG, consistent with zero (arXiv:2512.20132)",
        decisive_data="DESI DR2 LRG and ELG",
        prediction="Nonzero only if the mean kinetic helicity is nonzero in the initial conditions or the dynamics",
        falsified_if="DR2 parity-odd 4PCF null at the amplitude implied by the filament mean",
    ),
    PreRegisteredTest(
        name="apparent_curvature",
        observable="H(z) versus the flat transverse distance D_M = chi",
        baseline="DESI DR2 BAO dry run in this package: Omega_B0 < 0.23 (95%, m = 1, BAO only)",
        decisive_data="DESI DR2 combined with the CMB, then DR3",
        prediction="Apparent Omega_k = Omega_B0 >= 0, with flat D_M (no sinh distortion)",
        falsified_if=(
            "Apparent Omega_k < 0 at more than 3σ, which rules torsion out as the cause, "
            "or an H(z) excess that comes with curved D_M"
        ),
    ),
    PreRegisteredTest(
        name="dark_energy_shape",
        observable="w(z) inferred by a dust-conserving observer",
        baseline="No supernova likelihood in this package",
        decisive_data="DESI DR2 or DR3 plus supernovae",
        prediction="w_T = -1 + 2m/3; a late peak in helicity crosses the phantom line",
        falsified_if="w < -1 today with no late growth of kinetic helicity",
    ),
    PreRegisteredTest(
        name="cosmic_birefringence",
        observable="Isotropic CMB polarization rotation",
        baseline="WMAP+Planck 0.342 deg, ACT DR6 0.215 ± 0.074 deg",
        decisive_data="Simons Observatory and LiteBIRD",
        prediction=(
            "With a photon–axial-torsion coupling g, beta ≈ 8 deg × g "
            "for Omega_B0 = 0.002 and m = 1; no dipole"
        ),
        falsified_if="A significant birefringence dipole, or a vanishing isotropic beta when g is nonzero",
    ),
    PreRegisteredTest(
        name="galaxy_handedness",
        observable="Galaxy spin monopole",
        baseline="Legacy Surveys, Euclid, and Rubin analyses so far consistent with isotropy",
        decisive_data="Legacy Surveys DR10, Euclid, Rubin",
        prediction="An S/Z monopole whose sign matches the filament mean",
        falsified_if="Mirror-debiased amplitude below 1% (95%) while the filament mean is nonzero",
    ),
    PreRegisteredTest(
        name="global_rotation",
        observable="Cosmic vorticity",
        baseline="Planck limit (omega/H)_0 < 5.2e-11 (Saadeh et al. 2016)",
        decisive_data="Already decisive",
        prediction="None. The hypothesis has no preferred axis",
        falsified_if="Not applicable: a global rotation at the Hubble scale is already excluded, and v3 does not predict one",
    ),
)


def as_rows() -> list[dict[str, str]]:
    return [test.__dict__.copy() for test in TESTS]
