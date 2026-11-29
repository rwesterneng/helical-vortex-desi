"""DESI DR2 BAO baseline for axial torsion.

The data vector is the public Gaussian BAO combination of all DESI DR2
tracers (arXiv:2503.14738), as distributed in
https://github.com/CobayaSampler/bao_data under ``desi_bao_dr2/``.
Only this published summary is bundled. H0 and r_d are degenerate in a
BAO-only fit and are reported as ``hrd = H0 r_d / c``.

The v3 baseline is ΛCDM (Ω_B0 = 0): Ω_m ≈ 0.2975, χ² ≈ 10.3 for 13 points.
For freely evolving torsion (m = 1) the same fit gives Ω_B0 < 0.23 at 95%
within the profiled grid. That limit is BAO-only; adding the CMB acoustic
scale tightens it. It is not a detection.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
from scipy.optimize import minimize

from helical_vortex.cosmology import TorsionCosmology, UnphysicalExpansion, w_torsion

DATA_DIR = Path(__file__).resolve().parent / "data"
MEAN_FILENAME = "desi_dr2_bao_ALL_mean.txt"
COV_FILENAME = "desi_dr2_bao_ALL_cov.txt"

SOURCE = (
    "DESI Collaboration, DESI DR2 Results II, arXiv:2503.14738; "
    "Gaussian BAO combination of all tracers "
    "(CobayaSampler/bao_data desi_bao_dr2/desi_gaussian_bao_ALL_GCcomb_{mean,cov}.txt). "
    "Column label rs is the drag-epoch sound horizon r_d."
)

# Profiled indices in the v3 figure. m = 1 is the free-torsion case.
PAPER_PROFILE_SLOPES = (1.0, 0.5, 0.0, -0.5)
# One-parameter 95% threshold, χ²_1.
CHI2_95 = 3.84

# Starting point and box used for the published baseline. They are a
# numerical choice that reproduces that fit, not a physical prior.
_START = (0.3, 0.0336)
_OM_BOX = (0.05, 0.7)


@dataclass(frozen=True)
class BaoData:
    """A Gaussian BAO data vector and its covariance, in D/r_d."""

    z: np.ndarray
    value: np.ndarray
    quantity: np.ndarray
    covariance: np.ndarray
    source: str = SOURCE

    def __post_init__(self) -> None:
        if self.z.shape != self.value.shape or self.z.shape != self.quantity.shape:
            raise ValueError("z, value, and quantity must have the same length")
        n = self.z.shape[0]
        if self.covariance.shape != (n, n):
            raise ValueError(f"covariance must be {(n, n)}, got {self.covariance.shape}")

    @property
    def n(self) -> int:
        return int(self.z.shape[0])

    def chi2(self, prediction) -> float:
        residual = self.value - np.asarray(prediction, dtype=float)
        return float(residual @ np.linalg.solve(self.covariance, residual))


@dataclass(frozen=True)
class BaoFit:
    """Minimum of the BAO χ² at fixed torsion parameters."""

    chi2: float
    omega_m0: float
    hrd: float
    omega_b0: float
    m: float
    ndata: int

    def as_dict(self) -> dict:
        return {
            "chi2": self.chi2,
            "omega_m": self.omega_m0,
            "hrd": self.hrd,
            "omega_b0": self.omega_b0,
            "m": self.m,
            "ndata": self.ndata,
        }


@dataclass(frozen=True)
class OmegaBProfile:
    """χ² along Ω_B0 at fixed m, with Ω_m and H0 r_d profiled out."""

    m: float
    grid: np.ndarray
    chi2: np.ndarray
    best_omega_b0: float
    min_chi2: float
    omega_b0_95_upper: float | None
    w: float

    @property
    def delta_chi2(self) -> np.ndarray:
        return self.chi2 - self.min_chi2

    def as_dict(self, include_grid: bool = True) -> dict:
        payload = {
            "m": self.m,
            "best_omega_b0": self.best_omega_b0,
            "min_chi2": self.min_chi2,
            "omega_b0_95_upper": self.omega_b0_95_upper,
            "w_torsion": self.w,
        }
        if include_grid:
            payload["grid"] = self.grid.tolist()
            payload["delta_chi2"] = self.delta_chi2.tolist()
        return payload


def load_desi_dr2(data_dir: Path | None = None) -> BaoData:
    """Load the bundled DESI DR2 BAO mean vector and covariance."""

    root = Path(data_dir) if data_dir is not None else DATA_DIR
    mean_path = root / MEAN_FILENAME
    cov_path = root / COV_FILENAME
    raw = np.loadtxt(mean_path, dtype=str)
    covariance = np.loadtxt(cov_path)
    return BaoData(
        z=raw[:, 0].astype(float),
        value=raw[:, 1].astype(float),
        quantity=raw[:, 2].astype(str),
        covariance=np.asarray(covariance, dtype=float),
    )


def fit_fixed_torsion(
    omega_b0: float,
    m: float,
    data: BaoData | None = None,
) -> BaoFit:
    """Profile Ω_m and H0 r_d / c at fixed Ω_B0 and m."""

    sample = data if data is not None else load_desi_dr2()

    def objective(point: np.ndarray) -> float:
        omega_m, hrd = float(point[0]), float(point[1])
        if not (_OM_BOX[0] < omega_m < _OM_BOX[1] and omega_m + omega_b0 < 1.0 and hrd > 0.0):
            return 1e9
        try:
            cosmology = TorsionCosmology(omega_m, omega_b0, m)
            prediction = cosmology.bao_vector(sample.z, sample.quantity, hrd)
            return sample.chi2(prediction)
        except (UnphysicalExpansion, ValueError):
            return 1e9

    result = minimize(
        objective,
        np.array(_START, dtype=float),
        method="Nelder-Mead",
        options={"xatol": 1e-6, "fatol": 1e-6},
    )
    omega_m, hrd = (float(v) for v in result.x)
    return BaoFit(
        chi2=float(result.fun),
        omega_m0=omega_m,
        hrd=hrd,
        omega_b0=float(omega_b0),
        m=float(m),
        ndata=sample.n,
    )


def fit_lcdm(data: BaoData | None = None) -> BaoFit:
    """Flat ΛCDM baseline (Ω_B0 = 0). m is irrelevant when the torsion vanishes."""

    return fit_fixed_torsion(0.0, m=1.0, data=data)


def profile_omega_b(
    m: float,
    grid: np.ndarray | None = None,
    data: BaoData | None = None,
) -> OmegaBProfile:
    """χ²(Ω_B0) at fixed m. The 95% upper edge is where Δχ² crosses 3.84."""

    sample = data if data is not None else load_desi_dr2()
    omega_grid = np.linspace(0.0, 0.3, 31) if grid is None else np.asarray(grid, dtype=float)
    chi = np.array(
        [fit_fixed_torsion(float(omega_b), m, data=sample).chi2 for omega_b in omega_grid]
    )
    imin = int(np.argmin(chi))
    delta = chi - chi.min()
    upper = None
    if delta[-1] > CHI2_95:
        upper = float(np.interp(CHI2_95, delta[imin:], omega_grid[imin:]))
    return OmegaBProfile(
        m=float(m),
        grid=omega_grid,
        chi2=chi,
        best_omega_b0=float(omega_grid[imin]),
        min_chi2=float(chi.min()),
        omega_b0_95_upper=upper,
        w=w_torsion(m),
    )


def paper_profiles(data: BaoData | None = None, grid_n: int = 31) -> dict[float, OmegaBProfile]:
    """The four slopes shown in the v3 figure."""

    sample = data if data is not None else load_desi_dr2()
    grid = np.linspace(0.0, 0.3, grid_n)
    return {m: profile_omega_b(m, grid=grid, data=sample) for m in PAPER_PROFILE_SLOPES}


def birefringence_degrees(
    omega_b0: float,
    m: float,
    g: float = 1.0,
    omega_m0: float = 0.31,
    z_source: float = 1089.0,
) -> float:
    """Isotropic cosmic birefringence if photons couple to axial torsion.

    β = (g/2) ∫ B c dt, with B0 / H0 = 2 √Ω_B0 and the integral taken from
    the observer to ``z_source``. The v3 paper quotes ≈ 8° × g for
    Ω_B0 = 0.002 and m = 1. There is no dipole: the background B is isotropic.
    """

    from scipy.integrate import quad

    from helical_vortex.cosmology import expansion_e2

    if omega_b0 < 0.0:
        raise ValueError("omega_b0 cannot be negative")
    if omega_b0 == 0.0 or g == 0.0:
        return 0.0
    b0 = 2.0 * float(np.sqrt(omega_b0))

    def integrand(z: float) -> float:
        ee = float(expansion_e2(1.0 / (1.0 + z), omega_m0, omega_b0, m))
        return b0 * (1.0 + z) ** (m - 1.0) / np.sqrt(ee)

    integral = quad(integrand, 0.0, z_source)[0]
    return float(np.degrees(0.5 * g * integral))
