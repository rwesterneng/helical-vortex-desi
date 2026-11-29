"""Flat FLRW background with axial torsion B = B0 a^{-m}.

The Einstein–Cartan equations for isotropic torsion (see ``derivation``) reduce,
for vanishing vector torsion and dust, to

    H^2 = κ ρ_m / 3 + Λ / 3 + B^2 / 4
    ä/a = -κ ρ_m / 6 + Λ / 3

with an exchange term when B is not proportional to a^{-1}:

    ρ̇_m + 3 H ρ_m = -(3 / 2κ) B (Ḃ + H B).

Parameterization used here (c = 1 units inside E(z); distances converted with
c and H0):

    Ω_B(a) = Ω_B0 a^{-2m},   Ω_B0 = B0^2 / (4 H0^2)
    a^3 Ω_m(a) = Ω_m0 + [2(1-m)/(3-2m)] Ω_B0 (1 - a^{3-2m})
    Ω_Λ = 1 - Ω_m0 - Ω_B0

Spatial sections stay flat, so the comoving transverse distance is the
line-of-sight comoving distance. The a^{-2} piece (m = 1) therefore moves H(z)
the way an open curvature term would, without the sinh distortion of D_M.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.integrate import quad

from helical_vortex.constants import C_KM_S

# m = 3/2 makes the integrating factor resonate with a^{-2m}. Handled apart.
_M_POLE = 1.5


class UnphysicalExpansion(ValueError):
    """E(z)^2 is not positive, so distances and H(z) are undefined."""


def w_torsion(m: float) -> float:
    """Effective equation of state of the torsion leftover, w_T = -1 + 2m/3.

    An observer who assumes conserved dust absorbs part of the exchange into
    Ω_m and reads the rest as a component proportional to a^{-2m}. Freely
    evolving axial torsion (m = 1) has w_T = -1/3 and does not accelerate.
    """

    return -1.0 + 2.0 * float(m) / 3.0


def a3_omega_m(a, omega_m0: float, omega_b0: float, m: float):
    """Return a^3 Ω_m(a), the quantity conserved when m = 1."""

    a = np.asarray(a, dtype=float)
    if abs(m - _M_POLE) < 1e-8:
        return omega_m0 + omega_b0 * np.log(a)
    coeff = 2.0 * (1.0 - m) / (3.0 - 2.0 * m)
    return omega_m0 + coeff * omega_b0 * (1.0 - np.power(a, 3.0 - 2.0 * m))


def expansion_e2(a, omega_m0: float, omega_b0: float, m: float):
    """E(a)^2 = H(a)^2 / H0^2."""

    a = np.asarray(a, dtype=float)
    omega_l = 1.0 - omega_m0 - omega_b0
    omega_m = a3_omega_m(a, omega_m0, omega_b0, m) / np.power(a, 3.0)
    omega_b = omega_b0 * np.power(a, -2.0 * m)
    return omega_m + omega_l + omega_b


def curved_transverse_distance(chi_mpc: float, omega_k: float, h0: float) -> float:
    """Constant-curvature D_M (Mpc) for a line-of-sight comoving distance chi.

    Open universes (Ω_k > 0) use sinh. This model does not: its D_M equals chi
    even when Ω_B0 > 0. The helper exists so that difference can be measured.
    """

    chi_mpc = float(chi_mpc)
    dh0 = C_KM_S / float(h0)
    chi = chi_mpc / dh0
    if abs(omega_k) < 1e-12:
        return chi_mpc
    scale = np.sqrt(abs(omega_k))
    if omega_k > 0.0:
        return float(dh0 / scale * np.sinh(scale * chi))
    return float(dh0 / scale * np.sin(scale * chi))


@dataclass
class TorsionCosmology:
    """Flat dust + Λ + axial torsion B ∝ a^{-m}.

    Parameters
    ----------
    omega_m0 :
        Matter density today, κ ρ_m(today) / (3 H0^2). This is the true
        density, including whatever the torsion has exchanged with matter.
    omega_b0 :
        Torsion density today, B0^2 / (4 H0^2). Zero recovers flat ΛCDM.
    m :
        Evolution index in B = B0 a^{-m}. m = 1 is free axial torsion
        (conserved matter, w_T = -1/3).
    h0 :
        Hubble constant in km/s/Mpc. It sets the megaparsec scale of
        distances. BAO ratios D/r_d do not depend on it once r_d is given.
    """

    omega_m0: float
    omega_b0: float = 0.0
    m: float = 1.0
    h0: float = 67.4

    def __post_init__(self) -> None:
        self.omega_m0 = float(self.omega_m0)
        self.omega_b0 = float(self.omega_b0)
        self.m = float(self.m)
        self.h0 = float(self.h0)
        if self.omega_m0 <= 0.0:
            raise ValueError("omega_m0 must be positive")
        if self.omega_b0 < 0.0:
            raise ValueError("omega_b0 = B0^2/(4 H0^2) cannot be negative")
        if self.h0 <= 0.0:
            raise ValueError("h0 must be positive")

    @property
    def omega_lambda(self) -> float:
        return 1.0 - self.omega_m0 - self.omega_b0

    @property
    def c_over_h0(self) -> float:
        """c/H0 in Mpc."""

        return C_KM_S / self.h0

    def e2(self, z):
        self._check_z(z)
        a = 1.0 / (1.0 + np.asarray(z, dtype=float))
        return expansion_e2(a, self.omega_m0, self.omega_b0, self.m)

    def e(self, z):
        value = np.asarray(self.e2(z), dtype=float)
        if np.any(value <= 0.0):
            raise UnphysicalExpansion("E(z)^2 is not positive for these parameters")
        return np.sqrt(value)

    def hubble(self, z):
        """H(z) in km/s/Mpc."""

        return self.h0 * self.e(z)

    def omega_m(self, z):
        self._check_z(z)
        a = 1.0 / (1.0 + np.asarray(z, dtype=float))
        return a3_omega_m(a, self.omega_m0, self.omega_b0, self.m) / np.power(a, 3.0)

    def omega_b(self, z):
        self._check_z(z)
        a = 1.0 / (1.0 + np.asarray(z, dtype=float))
        return self.omega_b0 * np.power(a, -2.0 * self.m)

    def comoving_distance(self, z) -> float | np.ndarray:
        """Line-of-sight comoving distance χ(z) in Mpc. Equals D_M."""

        return self._scale(self._dimensionless_chi(z))

    def transverse_comoving_distance(self, z) -> float | np.ndarray:
        """D_M in Mpc. Flat spatial sections, so D_M = χ even if Ω_B0 > 0."""

        return self.comoving_distance(z)

    def hubble_distance(self, z) -> float | np.ndarray:
        """D_H = c / H(z) in Mpc."""

        return self._scale(1.0 / self.e(z))

    def angular_diameter_distance(self, z) -> float | np.ndarray:
        """D_A = D_M / (1+z) in Mpc."""

        z_arr = np.asarray(z, dtype=float)
        da = self.comoving_distance(z_arr) / (1.0 + z_arr)
        return self._unwrap(z, da)

    def luminosity_distance(self, z) -> float | np.ndarray:
        """D_L = (1+z) D_M in Mpc."""

        z_arr = np.asarray(z, dtype=float)
        dl = self.comoving_distance(z_arr) * (1.0 + z_arr)
        return self._unwrap(z, dl)

    def volume_averaged_distance(self, z) -> float | np.ndarray:
        """D_V = (z D_M^2 D_H)^{1/3} in Mpc."""

        z_arr = np.asarray(z, dtype=float)
        dm = np.asarray(self.comoving_distance(z_arr), dtype=float)
        dh = np.asarray(self.hubble_distance(z_arr), dtype=float)
        dv = np.power(np.maximum(z_arr, 0.0) * dm**2 * dh, 1.0 / 3.0)
        dv = np.where(z_arr == 0.0, 0.0, dv)
        return self._unwrap(z, dv)

    def dm_over_rd(self, z, rd_mpc: float):
        """BAO observable D_M / r_d."""

        return self._over_rd(self.comoving_distance(z), rd_mpc)

    def dh_over_rd(self, z, rd_mpc: float):
        """BAO observable D_H / r_d."""

        return self._over_rd(self.hubble_distance(z), rd_mpc)

    def dv_over_rd(self, z, rd_mpc: float):
        """BAO observable D_V / r_d."""

        return self._over_rd(self.volume_averaged_distance(z), rd_mpc)

    def bao(self, quantity: str, z, rd_mpc: float):
        """One BAO ratio. ``quantity`` is DM, DH, DV, or a ``*_over_rs`` label."""

        kind = _bao_kind(quantity)
        if kind == "DM":
            return self.dm_over_rd(z, rd_mpc)
        if kind == "DH":
            return self.dh_over_rd(z, rd_mpc)
        return self.dv_over_rd(z, rd_mpc)

    def dimensionless_bao(self, z: float, quantity: str, hrd: float) -> float:
        """D/r_d from distances in units of c/H0 and hrd = H0 r_d / c.

        BAO-only fits use this form because H0 and r_d are degenerate.
        """

        if hrd <= 0.0:
            raise ValueError("hrd = H0 r_d / c must be positive")
        dm, dh, dv = self._dimensionless_set(float(z))
        kind = _bao_kind(quantity)
        return {"DM": dm, "DH": dh, "DV": dv}[kind] / hrd

    def bao_vector(self, z, quantity, hrd: float) -> np.ndarray:
        """Predict a data vector of BAO ratios. Repeated redshifts are reused."""

        z = np.asarray(z, dtype=float)
        quantity = np.asarray(quantity)
        cache: dict[float, tuple[float, float, float]] = {}
        out = np.empty(z.shape[0], dtype=float)
        for i, (zi, qi) in enumerate(zip(z, quantity)):
            key = float(zi)
            if key not in cache:
                cache[key] = self._dimensionless_set(key)
            dm, dh, dv = cache[key]
            kind = _bao_kind(str(qi))
            out[i] = {"DM": dm, "DH": dh, "DV": dv}[kind] / hrd
        return out

    def _dimensionless_set(self, z: float) -> tuple[float, float, float]:
        dm = self._chi_one(z)
        dh = 1.0 / float(np.asarray(self.e(z)))
        if z == 0.0:
            dv = 0.0
        else:
            dv = float((z * dm**2 * dh) ** (1.0 / 3.0))
        return dm, dh, dv

    def _dimensionless_chi(self, z):
        z_arr = np.atleast_1d(np.asarray(z, dtype=float))
        out = np.array([self._chi_one(float(zi)) for zi in z_arr.ravel()], dtype=float)
        return self._unwrap(z, out.reshape(z_arr.shape))

    def _chi_one(self, z: float) -> float:
        self._check_z(z)
        if z == 0.0:
            return 0.0
        # Probe the interval before integrating so a negative E^2 is an error
        # rather than a quietly wrong quadrature.
        probe = np.linspace(0.0, z, 64)
        if np.any(np.asarray(self.e2(probe)) <= 0.0):
            raise UnphysicalExpansion("E(z)^2 is not positive on [0, z]")

        def integrand(zp: float) -> float:
            return 1.0 / float(np.sqrt(self.e2(zp)))

        value, _err = quad(integrand, 0.0, z, epsabs=1.49e-8, limit=200)
        return float(value)

    def _scale(self, dimensionless):
        return self.c_over_h0 * dimensionless

    @staticmethod
    def _check_z(z) -> None:
        if np.any(np.asarray(z, dtype=float) < 0.0):
            raise ValueError("redshift must be >= 0")

    @staticmethod
    def _unwrap(z, value):
        value = np.asarray(value, dtype=float)
        if np.ndim(z) == 0:
            return float(np.reshape(value, ()))
        return value

    @staticmethod
    def _over_rd(distance, rd_mpc: float):
        if rd_mpc <= 0.0:
            raise ValueError("r_d must be positive")
        return np.asarray(distance, dtype=float) / float(rd_mpc)


def lcdm(omega_m0: float, h0: float = 67.4) -> TorsionCosmology:
    """Flat ΛCDM. Torsion is off; the result does not depend on m."""

    return TorsionCosmology(omega_m0=omega_m0, omega_b0=0.0, m=1.0, h0=h0)


def constant_torsion_as_dark_energy(
    omega_lambda_eff: float = 0.7, omega_m_observed: float = 0.3
) -> dict[str, float]:
    """m = 0 and Λ = 0: the true Ω_m0 required to mimic a cosmological constant.

    For constant B the expansion is exactly ΛCDM with a shifted matter
    density, and the constant piece contributed by torsion is Ω_B0 / 3.
    Matching Ω_Λ^eff ≈ 0.7 forces the true matter density negative.
    """

    if omega_lambda_eff <= 0.0 or omega_m_observed <= 0.0:
        raise ValueError("effective densities must be positive")
    omega_b0 = 3.0 * omega_lambda_eff
    omega_m0 = omega_m_observed - (2.0 / 3.0) * omega_b0
    return {
        "omega_b0": omega_b0,
        "omega_m0": omega_m0,
        "omega_lambda": 0.0,
        "omega_m_observed": omega_m_observed,
        "omega_lambda_eff": omega_lambda_eff,
    }


_BAO_KINDS = {
    "DM": "DM",
    "DH": "DH",
    "DV": "DV",
    "DM_OVER_RS": "DM",
    "DH_OVER_RS": "DH",
    "DV_OVER_RS": "DV",
    "DM_OVER_RD": "DM",
    "DH_OVER_RD": "DH",
    "DV_OVER_RD": "DV",
}


def _bao_kind(quantity: str) -> str:
    key = quantity.strip().upper()
    try:
        return _BAO_KINDS[key]
    except KeyError as exc:
        raise ValueError(
            f"unknown BAO quantity {quantity!r}; expected DM, DH, DV, or *_over_rs"
        ) from exc
