"""Background cosmology: ΛCDM is recovered at B = 0, and the torsion identities hold."""

import numpy as np
import pytest
from scipy.integrate import quad

from helical_vortex.cosmology import (
    TorsionCosmology,
    UnphysicalExpansion,
    a3_omega_m,
    constant_torsion_as_dark_energy,
    curved_transverse_distance,
    expansion_e2,
    lcdm,
    w_torsion,
)
from helical_vortex.constants import C_KM_S
from helical_vortex.magnitude import coupling_enhancement, minimal_ec


def test_expansion_is_flat_today():
    assert expansion_e2(1.0, 0.31, 0.02, 1.0) == pytest.approx(1.0)
    assert expansion_e2(1.0, 0.31, 0.02, 1.5) == pytest.approx(1.0)


def test_lcdm_recovered_when_torsion_is_zero():
    torsion = TorsionCosmology(0.3, omega_b0=0.0, m=0.4, h0=70.0)
    plain = lcdm(0.3, h0=70.0)
    for redshift in (0.0, 0.2, 1.0, 2.5):
        assert torsion.hubble(redshift) == pytest.approx(plain.hubble(redshift))
        assert torsion.comoving_distance(redshift) == pytest.approx(plain.comoving_distance(redshift))
        assert torsion.hubble_distance(redshift) == pytest.approx(plain.hubble_distance(redshift))
        assert torsion.volume_averaged_distance(redshift) == pytest.approx(
            plain.volume_averaged_distance(redshift)
        )
    hubble = np.sqrt(0.3 * 2.0**3 + 0.7)
    assert plain.hubble(1.0) == pytest.approx(70.0 * hubble)


def test_lcdm_distance_matches_an_independent_integral():
    omega_m = 0.3
    h0 = 67.4

    def integrand(redshift):
        return 1.0 / np.sqrt(omega_m * (1.0 + redshift) ** 3 + (1.0 - omega_m))

    chi = quad(integrand, 0.0, 1.0)[0]
    cosmology = lcdm(omega_m, h0=h0)
    assert cosmology.comoving_distance(1.0) == pytest.approx(chi * C_KM_S / h0, rel=1e-8)


def test_distance_definitions_and_bao_ratios():
    rd = 150.0
    redshift = 0.8
    cosmology = lcdm(0.3, h0=67.4)
    dm = cosmology.comoving_distance(redshift)
    dh = cosmology.hubble_distance(redshift)
    dv = cosmology.volume_averaged_distance(redshift)
    assert cosmology.transverse_comoving_distance(redshift) == pytest.approx(dm)
    assert cosmology.angular_diameter_distance(redshift) == pytest.approx(dm / (1.0 + redshift))
    assert cosmology.luminosity_distance(redshift) == pytest.approx(dm * (1.0 + redshift))
    assert dv == pytest.approx((redshift * dm**2 * dh) ** (1.0 / 3.0))
    assert cosmology.hubble_distance(0.0) == pytest.approx(C_KM_S / 67.4)
    assert cosmology.dm_over_rd(redshift, rd) == pytest.approx(dm / rd)
    assert cosmology.dh_over_rd(redshift, rd) == pytest.approx(dh / rd)
    assert cosmology.dv_over_rd(redshift, rd) == pytest.approx(dv / rd)
    hrd = 67.4 * rd / C_KM_S
    assert cosmology.dimensionless_bao(redshift, "DM_over_rs", hrd) == pytest.approx(dm / rd)
    assert cosmology.dimensionless_bao(redshift, "DH_over_rd", hrd) == pytest.approx(dh / rd)
    assert cosmology.dimensionless_bao(redshift, "DV_over_rs", hrd) == pytest.approx(dv / rd)
    grid = np.array([0.0, 0.5, 1.0])
    distances = cosmology.comoving_distance(grid)
    assert distances.shape == (3,)
    assert distances[0] == pytest.approx(0.0)
    assert distances[2] > distances[1]


def test_free_torsion_conserves_matter_and_does_not_curve_dm():
    cosmology = TorsionCosmology(0.3, omega_b0=0.05, m=1.0, h0=67.4)
    redshift = np.array([0.0, 0.5, 1.5])
    assert cosmology.omega_m(redshift) == pytest.approx(0.3 * (1.0 + redshift) ** 3)
    assert cosmology.omega_b(redshift) == pytest.approx(0.05 * (1.0 + redshift) ** 2)
    chi = cosmology.comoving_distance(1.0)
    assert cosmology.transverse_comoving_distance(1.0) == pytest.approx(chi)
    # The same χ fed through an open FLRW formula is larger. At z=1 and
    # Ω_k=0.05 the difference is a fraction of a percent; torsion does not apply it.
    curved = curved_transverse_distance(chi, omega_k=0.05, h0=67.4)
    assert curved > chi * (1.0 + 1e-3)


@pytest.mark.parametrize("slope", [1.0, 0.0, 0.5, -0.5, 1.5, 2.0])
def test_matter_exchange_matches_the_continuity_equation(slope):
    cosmology = TorsionCosmology(0.3, omega_b0=0.04, m=slope)
    scale = 0.4
    step = 1e-5

    def omega_m(a):
        return cosmology.omega_m(1.0 / a - 1.0)

    derivative = (omega_m(scale * np.exp(step)) - omega_m(scale * np.exp(-step))) / (2.0 * step)
    rhs = -2.0 * (1.0 - slope) * cosmology.omega_b(1.0 / scale - 1.0)
    assert derivative + 3.0 * omega_m(scale) == pytest.approx(rhs, abs=1e-5)


def test_pole_in_the_exchange_matches_a_nearby_slope():
    scale = 0.4
    exact = a3_omega_m(scale, 0.3, 0.05, 1.5)
    nearby = a3_omega_m(scale, 0.3, 0.05, 1.5 + 1e-6)
    assert exact == pytest.approx(float(nearby), rel=1e-5)


def test_w_torsion_and_lambda_replacement():
    assert w_torsion(1.0) == pytest.approx(-1.0 / 3.0)
    assert w_torsion(0.0) == pytest.approx(-1.0)
    assert w_torsion(-0.5) == pytest.approx(-1.0 - 1.0 / 3.0)
    replacement = constant_torsion_as_dark_energy(0.7, 0.3)
    assert replacement["omega_m0"] < 0.0
    assert replacement["omega_b0"] == pytest.approx(2.1)


def test_minimal_ec_is_far_below_a_desi_scale_density():
    estimate = minimal_ec()
    assert estimate["B_over_H0c"] == pytest.approx(3.48957064891637e-10, rel=1e-10)
    assert estimate["omega_b0"] == pytest.approx(3.044275828444654e-20, rel=1e-10)
    assert estimate["v_over_R_s"] == pytest.approx(9.72e-19, rel=1e-3)
    assert coupling_enhancement(1e-3) > 1e8


def test_negative_torsion_density_and_negative_redshift_are_rejected():
    with pytest.raises(ValueError):
        TorsionCosmology(0.3, omega_b0=-0.01)
    cosmology = lcdm(0.3)
    with pytest.raises(ValueError):
        cosmology.comoving_distance(-0.1)
    with pytest.raises(UnphysicalExpansion):
        # m > 3/2 can drive E^2 negative in the past for a large torsion density.
        TorsionCosmology(0.2, omega_b0=0.7, m=3.0).comoving_distance(2.0)
