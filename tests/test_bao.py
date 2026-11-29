"""DESI DR2 BAO baseline. The headline numbers are the v3 paper's."""

import numpy as np
import pytest

from helical_vortex.bao import (
    SOURCE,
    birefringence_degrees,
    fit_fixed_torsion,
    fit_lcdm,
    load_desi_dr2,
    profile_omega_b,
)
from helical_vortex.cosmology import lcdm


@pytest.fixture(scope="module")
def desi():
    return load_desi_dr2()


def test_bundled_vector_is_the_public_dr2_combination(desi):
    assert desi.n == 13
    assert desi.z[0] == pytest.approx(0.295)
    assert desi.quantity[0] == "DV_over_rs"
    assert desi.covariance.shape == (13, 13)
    assert np.allclose(desi.covariance, desi.covariance.T)
    assert np.all(np.linalg.eigvalsh(desi.covariance) > 0.0)
    assert "arXiv:2503.14738" in SOURCE
    assert "CobayaSampler/bao_data" in SOURCE
    assert "desi_gaussian_bao_ALL_GCcomb" in SOURCE


def test_dr2_lcdm_baseline_reproduces_the_paper(desi):
    fit = fit_lcdm(desi)
    assert fit.ndata == 13
    assert fit.omega_b0 == 0.0
    # v3 text: Ω_m = 0.2975, χ² = 10.3 for 13 points.
    assert fit.omega_m0 == pytest.approx(0.2975, abs=5e-4)
    assert fit.chi2 == pytest.approx(10.3, abs=0.05)
    assert fit.hrd == pytest.approx(0.03387, abs=2e-4)
    cosmology = lcdm(fit.omega_m0)
    prediction = cosmology.bao_vector(desi.z, desi.quantity, fit.hrd)
    assert desi.chi2(prediction) == pytest.approx(fit.chi2, rel=1e-8)


def test_zero_torsion_chi2_does_not_depend_on_m(desi):
    reference = fit_lcdm(desi)
    other = fit_fixed_torsion(0.0, m=-0.5, data=desi)
    assert other.chi2 == pytest.approx(reference.chi2, abs=1e-4)
    assert other.omega_m0 == pytest.approx(reference.omega_m0, abs=1e-4)


def test_m1_profile_upper_limit_is_0_23(desi):
    profile = profile_omega_b(1.0, data=desi)
    assert profile.omega_b0_95_upper == pytest.approx(0.230, abs=0.01)
    assert profile.min_chi2 <= fit_lcdm(desi).chi2 + 1e-6
    assert profile.w == pytest.approx(-1.0 / 3.0)
    # Ω_B0 = 0 sits on the grid and is the ΛCDM point.
    assert profile.grid[0] == 0.0
    assert profile.chi2[0] == pytest.approx(fit_lcdm(desi).chi2, abs=1e-4)


def test_constant_torsion_is_degenerate_with_lambda(desi):
    profile = profile_omega_b(0.0, data=desi)
    assert profile.omega_b0_95_upper is None
    assert profile.delta_chi2.max() < 0.05


def test_birefringence_scale_quoted_in_the_paper():
    degrees = birefringence_degrees(0.002, m=1.0, g=1.0)
    assert degrees == pytest.approx(8.07, abs=0.05)
    assert birefringence_degrees(0.0, m=1.0) == 0.0
