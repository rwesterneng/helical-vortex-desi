"""Checks that retire the v1/v2 global-rotation and 6.2% claims."""

import pytest
import sympy as sp

from helical_vortex.theory import (
    filament_forecast,
    paper_metric_geometry,
    run_checks,
    scale_comparisons,
    v1_estimator_null,
    withdrawn_table1,
)


def test_global_rotation_reading_is_excluded_by_the_cmb():
    scales = scale_comparisons()
    assert scales["omega_over_H0"] == pytest.approx(0.549, abs=0.002)
    assert scales["orders_of_magnitude_above_saadeh2016"] == pytest.approx(10.02, abs=0.02)
    assert scales["nil_effective_Omega_k"] == pytest.approx(0.101, abs=0.002)
    assert scales["desi_dr2_cmb_Omega_k"][0] == pytest.approx(0.0023)


def test_withdrawn_table_errors_are_smaller_than_the_sampling_error():
    table = withdrawn_table1()
    row = table["All"]
    assert row["N"] == 8472
    assert row["skew_se_gaussian"] == pytest.approx(0.0266, abs=0.001)
    assert row["sigma_paper"] < row["skew_se_gaussian"]
    assert row["S_over_se_gaussian"] == pytest.approx(2.33, abs=0.02)
    assert "withdrawn" in table["note"].lower()


def test_v1_estimator_null_is_the_redshift_distribution():
    null = v1_estimator_null(seed=1)
    assert null["n"] == 8472
    assert null["skew_theta_r_in_Mpc"] == pytest.approx(-0.378266, abs=1e-4)
    assert null["skew_theta_r_in_Mpc"] == pytest.approx(null["skew_of_redshifts"], abs=1e-6)
    assert null["max_abs_omega_r_phi_Mpc"] < 1e-12


def test_five_sigma_forecast_for_the_withdrawn_signal():
    forecast = filament_forecast()
    assert forecast["n_for_5sigma"] == pytest.approx(39021.85, rel=1e-6)
    assert forecast["sigma_by_n"]["8472"] == pytest.approx(2.33, abs=0.01)


def test_v1_metric_is_torsion_free():
    geometry = paper_metric_geometry()
    assert geometry["nil"]["levi_civita_torsion_free"]
    assert geometry["singular_axis"]["levi_civita_torsion_free"]
    assert geometry["nil"]["energy_density_sign"] == "negative"
    assert geometry["singular_axis"]["energy_density_sign"] == "negative"
    nil = sp.sympify(geometry["nil"]["R3"])
    singular = sp.sympify(geometry["singular_axis"]["R3"])
    assert sp.simplify(nil - sp.sympify("-2*kappa**2")) == 0
    assert sp.simplify(singular - sp.sympify("-alpha**2/(2*r**2)")) == 0


def test_run_checks_json_has_no_sample_arrays():
    payload = run_checks(include_geometry=False)
    assert payload["withdrawn"] is True
    assert "theta_mpc" not in payload["v1_estimator_null"]
    assert "geometry" not in payload
