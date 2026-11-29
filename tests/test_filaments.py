"""Handedness estimator and the synthetic null. No DESI catalog is loaded."""

import numpy as np
import pytest

from helical_vortex.filaments import (
    AWAITING_CATALOGS,
    Filament,
    MockNullHarness,
    geometric_handedness,
    mirror_polar,
    mirror_pseudovector,
    parity_flip,
    spin_flow_handedness,
)
from helical_vortex.preregistration import TESTS, WITHDRAWN_DR1_CLAIM


def test_status_says_the_catalogs_are_not_here():
    assert "DESI DR1" in AWAITING_CATALOGS
    assert "mock" in AWAITING_CATALOGS.lower()
    assert "AbacusSummit" in AWAITING_CATALOGS


def test_right_handed_helix_and_its_mirror():
    parameter = np.linspace(0.0, 6.0 * np.pi, 160)
    spine = np.column_stack([np.cos(parameter), np.sin(parameter), parameter])
    assert geometric_handedness(spine) == 1.0
    assert geometric_handedness(mirror_polar(spine, axis=0)) == -1.0


def test_straight_and_short_spines_are_unoriented():
    straight = np.column_stack([np.linspace(0.0, 1.0, 8), np.zeros(8), np.zeros(8)])
    assert geometric_handedness(straight) == 0.0
    assert geometric_handedness(straight[:3]) == 0.0


def test_spin_flow_sign_and_parity():
    spin = np.array([0.3, -0.5, 0.8])
    flow = np.array([0.2, 0.7, -0.4])
    assert spin_flow_handedness(spin, flow) == -1.0
    assert spin_flow_handedness(spin, -flow) == 1.0
    assert spin_flow_handedness(np.array([1.0, 0.0, 0.0]), np.array([0.0, 1.0, 0.0])) == 0.0
    mirrored = spin_flow_handedness(mirror_pseudovector(spin), mirror_polar(flow))
    assert mirrored == -spin_flow_handedness(spin, flow)


def test_mock_null_is_centered_and_labeled_synthetic():
    harness = MockNullHarness(n_filaments=200, n_realizations=40, seed=1)
    null = harness.null_distribution()
    assert abs(float(null.mean())) < 0.05
    assert harness.p_value(0.0) == 1.0
    assert harness.p_value(1.0) < 0.05
    summary = harness.summary()
    assert summary["status"] == AWAITING_CATALOGS
    assert "Not a DESI mock" in summary["note"]
    assert set(summary["demo_means_by_cap"]) == {"NGC", "SGC"}


def test_parity_flip_negates_the_catalog_mean():
    harness = MockNullHarness(n_filaments=40, n_realizations=2, seed=4)
    catalog = harness.synthetic_catalog(seed=9)
    flipped = harness.synthetic_catalog(seed=9, parity_flip_catalog=True)
    manual = [parity_flip(item) for item in catalog]
    assert np.allclose(flipped[0].spine, manual[0].spine)
    assert harness.mean_handedness(flipped) == pytest.approx(-harness.mean_handedness(catalog))


def test_spin_flow_refuses_a_spine_only_filament():
    filament = Filament(spine=np.zeros((5, 3)))
    with pytest.raises(ValueError, match="DESI velocities are not bundled"):
        harness_handedness(filament)


def harness_handedness(filament):
    from helical_vortex.filaments import handedness

    return handedness(filament, statistic="spin_flow")


def test_preregistration_names_the_filament_test_and_the_withdrawal():
    names = {item.name for item in TESTS}
    assert "filament_handedness" in names
    filament = next(item for item in TESTS if item.name == "filament_handedness")
    assert "saddle" in filament.observable
    assert "mocks" in filament.falsified_if
    assert "withdrawn" in WITHDRAWN_DR1_CLAIM.lower()
    curvature = next(item for item in TESTS if item.name == "apparent_curvature")
    assert "0.23" in curvature.baseline
    assert "flat" in curvature.prediction.lower()
