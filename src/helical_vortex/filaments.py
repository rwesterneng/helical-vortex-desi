"""Filament-handedness estimator and a synthetic mock-null harness.

STATUS: awaiting DESI DR1 filament catalogs and mocks.

The pre-registered statistic (v3 paper) is the sign of the filament spin
dotted into the saddle-to-node direction. The null must come from at least
1000 public DESI mocks (AbacusSummit or EZmock) with the same footprint,
n(z), and pipeline, plus a mirror flip and separate NGC and SGC means.
Those catalogs are not bundled, and this module does not download them.

``MockNullHarness`` draws isotropic synthetic spines and uncorrelated spins
so the estimator, the parity flip, and the cap split can be tested. A result
from that harness is not a DESI measurement and is not a detection.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

AWAITING_CATALOGS = (
    "Awaiting DESI DR1 filament catalogs and mocks (AbacusSummit/EZmock). "
    "The estimator and MockNullHarness run only on synthetic catalogs. "
    "No DESI detection is claimed."
)

# Below this absolute triple product or projected spin, the spine is treated
# as unoriented rather than as a noisy sign.
_DEGENERATE = 1e-12


@dataclass
class Filament:
    """One filament spine and, when the catalog provides them, its spin and flow.

    ``spin`` is the vector from the line-of-sight velocity difference across
    the spine (Wang et al. 2021). ``saddle_to_node`` points along the filament
    from saddle to node. ``cap`` is ``"NGC"`` or ``"SGC"`` when known.
    Synthetic filaments fill these fields; real DESI values are not included.
    """

    spine: np.ndarray
    spin: np.ndarray | None = None
    saddle_to_node: np.ndarray | None = None
    cap: str | None = None

    def __post_init__(self) -> None:
        self.spine = np.asarray(self.spine, dtype=float)
        if self.spine.ndim != 2 or self.spine.shape[1] != 3:
            raise ValueError("spine must have shape (N, 3)")
        if self.spin is not None:
            self.spin = np.asarray(self.spin, dtype=float)
        if self.saddle_to_node is not None:
            self.saddle_to_node = np.asarray(self.saddle_to_node, dtype=float)


def geometric_handedness(spine: np.ndarray) -> float:
    """Sign of the mean scalar triple product of consecutive unit tangents.

    h = sign( mean_i (t_i × t_{i+1}) · t_{i+2} ). A right-handed helix
    (cos s, sin s, s) returns +1, its mirror returns -1, and a straight
    spine returns 0. This is the geometric stub from the test plan. The
    pre-registered survey statistic is ``spin_flow_handedness``.
    """

    points = np.asarray(spine, dtype=float)
    if points.ndim != 2 or points.shape[1] != 3:
        raise ValueError("spine must have shape (N, 3)")
    if points.shape[0] < 4:
        return 0.0
    steps = np.diff(points, axis=0)
    lengths = np.linalg.norm(steps, axis=1)
    if np.any(lengths == 0.0):
        return 0.0
    tangents = steps / lengths[:, None]
    triples = np.einsum(
        "ij,ij->i",
        np.cross(tangents[:-2], tangents[1:-1]),
        tangents[2:],
    )
    mean = float(np.mean(triples))
    if abs(mean) < _DEGENERATE:
        return 0.0
    return float(np.sign(mean))


def spin_flow_handedness(spin: np.ndarray, saddle_to_node: np.ndarray) -> float:
    """Pre-registered statistic h = sign(Ω_fil · ê_{saddle → node})."""

    spin = np.asarray(spin, dtype=float).reshape(3)
    direction = np.asarray(saddle_to_node, dtype=float).reshape(3)
    norm = float(np.linalg.norm(direction))
    spin_norm = float(np.linalg.norm(spin))
    if norm == 0.0 or spin_norm == 0.0:
        return 0.0
    projected = float(np.dot(spin, direction / norm))
    if abs(projected) <= _DEGENERATE * spin_norm:
        return 0.0
    return float(np.sign(projected))


def handedness(filament: Filament, statistic: str = "spin_flow") -> float:
    """Dispatch the geometric or the pre-registered spin–flow estimator."""

    if statistic == "spin_flow":
        if filament.spin is None or filament.saddle_to_node is None:
            raise ValueError(
                "spin_flow needs a spin and a saddle-to-node vector; "
                "DESI velocities are not bundled"
            )
        return spin_flow_handedness(filament.spin, filament.saddle_to_node)
    if statistic == "geometric":
        return geometric_handedness(filament.spine)
    raise ValueError("statistic must be 'spin_flow' or 'geometric'")


def mean_handedness(values: np.ndarray) -> float:
    """Mean of per-filament handedness. This is the survey statistic ⟨h⟩."""

    sample = np.asarray(values, dtype=float)
    if sample.size == 0:
        raise ValueError("handedness sample is empty")
    return float(np.mean(sample))


def mirror_polar(vector: np.ndarray, axis: int = 0) -> np.ndarray:
    """Mirror a polar vector through the plane perpendicular to ``axis``."""

    out = np.array(vector, dtype=float, copy=True)
    out[..., axis] *= -1.0
    return out


def mirror_pseudovector(vector: np.ndarray, axis: int = 0) -> np.ndarray:
    """Mirror an axial vector. The component along ``axis`` is unchanged."""

    out = np.array(vector, dtype=float, copy=True)
    for index in range(out.shape[-1]):
        if index != axis:
            out[..., index] *= -1.0
    return out


def parity_flip(filament: Filament, axis: int = 0) -> Filament:
    """Mirror one Cartesian axis. Handedness, a pseudoscalar, changes sign."""

    spin = None if filament.spin is None else mirror_pseudovector(filament.spin, axis)
    flow = None if filament.saddle_to_node is None else mirror_polar(filament.saddle_to_node, axis)
    return Filament(
        spine=mirror_polar(filament.spine, axis),
        spin=spin,
        saddle_to_node=flow,
        cap=filament.cap,
    )


def synthetic_filament(rng: np.random.Generator, n_points: int = 12, cap: str | None = None) -> Filament:
    """Random-walk spine and an uncorrelated spin. No net helicity is injected.

    This is not a DESI mock. It has neither the survey mask nor the DisPerSE
    skeleton of a real catalog.
    """

    steps = rng.normal(size=(n_points - 1, 3))
    spine = np.vstack([np.zeros(3), np.cumsum(steps, axis=0)])
    return Filament(
        spine=spine,
        spin=rng.normal(size=3),
        saddle_to_node=rng.normal(size=3),
        cap=cap,
    )


class MockNullHarness:
    """Null distribution of mean handedness on synthetic parity-symmetric catalogs.

    Awaiting DESI DR1 filament catalogs and mocks. ``null_distribution`` is
    the software harness for the API (estimator, parity flip, NGC/SGC split).
    It is not a survey covariance and it must not be quoted as a DESI limit.
    """

    def __init__(
        self,
        n_filaments: int = 400,
        n_realizations: int = 200,
        seed: int = 0,
        statistic: str = "spin_flow",
        n_points: int = 12,
    ) -> None:
        if n_filaments < 2 or n_realizations < 1:
            raise ValueError("need at least two filaments and one realization")
        if statistic not in ("spin_flow", "geometric"):
            raise ValueError("statistic must be 'spin_flow' or 'geometric'")
        self.n_filaments = int(n_filaments)
        self.n_realizations = int(n_realizations)
        self.seed = int(seed)
        self.statistic = statistic
        self.n_points = int(n_points)
        self._null: np.ndarray | None = None

    def synthetic_catalog(self, seed: int, parity_flip_catalog: bool = False) -> list[Filament]:
        """One synthetic catalog. Caps alternate so NGC and SGC are both present.

        The cap label is a hook for the pre-registered split. It is not a
        DESI footprint.
        """

        rng = np.random.default_rng(seed)
        catalog = []
        for index in range(self.n_filaments):
            cap = "NGC" if index % 2 == 0 else "SGC"
            filament = synthetic_filament(rng, n_points=self.n_points, cap=cap)
            if parity_flip_catalog:
                filament = parity_flip(filament)
            catalog.append(filament)
        return catalog

    def catalog_handedness(self, catalog: list[Filament]) -> np.ndarray:
        return np.array([handedness(item, self.statistic) for item in catalog], dtype=float)

    def mean_handedness(self, catalog: list[Filament]) -> float:
        return mean_handedness(self.catalog_handedness(catalog))

    def means_by_cap(self, catalog: list[Filament]) -> dict[str, float]:
        """Separate NGC and SGC means, as pre-registered."""

        means = {}
        for cap in ("NGC", "SGC"):
            subset = [item for item in catalog if item.cap == cap]
            means[cap] = mean_handedness(self.catalog_handedness(subset))
        return means

    def null_distribution(self) -> np.ndarray:
        """Mean handedness of each synthetic realization. Cached."""

        if self._null is None:
            self._null = np.array(
                [
                    self.mean_handedness(self.synthetic_catalog(seed=self.seed + index))
                    for index in range(self.n_realizations)
                ],
                dtype=float,
            )
        return self._null

    def p_value(self, observed_mean: float) -> float:
        """Two-sided harness p-value, with the +1 correction so it cannot be zero.

        This p-value is calibrated on synthetic catalogs only.
        """

        null = self.null_distribution()
        exceed = int(np.count_nonzero(np.abs(null) >= abs(observed_mean)))
        return float((exceed + 1) / (null.size + 1))

    def summary(self) -> dict:
        null = self.null_distribution()
        demo = self.synthetic_catalog(seed=self.seed)
        return {
            "status": AWAITING_CATALOGS,
            "statistic": self.statistic,
            "n_filaments": self.n_filaments,
            "n_realizations": self.n_realizations,
            "null_mean": float(null.mean()),
            "null_std": float(null.std(ddof=1)) if null.size > 1 else 0.0,
            "demo_means_by_cap": self.means_by_cap(demo),
            "note": (
                "Synthetic isotropic null for the API. Not a DESI mock, "
                "and not a measurement of filament helicity."
            ),
        }
