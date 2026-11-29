"""Command line for the derivation, the DESI DR2 baseline, and the checks.

Examples
--------
helical-vortex derive
helical-vortex fit --output output/torsion_results.json
helical-vortex figures --outdir output
helical-vortex checks --figure output/helical_vortex_checks.png
helical-vortex filaments
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from helical_vortex import __version__
from helical_vortex.bao import (
    SOURCE,
    birefringence_degrees,
    fit_lcdm,
    paper_profiles,
    profile_omega_b,
)
from helical_vortex.cosmology import constant_torsion_as_dark_energy
from helical_vortex.derivation import format_report
from helical_vortex.filaments import AWAITING_CATALOGS, MockNullHarness
from helical_vortex.magnitude import coupling_enhancement, minimal_ec
from helical_vortex.plots import plot_consistency_checks, plot_torsion_baseline
from helical_vortex.theory import run_checks


def _dump(path: Path, payload: dict) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2, default=_json_default) + "\n")


def _json_default(value):
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, np.floating):
        return float(value)
    if isinstance(value, np.integer):
        return int(value)
    raise TypeError(f"cannot serialize {type(value)!r}")


def _profiles(grid_n: int, slopes: tuple[float, ...] | None):
    if slopes is None:
        return paper_profiles(grid_n=grid_n)
    grid = np.linspace(0.0, 0.3, grid_n)
    return {m: profile_omega_b(m, grid=grid) for m in slopes}


def baseline_payload(grid_n: int = 31, slopes: tuple[float, ...] | None = None) -> tuple[dict, dict]:
    """ΛCDM point, torsion profiles, and the minimal-EC amplitude.

    Returns the JSON payload and the profile objects used to draw the figure.
    An empty ``slopes`` tuple skips the profile grid.
    """

    lcdm = fit_lcdm()
    profiles = {} if slopes == () else _profiles(grid_n, slopes)
    minimal = minimal_ec()
    payload = {
        "source": SOURCE,
        "lcdm_bao_only": lcdm.as_dict(),
        "profiles_bao_only": {str(m): profile.as_dict() for m, profile in profiles.items()},
        "minimal_einstein_cartan": minimal,
        "coupling_enhancement_for_omega_b_1e-3": coupling_enhancement(1e-3),
        "constant_torsion_cannot_replace_lambda": constant_torsion_as_dark_energy(),
        "birefringence_deg_per_unit_g": {
            "omega_b0": 0.002,
            "m": 1.0,
            "degrees": birefringence_degrees(0.002, 1.0),
        },
        "note": (
            "BAO only. Ω_m ≈ 0.2975 and χ² ≈ 10.3 (13 points) is the ΛCDM "
            "baseline. Ω_B0 < 0.23 (95%, m = 1) is a limit, not a detection. "
            "Minimal Einstein–Cartan torsion is about 1e8 below a 1e-3 density."
        ),
    }
    return payload, profiles


def _print_lcdm(payload: dict) -> None:
    lcdm = payload["lcdm_bao_only"]
    print(
        f"LCDM BAO-only: Om = {lcdm['omega_m']:.4f}, "
        f"chi2 = {lcdm['chi2']:.2f} / {lcdm['ndata']}, "
        f"H0 rd/c = {lcdm['hrd']:.5f}"
    )
    for key, profile in payload["profiles_bao_only"].items():
        upper = profile["omega_b0_95_upper"]
        upper_text = "unconstrained on the grid" if upper is None else f"{upper:.3f}"
        print(
            f"m = {key}: best Om_B0 = {profile['best_omega_b0']:.2f}, "
            f"min chi2 = {profile['min_chi2']:.2f}, "
            f"95% upper = {upper_text}, w_T = {profile['w_torsion']:+.3f}"
        )
    minimal = payload["minimal_einstein_cartan"]
    print(
        "Minimal EC (R = 10 Mpc, v = 300 km/s): "
        f"B/(H0/c) = {minimal['B_over_H0c']:.3e}, Om_B0 = {minimal['omega_b0']:.3e}"
    )
    print(
        "Enhancement over minimal EC to reach Om_B = 1e-3: "
        f"{payload['coupling_enhancement_for_omega_b_1e-3']:.3e}"
    )


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="helical-vortex",
        description=(
            "Einstein-Cartan helical-torsion cosmology (v3). "
            f"Package version {__version__}."
        ),
    )
    parser.add_argument("--version", action="version", version=f"helical-vortex {__version__}")
    sub = parser.add_subparsers(dest="command", required=True)

    sub.add_parser("derive", help="Print the symbolic EC-FRW equations")

    fit = sub.add_parser("fit", help="DESI DR2 BAO baseline (LCDM and torsion profiles)")
    fit.add_argument("--output", type=Path, default=Path("output/torsion_results.json"))
    fit.add_argument("--grid-n", type=int, default=31)
    fit.add_argument(
        "--m",
        type=float,
        nargs="*",
        default=None,
        help="Slopes to profile. Default: 1, 0.5, 0, -0.5",
    )
    fit.add_argument(
        "--no-profile",
        action="store_true",
        help="Fit LCDM only and skip the Omega_B0 profiles",
    )

    checks = sub.add_parser("checks", help="v1/v2 consistency checks (the DR1 claim is withdrawn)")
    checks.add_argument("--output-json", type=Path, default=Path("output/theory_checks.json"))
    checks.add_argument("--figure", type=Path, default=Path("output/helical_vortex_checks.png"))
    checks.add_argument("--skip-geometry", action="store_true")
    checks.add_argument("--no-figure", action="store_true")

    figures = sub.add_parser(
        "figures",
        help="Write the paper figure, the checks figure, and both JSON files",
    )
    figures.add_argument("--outdir", type=Path, default=Path("output"))
    figures.add_argument("--grid-n", type=int, default=31)

    filaments = sub.add_parser(
        "filaments",
        help="Run the synthetic mock-null harness (no DESI catalogs are bundled)",
    )
    filaments.add_argument("--n-filaments", type=int, default=400)
    filaments.add_argument("--n-mocks", type=int, default=200)
    filaments.add_argument("--seed", type=int, default=0)
    filaments.add_argument("--statistic", choices=("spin_flow", "geometric"), default="spin_flow")
    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)

    if args.command == "derive":
        print(format_report())
        return 0

    if args.command == "fit":
        slopes: tuple[float, ...] | None
        if args.no_profile:
            slopes = ()
        elif args.m:
            slopes = tuple(args.m)
        else:
            slopes = None
        payload, _profiles_used = baseline_payload(grid_n=args.grid_n, slopes=slopes)
        _dump(args.output, payload)
        _print_lcdm(payload)
        print(f"Wrote {args.output}")
        return 0

    if args.command == "checks":
        payload = run_checks(include_geometry=not args.skip_geometry)
        _dump(args.output_json, payload)
        print(payload["note"])
        scales = payload["scales"]
        print(
            f"v1 omega/H0 = {scales['omega_over_H0']:.3f}, "
            f"{scales['orders_of_magnitude_above_saadeh2016']:.1f} orders of magnitude "
            "above the Saadeh+2016 limit"
        )
        null = payload["v1_estimator_null"]
        print(f"Null skewness of the v1 estimator: {null['skew_theta_r_in_Mpc']:.3f}")
        if not args.no_figure:
            plot_consistency_checks(args.figure)
            print(f"Wrote {args.figure}")
        print(f"Wrote {args.output_json}")
        return 0

    if args.command == "figures":
        out = Path(args.outdir)
        payload, profiles = baseline_payload(grid_n=args.grid_n)
        checks = run_checks(include_geometry=True)
        _dump(out / "torsion_results.json", payload)
        _dump(out / "theory_checks.json", checks)
        plot_torsion_baseline(profiles, out / "fig_torsion_model.png")
        plot_consistency_checks(out / "helical_vortex_checks.png")
        _print_lcdm(payload)
        print(f"Wrote {out / 'fig_torsion_model.png'}")
        print(f"Wrote {out / 'helical_vortex_checks.png'}")
        print(f"Wrote {out / 'torsion_results.json'}")
        print(f"Wrote {out / 'theory_checks.json'}")
        return 0

    if args.command == "filaments":
        harness = MockNullHarness(
            n_filaments=args.n_filaments,
            n_realizations=args.n_mocks,
            seed=args.seed,
            statistic=args.statistic,
        )
        print(AWAITING_CATALOGS)
        print(json.dumps(harness.summary(), indent=2))
        return 0

    parser.error(f"unknown command {args.command}")
    return 2


if __name__ == "__main__":
    raise SystemExit(main())
