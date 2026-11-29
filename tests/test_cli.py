"""The commands advertised in the README run."""

import json
from pathlib import Path

import numpy as np
import pytest

from helical_vortex.bao import OmegaBProfile
from helical_vortex.cli import main
from helical_vortex.cosmology import w_torsion
from helical_vortex.plots import plot_consistency_checks, plot_torsion_baseline


def test_help_exits_cleanly():
    with pytest.raises(SystemExit) as caught:
        main(["--help"])
    assert caught.value.code == 0


def test_derive_prints_the_friedmann_term(capsys):
    assert main(["derive"]) == 0
    out = capsys.readouterr().out
    assert "G_00" in out
    assert "B(t)**2" in out
    assert "antisymmetric part of G vanishes: True" in out


def test_fit_lcdm_writes_the_paper_baseline(tmp_path, capsys):
    target = tmp_path / "torsion_results.json"
    assert main(["fit", "--no-profile", "--output", str(target)]) == 0
    payload = json.loads(target.read_text())
    assert payload["lcdm_bao_only"]["ndata"] == 13
    assert payload["lcdm_bao_only"]["omega_m"] == pytest.approx(0.2975, abs=5e-4)
    assert payload["lcdm_bao_only"]["chi2"] == pytest.approx(10.3, abs=0.05)
    assert payload["profiles_bao_only"] == {}
    assert "1e8" in capsys.readouterr().out or payload["coupling_enhancement_for_omega_b_1e-3"] > 1e8


def test_filaments_command_states_that_catalogs_are_absent(capsys):
    assert main(["filaments", "--n-filaments", "20", "--n-mocks", "5", "--seed", "2"]) == 0
    out = capsys.readouterr().out
    assert "Awaiting DESI DR1" in out
    assert "Not a DESI mock" in out


def test_figures_are_written(tmp_path):
    grid = np.linspace(0.0, 0.3, 5)
    profile = OmegaBProfile(
        m=1.0,
        grid=grid,
        chi2=grid**2,
        best_omega_b0=0.0,
        min_chi2=0.0,
        omega_b0_95_upper=0.2,
        w=w_torsion(1.0),
    )
    figure = plot_torsion_baseline({1.0: profile}, tmp_path / "fig_torsion_model.png")
    checks = plot_consistency_checks(tmp_path / "helical_vortex_checks.png")
    assert figure.stat().st_size > 10_000
    assert checks.stat().st_size > 10_000
    assert figure.read_bytes().startswith(b"\x89PNG")


def test_layout_matches_the_readme():
    root = Path(__file__).resolve().parents[1]
    readme = (root / "README.md").read_text()
    assert "10.5281/zenodo.17501443" in readme
    assert "withdrawn" in readme.lower()
    assert "0.2975" in readme
    assert 'pip install -e ".[dev]"' in readme
    assert "helical-vortex figures" in readme
    for relative in (
        "paper/helical_torsion_v3.tex",
        "paper/helical_torsion_v3.pdf",
        "paper/fig_torsion_model.png",
        "paper/archive/v1/vortex",
        "paper/archive/v2/Rwesterneng_VORTEX.pdf",
        "paper/LICENSE",
        "LICENSE",
        "CITATION.cff",
        "environment.yml",
        "pyproject.toml",
        ".github/workflows/tests.yml",
        "src/helical_vortex/__init__.py",
        "scripts/derive_ec_frw.py",
        "scripts/torsion_model.py",
    ):
        assert (root / relative).is_file(), relative
