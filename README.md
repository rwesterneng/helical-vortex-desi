# Helical vortex cosmology

Einstein–Cartan background in which **axial torsion is sourced by helical vortex motion of matter**. This repository accompanies the v3 draft in [`paper/helical_torsion_v3.tex`](paper/helical_torsion_v3.tex) (PDF alongside it).

**E. Rudy Westerneng** · rwesterneng@gmail.com  
**Cite:** Zenodo concept DOI [10.5281/zenodo.17501443](https://doi.org/10.5281/zenodo.17501443)

v3 replaces an earlier README that advertised a 6.2% DESI DR1 detection and an analysis pipeline (`src/`, `environment.yml`, `python -m src.helicity_analysis`) that were not in the repository. Those commands are gone. The code below is what actually runs.

## Caveats

Three facts bound the hypothesis. They are computed by this package, not assumed away.

- **Minimal Einstein–Cartan torsion is about 10⁸ below a DESI-scale signal.** For an eddy with \(R = 10\,\mathrm{Mpc}\) and \(v = 300\,\mathrm{km\,s^{-1}}\), \(B/(H_0/c) \approx 3.5\times 10^{-10}\) and \(\Omega_{B0} \approx 3\times 10^{-20}\). Reaching \(\Omega_B \sim 10^{-3}\) needs a coupling \(\gtrsim 10^{8}\) times Newton’s constant, or propagating torsion (Poincaré gauge theory). Laboratory torsion bounds sit far above \(H_0/c\) and do not constrain this.
- **Axial torsion cannot replace \(\Lambda\).** Free evolution (\(B \propto a^{-1}\)) has \(w_T = -1/3\) and does not accelerate the expansion. A constant \(B\) large enough to mimic \(\Omega_\Lambda \approx 0.7\) forces the true matter density negative.
- **The 6.2% DESI DR1 filament alignment claimed in v1 and v2 is withdrawn.** With \(r\) in Mpc the published estimator reduces to the skewness of \(n(z)\) (a null draw gives about \(-0.38\)). The quoted errors are smaller than the Gaussian sampling error \(\sqrt{6/N}\). The analysis code was not released. Archived drafts are in [`paper/archive/`](paper/archive/).

The DESI DR2 exercise in this repository is a **BAO-only baseline**, not a detection and not the filament test.

## Hypothesis

Coarse-graining the spin current of vortical eddies in Einstein–Cartan gravity sources only the axial, parity-odd torsion mode \(B\), proportional to the mean kinetic helicity \(\langle \mathbf{v}\cdot(\nabla\times\mathbf{v})\rangle\). On a flat FLRW background with that torsion (vector mode set to zero, dust):

\[
H^2 = \frac{\kappa\rho_m}{3} + \frac{\Lambda}{3} + \frac{B^2}{4}, \qquad
\frac{\ddot a}{a} = -\frac{\kappa\rho_m}{6} + \frac{\Lambda}{3}.
\]

The ansatz \(B = B_0 a^{-m}\) gives \(\Omega_B(a) = \Omega_{B0}\, a^{-2m}\) with \(\Omega_{B0} = B_0^2/(4H_0^2)\), and an exchange with matter unless \(m = 1\). Spatial sections stay flat, so \(D_M = \chi\). An \(a^{-2}\) piece therefore moves \(H(z)\) the way an apparent \(\Omega_k \ge 0\) would, without the \(\sinh\) distortion of \(D_M\).

There is no preferred axis and no global rotation. The rate \(\omega \simeq 1.2\times 10^{-18}\,\mathrm{s^{-1}}\) quoted in v1 is the local eddy rate \(v/R\), not a cosmic vorticity. Read as a global rotation it is about ten orders of magnitude above the Saadeh et al. (2016) CMB limit.

## Install

Python 3.10 or newer.

```bash
git clone https://github.com/rwesterneng/helical-vortex-desi.git
cd helical-vortex-desi
python -m venv .venv
source .venv/bin/activate
pip install -e ".[dev]"
pytest
```

The same dependencies are listed in `environment.yml` (conda-forge). From the repository root:

```bash
conda env create -f environment.yml
conda activate helical-vortex
```

## Reproduce

```bash
helical-vortex derive
helical-vortex figures --outdir output
helical-vortex filaments --n-filaments 400 --n-mocks 200
```

`figures` writes:

| File | Contents |
| --- | --- |
| `output/fig_torsion_model.png` | v3 figure: BAO \(\Delta\chi^2\), distance ratio, minimal-EC amplitude |
| `output/helical_vortex_checks.png` | Why the v1/v2 global-rotation and skewness claims do not stand |
| `output/torsion_results.json` | ΛCDM point, \(\Omega_{B0}\) profiles, minimal-EC amplitude |
| `output/theory_checks.json` | Sampling-error and null-estimator checks |

The same products come from the script names used in the paper:

```bash
python scripts/derive_ec_frw.py
python scripts/torsion_model.py
```

Individual steps, if you do not want both figures:

```bash
helical-vortex fit --output output/torsion_results.json
helical-vortex checks --output-json output/theory_checks.json --figure output/helical_vortex_checks.png
```

`paper/fig_torsion_model.png` is the figure shipped with the v3 draft. `helical-vortex figures` writes a fresh copy under `output/`.

### Numbers the baseline should print

| Quantity | Value |
| --- | --- |
| Flat ΛCDM, BAO only | \(\Omega_m = 0.2975\), \(\chi^2 = 10.3\) for 13 points, \(H_0 r_d/c \approx 0.03387\) |
| Free torsion, \(m = 1\) | \(\Omega_{B0} < 0.23\) (95%, profiled, BAO only) |
| \(m \le 0.5\) | No 95% upper edge inside \(\Omega_{B0} \le 0.3\); \(m = 0\) is degenerate with \(\Lambda\) |
| Minimal EC, \(R=10\,\mathrm{Mpc}\), \(v=300\,\mathrm{km\,s^{-1}}\) | \(B/(H_0/c) \approx 3.5\times 10^{-10}\), \(\Omega_{B0} \approx 3\times 10^{-20}\) |
| Isotropic birefringence | \(\beta \approx 8^\circ\, g\) at \(\Omega_{B0} = 0.002\), \(m = 1\) |

\(H_0 = 67.4\,\mathrm{km\,s^{-1}\,Mpc^{-1}}\) (Planck 2018) is only a ruler for megaparsec distances and the minimal-EC estimate. The BAO fit reports \(H_0 r_d/c\) and does not separate \(H_0\) from \(r_d\).

### Library

```python
from helical_vortex import TorsionCosmology, lcdm

model = TorsionCosmology(omega_m0=0.30, omega_b0=0.02, m=1.0, h0=67.4)
model.hubble(0.5)                  # H(z) in km/s/Mpc
model.comoving_distance(0.5)       # chi = D_M in Mpc (flat)
model.angular_diameter_distance(0.5)
model.hubble_distance(0.5)         # D_H = c/H(z)
model.dm_over_rd(0.5, rd_mpc=147)  # D_M/r_d, and dh_over_rd, dv_over_rd

assert lcdm(0.3).hubble(1.0) == TorsionCosmology(0.3, omega_b0=0.0, m=2.0).hubble(1.0)
```

Symbolic reduction: `python -m helical_vortex.derivation`, or `from helical_vortex.derivation import derive`.

## Layout

```
src/helical_vortex/
  cosmology.py      H(z), D_M, D_A, D_H, D_L, D_V, D/r_d
  derivation.py     symbolic EC–FRW equations
  bao.py            DESI DR2 BAO fit and the Omega_B0 profile
  magnitude.py      minimal-EC amplitude
  theory.py         v1/v2 consistency checks
  filaments.py      handedness estimator and synthetic null harness
  preregistration.py
  data/             DESI DR2 BAO mean and covariance
paper/              v3 LaTeX, PDF, figure; archive/v1 and archive/v2
scripts/            derive_ec_frw.py, torsion_model.py
```

## Pre-registered tests

The filament measurement has **not** been run. `helical-vortex filaments` exercises the API on synthetic catalogs and says so in the output. Real DESI DR1 filament catalogs and AbacusSummit/EZmock mocks are not bundled and are not downloaded.

The statistic, once those catalogs exist, is

\[
h = \mathrm{sign}\,\big(\boldsymbol{\Omega}_{\mathrm{fil}}\cdot \hat{\mathbf{e}}_{\mathrm{saddle}\to\mathrm{node}}\big),
\]

the sign of the filament spin (line-of-sight velocity difference across the spine) dotted into the saddle-to-node direction. The survey number is the mean of \(h\). The null is at least 1000 public DESI mocks with the same footprint, \(n(z)\), and pipeline, plus a mirror flip, with NGC and SGC reported separately. `MockNullHarness` in `filaments.py` is the hook for that null. Its present catalogs are isotropic random walks, not survey mocks.

| Test | Prediction | Falsified if |
| --- | --- | --- |
| Filament handedness | Nonzero isotropic monopole if the mean kinetic helicity is nonzero; sign stable in redshift | Mean consistent with parity-symmetric mocks, or a dipole without a monopole |
| Parity-odd 4PCF | Nonzero only if that helicity is nonzero | DR2 null at the amplitude implied by the filament mean (DR1 LRGs are already consistent with zero) |
| Apparent curvature | \(\Omega_k^{\mathrm{app}} = \Omega_{B0} \ge 0\), with flat \(D_M\) | Apparent \(\Omega_k < 0\) at \(>3\sigma\), or an \(H(z)\) excess that comes with curved \(D_M\) |
| \(w(z)\) | \(w_T = -1 + 2m/3\); a late helicity peak crosses \(w = -1\) | \(w < -1\) today with no late growth of helicity |
| Cosmic birefringence | Isotropic \(\beta \approx 8^\circ g\) at \(\Omega_{B0}=0.002\), \(m=1\); no dipole | A birefringence dipole, or \(\beta = 0\) at nonzero \(g\) |
| Galaxy handedness | Spin monopole with the same sign as \(\langle h\rangle\) | Mirror-debiased amplitude below 1% (95%) while \(\langle h\rangle \ne 0\) |
| Global rotation | None | Already excluded if read as cosmic vorticity; v3 does not predict one |

Decisive filament and 4PCF data are DESI DR2 spectra (expected public in 2027) and later releases. The BAO row already has a public baseline: \(\Omega_{B0} < 0.23\) (95%, \(m=1\), BAO only). Adding the CMB acoustic scale will tighten that to the \(10^{-3}\) level typical of curvature, still \(\sim 10^{8}\) above minimal Einstein–Cartan.

Branes at 120 Mpc are not part of this hypothesis.

## Data

The BAO vector is the public Gaussian combination of all DESI DR2 tracers (arXiv:2503.14738), file-for-file the `desi_gaussian_bao_ALL_GCcomb` mean and covariance from [CobayaSampler/bao_data](https://github.com/CobayaSampler/bao_data) (`desi_bao_dr2/`). Attribution and the column definitions are in [`src/helical_vortex/data/README.md`](src/helical_vortex/data/README.md).

## Citation

Concept DOI, all versions: [10.5281/zenodo.17501443](https://doi.org/10.5281/zenodo.17501443).

- v1, 2025-11-01: [10.5281/zenodo.17501444](https://doi.org/10.5281/zenodo.17501444)
- v2, 2025-11-02: [10.5281/zenodo.17508469](https://doi.org/10.5281/zenodo.17508469)
- v3: this repository (`paper/helical_torsion_v3.tex`). It supersedes v1 and v2.

Machine-readable citation: [`CITATION.cff`](CITATION.cff).

## License

- Code (everything outside `paper/`): MIT, see [`LICENSE`](LICENSE).
- Paper, including the archived drafts and `paper/fig_torsion_model.png`: CC BY 4.0, see [`paper/LICENSE`](paper/LICENSE).
