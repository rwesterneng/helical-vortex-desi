#!/usr/bin/env python3
"""DESI DR2 BAO baseline named in paper/helical_torsion_v3.tex.

Writes output/fig_torsion_model.png, output/helical_vortex_checks.png, and the
JSON summaries. Equivalent to ``helical-vortex figures --outdir output``.
"""

from helical_vortex.cli import main

if __name__ == "__main__":
    raise SystemExit(main(["figures", "--outdir", "output"]))
