"""Einstein–Cartan cosmology with axial torsion sourced by helical motion.

The background is flat FLRW plus an axial torsion mode B ∝ a^{-m}. Setting the
torsion density to zero recovers flat ΛCDM. See the v3 note in ``paper/``.
"""

from helical_vortex.cosmology import TorsionCosmology, lcdm, w_torsion

__version__ = "3.0.0"

__all__ = ["TorsionCosmology", "lcdm", "w_torsion", "__version__"]
