"""Constants and published numbers used by the background model and the checks.

Distances use kilometres, seconds, and megaparsecs. The BAO fit never needs a
separate H0: it reports the dimensionless combination H0 r_d / c.
"""

# CODATA / IAU values used throughout. Match the v3 derivation scripts.
C_KM_S = 299792.458
C_M_S = 2.99792458e8
MPC_M = 3.0856775814913673e22
HBARC_GEV_M = 1.973269804e-16
GYR_S = 3.15576e16

# Planck 2018 TT,TE,EE+lowE+lensing, used only as a scale (not fitted).
PLANCK2018_H0 = 67.4  # km/s/Mpc

# v1/v2 quoted this as a global rotation. v3 reinterprets the same rate as a
# local eddy, v/R ~ 300 km/s / 10 Mpc.
V1_OMEGA_S = 1.2e-18  # s^-1
V1_OMEGA_ERR_S = 0.3e-18

# Saadeh et al. 2016, PRL 117, 131302: (omega/H)_0 < 5.2e-11 (95%, T+P).
SAADEH2016_OMEGA_OVER_H = 5.2e-11
# Planck 2015 results XVIII temperature-only Bianchi VIIh limit, for the figure.
PLANCK2015_OMEGA_OVER_H = 7.6e-10

# DESI DR2 + CMB, arXiv:2503.14738 Table V.
DESI_DR2_CMB_OMEGA_K = (0.0023, 0.0011)

# Approximate comoving distance to last scattering (Planck 2018), Mpc.
CHI_STAR_MPC = 13870.0

# Withdrawn v1/v2 Table 1. Kept so the sampling-error check stays reproducible.
WITHDRAWN_TABLE1 = {
    "z<0.6": {"N": 3214, "S": 0.042, "sigma": 0.018, "p": 0.012},
    "0.6<z<1.2": {"N": 5258, "S": 0.068, "sigma": 0.021, "p": 0.002},
    "All": {"N": 8472, "S": 0.062, "sigma": 0.015, "p": 0.006},
}
