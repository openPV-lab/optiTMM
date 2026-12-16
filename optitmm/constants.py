"""Physical constants (exact SI 2019 values).

Defines the elementary charge ``Q`` (C), the Planck constant ``H`` (J s), the
speed of light ``C`` (m/s) and ``HC_EV_M = H * C / Q`` (eV m), which converts a
vacuum wavelength in m into a photon energy in eV: E[eV] = HC_EV_M / lambda[m].
"""

Q = 1.602176634e-19  # elementary charge, C
H = 6.62607015e-34  # Planck constant, J s
C = 299792458.0  # speed of light, m / s
HC_EV_M = H * C / Q  # eV m: E[eV] = HC_EV_M / lambda[m]
