# Inversion: dispersion-model fit, then a Kramers–Kronig-consistent correction

Inversion runs in two stages: first a Kramers–Kronig-consistent dispersion model (oscillators + ε∞) is fitted together with the thicknesses; then an optional free per-wavelength correction Δk(λ) ≥ −k_model (smoothness-regularised) is added, with Δn = KK[Δk]. Because Δk is zero outside the measured range, the KK integral needs no tail extrapolation — the model supplies the tails — so the result is KK-consistent everywhere and k ≥ 0. This keeps NKFinder's strength (n follows from free-form k via KK) while removing its weakest step (Tauc extrapolation of k beyond the data).

## Considered Options

- Model only — rejected as the end point: oscillator shapes can't follow every real k spectrum (e.g. excitonic features in NFAs, perovskite band edges). It remains available as stage 1.
- NKFinder-style free k + numerical KK with extrapolated tails — rejected: results depend on the guessed tails.
