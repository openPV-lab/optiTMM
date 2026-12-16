# SI units everywhere, SIMsalabim file formats

All quantities — wavelengths, thicknesses, positions, generation rates, current densities — are in SI units (m, m⁻³ s⁻¹, A m⁻²) in YAML run files, the Python API and outputs, and nk files, spectra and generation profiles use SIMsalabim's formats (`lambda n k`, `lambda I`, `x G_ehp`, wavelength in metres). We deliberately depart from the nm / cm⁻³ convention of most optics codes (Stanford TMM, Byrnes' tmm) so that SIMsalabim's material library is usable as-is and generation profiles computed here feed straight into SIMsalabim's drift-diffusion simulations without conversion.

## Considered Options

- nm in inputs with SI nk files converted on load — rejected: two conventions to remember, and conversion errors at the drift-diffusion boundary.
- SI internally with unit-tagged YAML values (`110 nm`) — rejected for now; can be added later without changing internals.
