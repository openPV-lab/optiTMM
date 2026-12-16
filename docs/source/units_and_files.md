# Units and file formats

optiTMM uses SIMsalabim's conventions, so its files can be exchanged with [SIMsalabim](https://github.com/kostergroup/SIMsalabim) and [pySIMsalabim](https://github.com/kostergroup/pySIMsalabim) without conversion.

## SI units everywhere

| Quantity | Unit |
|---|---|
| Wavelength, thickness, position | m (write `110e-9`, not `110`) |
| Spectral irradiance | W m⁻² m⁻¹ |
| Photon flux | m⁻² s⁻¹ m⁻¹ |
| Generation rate G(x) | m⁻³ s⁻¹ |
| Current density (Jsc_max) | A m⁻² (divide by 10 for mA cm⁻²) |
| R, T, A, AVT | fractions 0–1 |
| Energies in dispersion models | eV |

**Angles are the one exception**: they are given in degrees, and the keyword always says so (`angle_deg`).

optiTMM checks units where it can. Wavelengths above 1 mm (in a run or in an nk file) and layer thicknesses above 1 cm raise an error that suggests metres, because they are almost certainly nanometres by mistake.

## Input files

All files are whitespace-separated columns with one header line naming the columns.

| File | Header | Content |
|---|---|---|
| `nk_<name>.txt` | `lambda n k` | Tabulated optical constants; n + ik with k ≥ 0 absorbing |
| Illumination, e.g. `AM15G.txt` | `lambda I` | Spectral irradiance in W m⁻² m⁻¹ |
| Photopic response, e.g. `photopic.txt` | `lambda photopic` | Eye response for AVT and LUE (same format as optimPV) |
| Measured spectrum (inversion) | e.g. `lambda T` | Fractions 0–1; percent and nm are accepted with options (see {doc}`inversion`) |

Example `nk_ITO.txt`:

```text
lambda n k
300E-9 2.2813 0.00187
301E-9 2.2772 0.018603
...
```

A material named `ITO` is looked up as `nk_ITO.txt` in the run's `materials_dir`. `Air` and `Vacuum` always mean n = 1 and need no file.

## Output files

`optitmm run` and {func}`optitmm.io.write_outputs` write:

| File | Columns | Content |
|---|---|---|
| `RTA.txt` | `lambda R T A_<layer> …` | Reflectance, transmittance and every layer's absorptance |
| `gen_profile_<subcell>.txt` | `x G_ehp` | Generation profile, x measured from the start of the subcell. Without subcells, `gen_profile.txt` covers every layer |
| `summary.txt` | `key value` | Jsc_max per layer and subcell, parasitic Jsc, current mismatch, AVT and LUE when available |
| `sweep.txt` | `thickness Jsc_<subcell> …` | When the run defines a sweep |
| `run.yaml` | | Copy of the run file, for reproducibility |
| `*.png` | | Only with `--plot` |

The generation profile has the format SIMsalabim reads as `genProfile`, so an optical simulation in optiTMM can drive a drift-diffusion simulation directly. Note that SIMsalabim measures x from the start of its own device, which is usually the first transport layer, so pick the subcell to match what SIMsalabim simulates.
