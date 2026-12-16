# Materials

Every layer, and the incident and exit media, refer to a **material**: a source of the complex refractive index n + ik as a function of wavelength, with k ≥ 0 meaning absorption. A material can be given in four ways.

| Form | Python | YAML |
|---|---|---|
| nk file by name | `"ITO"` | `ITO` |
| nk file by path | `{"file": "path/nk_ITO.txt"}` | `{file: path/nk_ITO.txt}` |
| Constant | `{"n": 1.5, "k": 0}` | `{n: 1.5, k: 0}` |
| Dispersion model | `{"model": [...]}` | `{model: [...]}` |

Any {class}`~optitmm.Material` object can also be passed directly in Python.

## Tabulated materials (nk files)

A name `X` refers to `nk_X.txt` in the run's `materials_dir` (see {doc}`units_and_files` for the format). Values are interpolated linearly in wavelength.

Asking for a wavelength outside the file's range **raises an error**, because silently extrapolating optical constants hides mistakes. To hold the end values constant instead, set `extrapolate`:

```python
import optitmm as ot

layer = ot.Layer({"name": "ITO", "extrapolate": True}, 110e-9)
```

`Air` and `Vacuum` always mean n = 1 and need no file.

```python
mat = ot.load_nk_file("data/simsalabim/nk_ITO.txt")
mat.wavelength_range            # (3e-07, 8e-07): 300-800 nm
nk = mat.nk([500e-9, 600e-9])   # complex n + ik
```

## Dispersion models

A dispersion model is a sum of terms in the dielectric function ε(E), with E = hc/λ in eV, and n + ik = √ε (the root with k ≥ 0):

```python
model = ot.DispersionModel.from_spec([
    {"term": "eps_inf", "value": 2.6},
    {"term": "tauc_lorentz", "A": 60, "E0": 3.5, "C": 1.0, "Eg": 1.6},
])
layer = ot.Layer({"model": model.params()}, 300e-9, name="absorber")
```

| Term | Parameters | Contribution | Kramers–Kronig consistent |
|---|---|---|---|
| `eps_inf` | `value` | constant ε∞ | yes |
| `cauchy` | `A`, optional `B`, `C` | n = A + B/λ² + C/λ⁴ (λ in µm), use alone | k = 0 only |
| `sellmeier` | `B`, `C` (lists) | ε += Σ Bᵢ λ²/(λ² − Cᵢ) (λ in µm); add `eps_inf` 1 | k = 0 only |
| `lorentz` | `A`, `E0`, `C` | ε += A E0²/(E0² − E² − iCE) | yes |
| `drude` | `Ep`, `Gamma` | ε += −Ep²/(E² + iΓE) | yes |
| `tauc_lorentz` | `A`, `E0`, `C`, `Eg` | Jellison–Modine ε₂ above Eg; ε₁ by KK | yes (numerical) |
| `cody_lorentz` | `A`, `E0`, `C`, `Eg`, `Ep`, optional `Et`, `Eu` | Ferlauto et al. ε₂ with an Urbach tail below Et; ε₁ by KK | yes (numerical) |
| `gaussian` | `A`, `E0`, `B` (FWHM) | antisymmetric Gaussian ε₂; ε₁ by KK | yes (numerical) |

Energies and widths are in eV. Terms defined only by ε₂ get ε₁ from an exact Kramers–Kronig transform of a piecewise-linear ε₂ on a fixed 0.005–80 eV grid ({mod}`optitmm.kk`). The transform is a precomputed matrix, so it stays differentiable. {doc}`validation` checks every oscillator against the formula of its original paper and against an independent quadrature KK transform.

Because parameters are plain numbers in a pytree, a dispersion model can be differentiated and fitted. That is what {doc}`inversion` does.

## refractiveindex.info

{mod}`optitmm.refractiveindex` reads the [refractiveindex.info database](https://refractiveindex.info) (public domain): every tabulated and formula entry type, cached locally after the first download.

<!-- no-test -->
```python
from optitmm import refractiveindex as ri

catalog = ri.load_catalog()                   # ~3500 data sets
for e in ri.search(catalog, "Si", book="Si")[:3]:
    print(e.id, e.name)
entry = ri.fetch("main/Si/Schinke")
print(entry.citation())
entry.save("nk_Si_Schinke.txt", step=1e-9, lo=250e-9, hi=1450e-9)  # SIMsalabim format
```

`data/refractiveindex/` already holds a converted starter set for solar cells (c-Si, SiNx, SiO₂, soda-lime glass, ITO, ZnO, TiO₂, MoO₃, MAPbI₃, CsPbI₃, PEDOT:PSS, P3HT:PCBM, CdTe, GaAs, Ag, Au, Al). Its `SOURCES.md` lists the references to cite for each file. See the refractiveindex.info notebook for a walk-through.

## Data shipped with optiTMM

| Folder | Source | Licence |
|---|---|---|
| `data/simsalabim` | n,k files and AM1.5G from SIMsalabim | LGPL v3; cite the sources in `Biblio_info_to_cite.txt` |
| `data/nkfinder` | NKFinder's example spectra and glass n,k | GPL v3 |
| `data/refractiveindex` | refractiveindex.info starter set | CC0; cite the sources in `SOURCES.md` |
