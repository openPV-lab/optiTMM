# Forward simulation

A forward simulation computes how a known stack reflects, transmits and absorbs light. This page goes through the options of {class}`~optitmm.Stack`, {class}`~optitmm.Run` and {class}`~optitmm.RunResult`. The snippets run from the repository root and build on this stack:

```python
import numpy as np
import optitmm as ot

stack = ot.Stack([ot.Layer("glass", 1.1e-3, coherent=False), ot.Layer("ITO", 110e-9),
                  ot.Layer("PTAA", 20e-9), ot.Layer("MAPI", 500e-9), ot.Layer("C60_1", 30e-9),
                  ot.Layer("BCP", 8e-9), ot.Layer("Ag", 100e-9)])
wl = ot.wavelength_range(350e-9, 800e-9, 2e-9)
run = ot.Run(stack, wl, materials_dir="data/simsalabim", subcells={"perovskite": ["MAPI"]})
res = run.solve()
```

## Stacks and layers

- **Layer names** default to the material name. Repeated materials get a suffix (`ITO`, `ITO_2`), or you can set `name=`. Names are how subcells, results and sweeps refer to layers.
- **Incident and exit media** default to `Air`. They are semi-infinite. The medium light comes from must be non-absorbing.
- `stack.reversed()` gives the same stack seen from the other side.

### Coherent and incoherent layers

Light reflected inside a **coherent** layer interferes; optiTMM tracks field amplitudes and phases through it. Inside an **incoherent** layer the phase is effectively random (thickness variation across the light spot, or a layer much thicker than the coherence length), so only intensities are tracked. Mark glass substrates and Si wafers incoherent (`coherent=False`). Leave thin films coherent.

Incoherent layers can sit anywhere in the stack, for example a wafer between two thin-film stacks.

```{important}
Layers thinner than 1 µm are **always solved coherently**, even when marked incoherent, and optiTMM warns when it does this. The incoherent treatment can give non-physical results (R < 0, A < 0) for thin absorbing layers, and a sub-micron layer is not incoherent under sunlight anyway. See {doc}`validation`.
```

## Run options

| Option | Default | Meaning |
|---|---|---|
| `wavelengths` | 300–1000 nm, 1 nm | vacuum wavelengths in m; `ot.wavelength_range(start, stop, step)` builds a grid |
| `materials_dir` | `.` | where `nk_<name>.txt` and spectra are found |
| `illumination` | `"AM15G"` | a `lambda I` file name or path, a {class}`~optitmm.Spectrum`, or `None` for optics only |
| `angle_deg` | 0 | angle of incidence in the incident medium, in degrees, 0 ≤ θ < 90 |
| `polarization` | `"unpolarized"` | `"s"`, `"p"` or `"unpolarized"` (the mean of s and p) |
| `illumination_side` | `"front"` | `"back"` lights the stack from the exit medium |
| `subcells` | none | `{name: [layer, …]}`: contiguous layers whose absorption is photocurrent |
| `photopic` | none | a `lambda photopic` file; enables AVT and LUE |
| `points_per_layer`, `profile_step` | 100, none | the grid used for profile outputs (the profiles themselves are analytic) |

**Back illumination** solves the reversed stack and maps everything back, so all outputs stay in the original front-to-back order and positions. Bifacial cells or semi-transparent cells lit from the rear are simulated this way:

```python
rear = ot.Run(stack, wl, materials_dir="data/simsalabim", illumination_side="back",
              illumination=None, angle_deg=30, polarization="s").solve()
```

## Results

{class}`~optitmm.RunResult` returns NumPy arrays and floats in SI units:

| Attribute | Shape | Content |
|---|---|---|
| `R`, `T` | (W,) | reflectance and transmittance |
| `A` | (L, W) | absorptance of every layer, in stack order |
| `absorptance` | dict | `{layer: (W,)}` |
| `subcell_absorptance()` | dict | `{subcell: (W,)}` |
| `parasitic_absorptance` | (W,) | absorptance outside all subcells |
| `photon_flux` | (W,) | incident photon flux, m⁻² s⁻¹ m⁻¹ |
| `jsc_layers`, `jsc_subcells` | dict | Jsc_max in A m⁻², assuming one collected carrier per absorbed photon |
| `jsc_parasitic` | float | current lost to parasitic absorption |
| `current_mismatch` | float | max − min subcell Jsc_max (≥ 2 subcells) |
| `avt`, `lue` | float | average visible transmittance and light-utilisation efficiency (needs `photopic`) |

R + T + ΣA = 1 at every wavelength. AVT = ∫ I V T dλ / ∫ I V dλ with V the photopic response, and LUE = Jsc_max (summed over subcells) × AVT, as in optimPV.

### Profiles inside layers

The absorption in every layer has the closed form

$$A(x) = c_f\, e^{-\alpha x} + c_b\, e^{-\alpha (d - x)} + \mathrm{Re}\left(c_x\, e^{i q x}\right),$$

so profiles are exact at any position and need no spatial grid:

```python
x = np.linspace(0, 500e-9, 6)                  # positions inside MAPI, from its front
res.absorption_profile("MAPI", x)              # (6, W): absorbed power per length, 1/m
res.field_intensity("MAPI", x)                 # (6, W): |E|^2 / |E_incident|^2
res.generation("MAPI", x)                      # (6,): G in m^-3 s^-1
x_all, E2 = res.field_profile()                # |E|^2 through the whole stack, on the output grid
x_cell, G = res.generation_profile("perovskite")
```

Integrating G(x) over a subcell gives exactly `jsc_subcells / q`. In incoherent layers the profile is Beer–Lambert for the forward and backward beams.

## Sweeps

{meth}`~optitmm.Run.run_sweep` varies one layer's thickness in a single compiled, vectorised call and returns a {class}`~optitmm.SweepResult` with `R`, `T`, `A` and Jsc arrays that have the sweep axis first:

```python
d = np.linspace(200e-9, 800e-9, 61)
sweep = run.run_sweep("MAPI", d)
sweep.jsc_subcells["perovskite"]      # (61,) A/m^2
```

For other single changes, `run.solve(thicknesses=[...])` overrides all thicknesses at once.

## JAX: gradients, batching and precision

The optical core, {func}`optitmm.solve_arrays`, is a pure JAX function of arrays. It can be differentiated with respect to thicknesses, n, k and angle, and batched with `jax.vmap`. {meth}`~optitmm.Run.arrays` gives the inputs for a run:

```python
import jax
import jax.numpy as jnp
from optitmm.constants import Q
from optitmm.run import trapezoid_weights

n, d, n_in, n_out, wl_ = run.arrays()
weights = res.photon_flux * trapezoid_weights(wl)
i = stack.index("MAPI")

def jsc(d_mapi):
    r = ot.solve_arrays(n, d.at[i].set(d_mapi), n_in, n_out, wl_, 0.0, stack.incoherent, "unpolarized")
    return Q * jnp.sum(r.A[i] * weights)

jsc(500e-9), jax.grad(jsc)(500e-9)            # A/m^2 and A/m^2 per m
```

`solve_arrays` takes the coherence flags exactly as given. The 1 µm rule is applied by `Stack.incoherent`, as above.

Importing optiTMM switches JAX to 64-bit floats. `ot.use_float32()` trades precision (about 1e-4 in R, T and A) for speed on GPUs, and `ot.use_float64()` switches back.

## Notes on the physics

- The incident medium must not absorb: R and T have no unique meaning otherwise, and {class}`~optitmm.Run` raises an error.
- Beyond the critical angle the exit medium carries no power: T = 0 and everything not absorbed is reflected. An incoherent layer cannot transmit by tunnelling either.
- Gain media (k < 0) are not supported.

{doc}`theory` describes the equations and {doc}`validation` the tests behind them.
