# Getting started

This page simulates a complete organic solar cell, first from Python and then from a YAML file. The n,k data are the SIMsalabim files shipped in `data/simsalabim`, and the snippets run from the repository root.

## A first device in Python

A {class}`~optitmm.Stack` is an ordered list of {class}`~optitmm.Layer` objects between an incident medium (where light comes from) and an exit medium. Thicknesses are in metres. The 1 mm glass substrate is marked incoherent, because interference averages out in it.

```python
import numpy as np
import optitmm as ot

stack = ot.Stack(
    [ot.Layer("SiO2", 1e-3, coherent=False),      # glass substrate, incoherent
     ot.Layer("ITO", 110e-9),
     ot.Layer("PEDOT", 35e-9),
     ot.Layer("P3HTPCBM_BHJ", 220e-9),             # the absorber
     ot.Layer("Ca", 7e-9),
     ot.Layer("Al", 200e-9)],
    incident="Air", exit="Air",
)
print(stack)
```

```text
Air | SiO2 (1e+06 nm, incoherent) | ITO (110 nm) | PEDOT (35 nm) | P3HTPCBM_BHJ (220 nm) | Ca (7 nm) | Al (200 nm) | Air
```

Material names refer to `nk_<name>.txt` files in `materials_dir`. A {class}`~optitmm.Run` adds the wavelengths, the illumination spectrum (`AM15G.txt` by default) and, optionally, **subcells**: named groups of layers whose absorption counts as photocurrent.

```python
run = ot.Run(stack, ot.wavelength_range(350e-9, 800e-9, 1e-9),
             materials_dir="data/simsalabim",
             subcells={"active": ["P3HTPCBM_BHJ"]})
res = run.solve()
```

The {class}`~optitmm.RunResult` holds everything as NumPy arrays in SI units:

```python
res.R, res.T                       # reflectance and transmittance, shape (W,)
res.absorptance["P3HTPCBM_BHJ"]    # absorptance of one layer, shape (W,)
res.jsc_subcells["active"] / 10    # Jsc_max in mA/cm^2 (A/m^2 / 10): 13.94
res.jsc_parasitic / 10             # photocurrent lost in the other layers: 5.00
```

Jsc_max assumes every absorbed photon in a subcell gives one collected electron (internal quantum efficiency of 1).

The generation rate is **analytic** inside every layer, so it can be evaluated anywhere without a spatial grid:

```python
x, G = res.generation_profile("active")    # x in m from the start of the subcell, G in m^-3 s^-1
G_mid = res.generation("P3HTPCBM_BHJ", np.array([110e-9]))
```

A thickness sweep is one compiled, vectorised call:

```python
d = np.linspace(50e-9, 300e-9, 101)
sweep = run.run_sweep("P3HTPCBM_BHJ", d)
best = d[np.argmax(sweep.jsc_subcells["active"])]
```

## The same device from YAML

Every run can also be described in a YAML file. `examples/opv_p3ht.yaml` is this device:

```yaml
materials_dir: ../data/simsalabim     # relative to the YAML file
stack:
  incident: Air
  layers:
    - {material: SiO2, thickness: 1.0e-3, coherent: false}
    - {material: ITO, thickness: 110e-9}
    - {material: PEDOT, thickness: 35e-9}
    - {material: P3HTPCBM_BHJ, thickness: 220e-9}
    - {material: Ca, thickness: 7e-9}
    - {material: Al, thickness: 200e-9}
  exit: Air
wavelengths: {start: 350e-9, stop: 800e-9, step: 1e-9}
illumination: AM15G
subcells: {active: [P3HTPCBM_BHJ]}
sweep: {layer: P3HTPCBM_BHJ, start: 50e-9, stop: 300e-9, num: 51}
```

Run it from the command line:

```bash
optitmm run examples/opv_p3ht.yaml --plot
```

The command writes the reflectance, transmittance and per-layer absorptance, the generation profile of each subcell, a summary of the currents, the sweep, and with `--plot` PNG plots. {doc}`yaml_and_cli` lists every key and output file. `ot.load_run("examples/opv_p3ht.yaml")` builds the same {class}`~optitmm.Run` in Python.

## Where next

- {doc}`forward_simulation`: angles, polarization, back illumination, coherence, field and absorption profiles, gradients.
- {doc}`materials`: nk files, dispersion models and refractiveindex.info.
- {doc}`inversion`: recovering n,k and thicknesses from measured R and T.
- The example notebooks, starting with the Stanford-style OPV calculation.
