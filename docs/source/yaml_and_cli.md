# YAML run files and the command line

Everything a {class}`~optitmm.Run` takes can also be written in a YAML run file. The same
file drives the command line and {func}`optitmm.load_run`, so a calculation set up in a
notebook can be handed to a script, a cluster job or a colleague without code.

## A complete run file

```yaml
# examples/opv_p3ht.yaml
materials_dir: ../data/simsalabim        # relative to this file
stack:
  incident: Air
  layers:
    - {material: SiO2, thickness: 1.0e-3, coherent: false}   # 1 mm glass substrate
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
output: {points_per_layer: 100}
```

All values are in SI units (m, degrees for the angle). YAML reads `1e-9` as a string,
so optiTMM converts every number itself; write `110e-9` or `1.1e-7`, whichever you prefer.

## Keys

Only `stack` is required. Unknown keys are an error (a typo such as `angle` instead of
`angle_deg` is caught instead of silently ignored).

| Key | Default | Meaning |
|---|---|---|
| `materials_dir` | the run file's directory | Folder with the `nk_<name>.txt` files and spectra, relative to the run file |
| `stack.incident` | `Air` | Incident medium (non-absorbing) |
| `stack.layers` | required | List of layers, front to back |
| `stack.exit` | `Air` | Exit medium |
| `wavelengths` | 300–1000 nm, 1 nm | `{start, stop, step}` or an explicit list, in m |
| `illumination` | `AM15G` | `<materials_dir>/<name>.txt` or a path to a `lambda I` file; `null` for optics only |
| `illumination_side` | `front` | `front` or `back` (light enters from the exit medium) |
| `angle_deg` | `0` | Angle of incidence in the incident medium |
| `polarization` | `unpolarized` | `s`, `p` or `unpolarized` |
| `photopic` | none | `lambda photopic` file; enables AVT and LUE |
| `subcells` | none | `{name: [layer, ...]}`: layers whose generation counts as one subcell |
| `sweep` | none | `{layer, start, stop, num}` or `{layer, values: [...]}` |
| `output` | `{points_per_layer: 100}` | Profile grid: `points_per_layer` or a fixed `step` in m |

Each entry of `stack.layers` has:

| Key | Default | Meaning |
|---|---|---|
| `material` | required | A material name (`nk_<name>.txt`), a constant (`{n: 1.5, k: 0}`) or a dispersion model (`{model: [...]}`) |
| `thickness` | required | In m |
| `coherent` | `true` | `false` marks a thick layer (substrate, wafer) as incoherent; ignored below 1 µm, see {doc}`forward_simulation` |
| `name` | the material name | Label used in outputs and in `subcells` / `sweep`; needed when a material appears twice |

A dispersion-model material uses the terms listed in {doc}`materials`:

```yaml
- material:
    model:
      - {term: eps_inf, value: 2.5}
      - {term: tauc_lorentz, A: 50, E0: 1.9, C: 0.3, Eg: 1.4}
  thickness: 100e-9
  name: absorber
```

## Loading a run file from Python

```python
import optitmm as ot

run = ot.load_run("examples/opv_p3ht.yaml")
result = run.solve()
print(f"{result.jsc_subcells['active'] * 0.1:.2f} mA/cm2")
```

{func}`~optitmm.run_from_dict` does the same from a dictionary, e.g. one built in a script.

## Command line

Installing optiTMM adds an `optitmm` command:

```bash
optitmm run examples/opv_p3ht.yaml --plot
```

```text
Jsc_max active: 13.940 mA/cm^2
Wrote 8 files to examples/opv_p3ht
```

| Option | Meaning |
|---|---|
| `--out DIR` | Output folder (default: the run file's name without `.yaml`, next to it) |
| `--plot` | Also write PNG plots of R/T/A and G(x) |

The exit code is 0 on success and 2 for an invalid run file, a missing material or a
wavelength outside a material's data range; the message names the problem.

## Output files

| File | Content |
|---|---|
| `RTA.txt` | `lambda R T A_<layer>...` |
| `gen_profile_<subcell>.txt` | `x G_ehp`, x measured from the start of the subcell (`gen_profile.txt` over all layers without subcells) |
| `summary.txt` | Jsc_max per layer and subcell, parasitic Jsc, current mismatch, AVT and LUE when available |
| `sweep.txt` | `thickness Jsc_<subcell>...` when a sweep is defined |
| `run.yaml` | Copy of the run file, for reproducibility |
| `*.png` | Only with `--plot` |

The format of each file is detailed in {doc}`units_and_files`.

```{note}
An `optitmm invert` command, driving an {doc}`inversion <inversion>` from a YAML file, is
planned. For now inversions are set up in Python.
```
