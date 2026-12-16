# optiTMM

optiTMM is a JAX transfer-matrix optics code for thin-film solar cells (OPV, perovskite, Si and tandems): it predicts how light is reflected, transmitted and absorbed in a layer stack, and recovers optical constants from measured spectra.

## Language

**Forward solve**:
Computing the optical response (reflectance, transmittance, absorption and generation) of a known stack.
_Avoid_: simulation, run, model

**Inversion**:
Recovering a material's optical constants — the primary goal — and, optionally, film thicknesses from measured reflectance/transmittance spectra by repeatedly running the forward solve. Thicknesses may instead be fixed from an independent measurement (e.g. profilometry).
_Avoid_: NK finding, fitting, extraction

### Stack

**Stack**:
The ordered sequence of layers light passes through, bounded by an incident medium and an exit medium.
_Avoid_: device, structure, multilayer

**Layer**:
One film in a stack: a material, a thickness, and whether it is treated coherently.
_Avoid_: film, slab

**Incident medium**:
The semi-infinite, non-absorbing medium light arrives from (usually air).
_Avoid_: ambient, superstrate, layer 0

**Exit medium**:
The semi-infinite medium behind the last layer, into which transmitted light leaves.
_Avoid_: substrate, back medium

**Material**:
A named source of optical constants (complex refractive index n + ik versus wavelength) that layers refer to; either tabulated or a dispersion model.
_Avoid_: nk file, index

**Tabulated material**:
A material whose n, k are measured values at discrete wavelengths, read from an nk file and interpolated; undefined outside its wavelength range.
_Avoid_: data material, file material

**Dispersion model**:
A material whose n, k come from a parametric formula (e.g. Cauchy, Tauc–Lorentz, Drude); its parameters are what inversion fits.
_Avoid_: oscillator, fit model, parametric material

**Coherent layer**:
A layer thin enough that light reflected within it interferes; it is described by field amplitudes and phase.
_Avoid_: thin layer

**Incoherent layer**:
A layer thick enough (e.g. glass, a Si wafer) that interference averages out; only intensities are tracked through it. Layers thinner than 1 µm are always solved coherently, even when marked incoherent (the intensity treatment can turn non-physical for thin absorbing layers).
_Avoid_: thick layer, substrate

**Coherent group**:
A maximal run of adjacent coherent layers between two incoherent layers or media, solved together as one interference stack.
_Avoid_: coherent block, sub-stack

### Optical response

**Layer absorptance**:
The fraction of incident photons at a given wavelength absorbed in one layer, integrated over its thickness.
_Avoid_: absorption, A

**Absorption profile**:
The absorbed power density versus depth inside a layer at one wavelength, normalised to the incident power.
_Avoid_: field profile, |E|² profile

**Generation rate**:
Photons absorbed per unit volume per second at a depth, summed over the illumination spectrum; G(x), assuming one electron-hole pair per absorbed photon.
_Avoid_: exciton generation, Q

**Illumination**:
The incident photon spectrum (e.g. AM1.5G) that weights absorption into generation and current.
_Avoid_: light source, sun, spectrum

**Jsc_max**:
The short-circuit current density a layer would deliver if every photon it absorbs were collected (IQE = 100%).
_Avoid_: Jsc, current, photocurrent

**Subcell**:
A named group of one or more layers whose absorbed photons count toward one junction's current; a tandem has several.
_Avoid_: active layer, junction, absorber

**Parasitic absorption**:
Absorption in any layer that belongs to no subcell.
_Avoid_: loss, dead absorption

**AVT**:
Average visible transmittance: the stack's transmittance weighted by the illumination and the photopic (eye) response; the figure of merit for semitransparent cells.
_Avoid_: transparency, visible T

**LUE**:
Light utilisation efficiency: the product of a cell's efficiency (here approximated by Jsc_max) and its AVT.
_Avoid_: —

**Sweep**:
A batch of forward solves of the same stack structure, varying one layer's thickness (or another numeric parameter) over a set of values.
_Avoid_: scan, vary-thickness, parameter study

### Inversion

**Inversion problem**:
The complete specification of an inversion: the unknown material's dispersion model, the samples and their measured spectra, which parameters are free (with bounds), and the loss.
_Avoid_: fit setup, NK problem

**Sample**:
One physical specimen that was measured: a stack containing the unknown material, with its own (possibly unknown) layer thicknesses.
_Avoid_: film, device, specimen

**Measured spectrum**:
One reflectance or transmittance spectrum of one sample, at a given angle and polarization.
_Avoid_: data, curve, experiment

**Model fit**:
The first inversion stage: fitting a dispersion model's parameters (and sample thicknesses) to the measured spectra.
_Avoid_: rough fit, stage 1

**KK refinement**:
The optional second inversion stage: a free per-wavelength correction to k on top of the model fit, with the matching correction to n obtained by Kramers–Kronig, so the result stays physically consistent.
_Avoid_: point-by-point fit, fine fit, stage 2

**Transparent range**:
The wavelength range where the unknown material's k is negligible, used in the thickness search to pin down thicknesses and n before absorption is fitted.
_Avoid_: Cauchy regime, Cauchy range

**Baseline correction**:
A per-spectrum linear scale and offset (measured ≈ a·computed + b) absorbing instrument calibration and weak diffuse scattering.
_Avoid_: offset, scattering factor

**Thickness spread**:
The standard deviation of a layer's thickness over the measurement spot; spectra are averaged over it, which damps interference fringes.
_Avoid_: non-uniformity, roughness

**Noise level**:
The standard deviation σ of one measured spectrum's random error, fixed or fitted, which sets that spectrum's weight in the likelihood.
_Avoid_: weight, error bar, uncertainty
