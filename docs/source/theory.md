# Theory

This page describes what optiTMM computes and how. The equations are the textbook ones
(Born & Wolf, Macleod, Byrnes); what is specific to optiTMM is the way they are evaluated:
as recursions in which every exponential has magnitude at most one, so that any stack,
however thick or absorbing, gives finite values and finite gradients.

## Conventions

The complex refractive index is $\tilde n = n + ik$ with $k \ge 0$ for absorption, and a
wave travelling in $+x$ is $e^{i(k_x x - \omega t)}$. Wavelengths and thicknesses are in
metres, the angle of incidence $\theta_0$ is given in degrees in the incident medium, which
must be non-absorbing.

### Angles

The Snell invariant $\beta = n_0 \sin\theta_0$ is real. In each medium

$$
\tilde n_j \cos\theta_j = \sqrt{\tilde n_j^2 - \beta^2},
$$

taking the branch of a forward-going wave: $\operatorname{Im} > 0$, or $\operatorname{Re} > 0$
when the imaginary part vanishes. Beyond the critical angle this gives an evanescent wave
(total internal reflection). The normal wavevector is $k_{z,j} = 2\pi \tilde n_j\cos\theta_j/\lambda$
and the phase across layer $j$ is $\delta_j = k_{z,j} d_j$.

### Fresnel coefficients

$$
r^s_{ab} = \frac{\tilde n_a\cos\theta_a - \tilde n_b\cos\theta_b}{\tilde n_a\cos\theta_a + \tilde n_b\cos\theta_b},\qquad
t^s_{ab} = \frac{2\tilde n_a\cos\theta_a}{\tilde n_a\cos\theta_a + \tilde n_b\cos\theta_b},
$$

$$
r^p_{ab} = \frac{\tilde n_b\cos\theta_a - \tilde n_a\cos\theta_b}{\tilde n_b\cos\theta_a + \tilde n_a\cos\theta_b},\qquad
t^p_{ab} = \frac{2\tilde n_a\cos\theta_a}{\tilde n_b\cos\theta_a + \tilde n_a\cos\theta_b},
$$

with Byrnes' sign conventions, so that $r_{ba} = -r_{ab}$. Unpolarized results are the
mean of s and p.

## Coherent layers

A **coherent group** is a run of coherent layers between two semi-infinite media. Instead of
multiplying 2×2 transfer matrices, which contain $e^{-i\delta}$ factors that overflow for a
thick absorber (e.g. 150 µm of Si in the UV), optiTMM uses the equivalent Airy recursion
(ADR 0004):

* **Backward pass** — effective reflection coefficient at the left of each layer:

  $$
  \Gamma_N = r_{N,N+1},\qquad \rho_j = \Gamma_j\,e^{2i\delta_j},\qquad
  \Gamma_{j-1} = \frac{r_{j-1,j} + \rho_j}{1 + r_{j-1,j}\,\rho_j},\qquad r = \Gamma_0 .
  $$

* **Forward pass** — forward amplitude $a_j$ and backward amplitude $b_j$ at the left side of layer $j$:

  $$
  a_j = \frac{t_{j-1,j}\,a_{j-1}\,e^{i\delta_{j-1}}}{1 + r_{j-1,j}\,\rho_j},\qquad b_j = \rho_j\,a_j,\qquad t = a_{N+1},
  $$

  with $a_0 e^{i\delta_0} \equiv 1$.

Only $e^{+i\delta}$ with $\operatorname{Im}\delta \ge 0$ appears, so $|e^{i\delta}| \le 1$.
Reflectance and transmittance follow from the power flow:

$$
R = |r|^2,\qquad T = |t|^2\,\frac{\operatorname{Re}(\tilde n_\text{out}\cos\theta_\text{out})}{\operatorname{Re}(\tilde n_\text{in}\cos\theta_\text{in})}
\quad(\text{s; for p, } \cos \to \overline{\cos}).
$$

## Absorption profile

Inside every layer, the power absorbed per unit length (normalised to the incident power)
has the closed form

$$
A(x) = c_f\,e^{-\alpha x} + c_b\,e^{-\alpha (d - x)} + \operatorname{Re}\!\left(c_x\,e^{iqx}\right),
\qquad \alpha = 2\operatorname{Im}k_z,\quad q = 2\operatorname{Re}k_z,\quad 0 \le x \le d .
$$

The first two terms are the forward and backward waves decaying through the layer, the
third their interference. For coherent layers the coefficients follow Byrnes'
`absorp_analytic_fn`, written in the stable amplitudes above, with $c_b$ referred to the
right side of the layer so that no coefficient grows exponentially. The integrated
absorptance of the layer is the exact integral of $A(x)$, evaluated with `expm1` and safe
limits at $\alpha \to 0$ and $q \to 0$ so that gradients stay finite. Because the profile is
analytic, no spatial grid is needed: the output grid only decides where $A(x)$ and $G(x)$ are
sampled.

## Incoherent layers

A layer much thicker than the coherence length of the light (a glass substrate, a silicon
wafer) shows no fringes: in practice its phase is averaged out. Following Katsidis &
Siapkas and Byrnes, incoherent layers are treated with intensities. The incoherent media
$m_0$ (incident), $m_1 \dots m_K$ (incoherent layers) and $m_{K+1}$ (exit) are separated by
interfaces $I_0 \dots I_K$, each a coherent group, possibly with no layers. Each interface
has front and back reflectance and transmittance $R_f, T_f, R_b, T_b$, and each incoherent
layer a single-pass power transmission $P_j = e^{-\alpha_j d_j} \le 1$, which never needs
inverting.

* **Backward pass:**

  $$
  G_K = R_f(I_K),\qquad
  G_{j-1} = R_f + \frac{T_f\,T_b\,P_j^2\,G_j}{1 - R_b\,P_j^2\,G_j},\qquad R = G_0 .
  $$

* **Forward pass:**

  $$
  F_0^\text{end} = 1,\qquad
  F_{j+1} = \frac{T_f(I_j)\,F_j^\text{end}}{1 - R_b(I_j)\,P_{j+1}^2\,G_{j+1}},\qquad
  F_j^\text{end} = P_j F_j,\qquad T = F_{K+1}.
  $$

In an incoherent layer the profile is Beer–Lambert ($c_f = \alpha F$, $c_b = \alpha B$,
$c_x = 0$). A coherent group between two incoherent layers is lit from both sides, and its
profile is the sum of the profile lit from the left, weighted by the forward power reaching
it, and the mirrored profile lit from the right, weighted by the backward power.

```{important}
For a lossless incoherent layer this recursion is exactly the phase average of the coherent
result. For a thin absorbing one it is an approximation that can become non-physical
(R < 0 or A < 0, as in Byrnes' `inc_tmm`). optiTMM therefore always solves layers thinner
than 1 µm coherently, even when they are marked incoherent, and warns if an incoherent
result is not passive. {doc}`validation` (§4) shows both limits.
```

## Illumination from the back

`illumination_side="back"` solves the reversed stack and maps layer order, positions and
profile coefficients back, so every output stays in the original front-to-back orientation.

## Device quantities

With the irradiance $I(\lambda)$ (W m⁻² m⁻¹), the photon flux is
$\Phi(\lambda) = I(\lambda)\,\lambda/(hc)$. Wavelength integrals use the trapezoid rule.

* **Generation rate**, assuming one electron–hole pair per absorbed photon (m⁻³ s⁻¹):
  $G(x) = \int A(x,\lambda)\,\Phi(\lambda)\,d\lambda$.
* **Maximum short-circuit current** of a layer (A m⁻²):
  $J_\text{sc,max} = q\int A_\text{layer}(\lambda)\,\Phi(\lambda)\,d\lambda$; a subcell sums its layers.
* **Parasitic absorption**: absorption in layers that belong to no subcell, per wavelength and as a current.
* **Current mismatch** (two or more subcells): the largest minus the smallest subcell $J_\text{sc,max}$.
* **Average visible transmittance** and **light utilisation efficiency**, with the photopic
  response $V(\lambda)$:
  $\text{AVT} = \int I V T\,d\lambda \big/ \int I V\,d\lambda$ and
  $\text{LUE} = J_\text{sc,max}\cdot\text{AVT}$ (as in optimPV).

## Dispersion models and Kramers–Kronig

Dispersion models describe $\varepsilon = \varepsilon_1 + i\varepsilon_2 = \tilde n^2$ as a sum
of terms (see {doc}`materials`). Causality links the two parts by the Kramers–Kronig relation

$$
\varepsilon_1(E) = \varepsilon_\infty + \frac{2}{\pi}\,\mathcal{P}\!\!\int_0^\infty \frac{E'\,\varepsilon_2(E')}{E'^2 - E^2}\,dE' .
$$

Lorentz, Drude, Sellmeier and Cauchy terms have closed forms. For Tauc–Lorentz,
Cody–Lorentz and Gaussian oscillators, $\varepsilon_2$ is analytic and $\varepsilon_1$ is
computed with an exact Kramers–Kronig transform of a piecewise-linear $\varepsilon_2$ on a
fixed 0.005–80 eV grid, written as a matrix product so it is fast and differentiable. The
same matrix, built on the fit grid, gives $\Delta n = \mathrm{KK}[\Delta k]$ in the
refinement stage of the {doc}`inversion <inversion>`. The checks against independent
quadrature are in {doc}`validation` (§8).

## Differentiability and precision

All of the above is written in JAX without Python control flow on traced values, so
`jax.grad`, `jax.jit` and `jax.vmap` work with respect to thicknesses, n and k (or
dispersion parameters) and the angle. Which layers are coherent is a static choice decided
from the concrete thicknesses. float64 is the default; `optitmm.use_float32()` trades
accuracy (differences below 1e-4 in R, A and Jsc on a typical device, see {doc}`validation`) for speed.

## References

- S. J. Byrnes, "Multilayer optical calculations", arXiv:1603.02720 (2016).
- M. Born, E. Wolf, *Principles of Optics*, 7th ed., Cambridge University Press (1999).
- H. A. Macleod, *Thin-Film Optical Filters*, 4th ed., CRC Press (2010).
- C. C. Katsidis, D. I. Siapkas, *Appl. Opt.* **41**, 3978 (2002).
- E. Centurioni, *Appl. Opt.* **44**, 7532 (2005).
- L. A. A. Pettersson, L. S. Roman, O. Inganäs, *J. Appl. Phys.* **86**, 487 (1999).
- G. F. Burkhard, E. T. Hoke, M. D. McGehee, *Adv. Mater.* **22**, 3293 (2010).
- G. E. Jellison, F. A. Modine, *Appl. Phys. Lett.* **69**, 371 (1996).
- A. S. Ferlauto et al., *J. Appl. Phys.* **92**, 2424 (2002).
- V. Lucarini et al., *Kramers–Kronig Relations in Optical Materials Research*, Springer (2005).
