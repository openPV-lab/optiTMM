"""Figures for docs/source/validation.md, computed with the same references as tests/test_physics.py.

Run from the repository root:  uv run python docs/scripts/make_validation_figures.py
Writes PNGs to docs/source/figures/validation/. Lines are the closed-form (independent)
results; markers are optiTMM.
"""

from __future__ import annotations

import sys
from pathlib import Path

import jax
import jax.numpy as jnp
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "tests"))
import analytic as an  # noqa: E402

import optitmm  # noqa: E402,F401
from optitmm import DispersionModel  # noqa: E402
from optitmm.constants import HC_EV_M  # noqa: E402
from optitmm.core import profile, solve_arrays  # noqa: E402

OUT = ROOT / "docs" / "source" / "figures" / "validation"
OUT.mkdir(parents=True, exist_ok=True)

# Reference palette (dataviz skill), first three categorical slots + neutrals.
BLUE, ORANGE, AQUA = "#257de0", "#f47230", "#00b894"
TEXT, MUTED, GRID = "#191919", "#666666", "#e5e5e5"
plt.rcParams.update({
    "figure.dpi": 100, "savefig.dpi": 200, "font.size": 9, "axes.titlesize": 10,
    "axes.edgecolor": MUTED, "axes.labelcolor": TEXT, "xtick.color": MUTED, "ytick.color": MUTED,
    "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.6, "axes.spines.top": False,
    "axes.spines.right": False, "lines.linewidth": 2, "legend.frameon": False, "text.color": TEXT,
})
MK = dict(ls="none", marker="o", ms=4.5, mfc="white", mew=1.2)


def solve(layers, d, n_in, n_out, angle, pol, wl, incoherent=None):
    wl = np.atleast_1d(wl)
    n = np.array([np.full(wl.size, x, complex) for x in layers])
    inc = tuple(incoherent) if incoherent else (False,) * len(layers)
    one = np.ones(wl.size)
    return solve_arrays(n, np.asarray(d, float), n_in * one, n_out * one, wl, angle, inc, pol)


def save(fig, name):
    fig.tight_layout()
    fig.savefig(OUT / name, bbox_inches="tight")
    plt.close(fig)
    print("wrote", OUT / name)


def fresnel():
    fig, axes = plt.subplots(1, 2, figsize=(7.5, 3))
    for ax, (n1, n2, title) in zip(axes, [(1.0, 1.5, "air → glass"), (1.5, 1.0, "glass → air")]):
        th = np.linspace(0, 89.5, 400)
        thm = np.linspace(0, 89, 24)
        for pol, color in (("s", BLUE), ("p", ORANGE)):
            R = [an.interface_RT(pol, n1, n2, np.deg2rad(t))[0] for t in th]
            ax.plot(th, R, color=color, label=f"{pol}: Fresnel")
            Rm = [float(solve([n2], [100e-9], n1, n2, np.deg2rad(t), pol, 633e-9).R[0]) for t in thm]
            ax.plot(thm, Rm, color=color, **MK, label=f"{pol}: optiTMM")
        b = np.rad2deg(an.brewster(n1, n2))
        ax.axvline(b, color=MUTED, lw=0.8, ls="--")
        ax.text(b + 1, 0.9, f"Brewster {b:.1f}°", color=MUTED, fontsize=8)
        if n1 > n2:
            c = np.rad2deg(an.critical(n1, n2))
            ax.axvline(c, color=MUTED, lw=0.8, ls=":")
            ax.text(c + 1, 0.55, f"critical\n{c:.1f}°", color=MUTED, fontsize=8)
        ax.set(title=title, xlabel="angle of incidence (°)", ylabel="reflectance", ylim=(-0.02, 1.02))
    axes[0].legend(fontsize=8, loc="upper left")
    save(fig, "fresnel.png")


def ftir():
    fig, ax = plt.subplots(figsize=(4.2, 3))
    gap = np.geomspace(10e-9, 2e-6, 200)
    gm = np.geomspace(10e-9, 2e-6, 18)
    for theta, color in ((0.8, BLUE), (1.0, ORANGE)):
        ax.plot(gap * 1e9, an.ftir_T_s(1.5, 1.0, gap, 633e-9, theta), color=color,
                label=f"{np.rad2deg(theta):.0f}°: tunnelling formula")
        T = [float(solve([1.0], [g], 1.5, 1.5, theta, "s", 633e-9).T[0]) for g in gm]
        ax.plot(gm * 1e9, T, color=color, **MK, label=f"{np.rad2deg(theta):.0f}°: optiTMM")
    ax.set(xscale="log", yscale="log", xlabel="air gap (nm)", ylabel="transmittance (s)", ylim=(1e-12, 2),
           title="Frustrated total internal reflection, 633 nm")
    ax.legend(fontsize=8)
    save(fig, "ftir.png")


def bragg():
    wl0, nH, nL, ns = 600e-9, 2.3, 1.45, 1.52
    wl = np.linspace(420e-9, 900e-9, 961)
    fig, ax = plt.subplots(figsize=(6, 3))
    lo, hi = an.bragg_band_edges(wl0, nH, nL)
    ax.axvspan(lo * 1e9, hi * 1e9, color=GRID, alpha=0.8, lw=0)
    ax.text(wl0 * 1e9, 0.05, "stop band\n(Bloch)", ha="center", color=MUTED, fontsize=8)
    for N, color in ((4, BLUE), (12, ORANGE)):
        r = solve([nH, nL] * N, [wl0 / (4 * nH), wl0 / (4 * nL)] * N, 1.0, ns, 0.0, "s", wl)
        ax.plot(wl * 1e9, np.asarray(r.R), color=color, lw=1.5, label=f"(HL)$^{{{N}}}$ optiTMM")
        ax.plot(wl0 * 1e9, an.bragg_peak_R(1.0, ns, nH, nL, N), "D", color=color, ms=6, mfc="white", mew=1.5,
                label=f"peak, admittance formula" if N == 4 else None)
    ax.set(xlabel="wavelength (nm)", ylabel="reflectance", title="Quarter-wave Bragg mirror, λ₀ = 600 nm",
           ylim=(0, 1.05))
    ax.legend(fontsize=8, loc="upper right")
    save(fig, "bragg.png")


def coherent_incoherent():
    wl = np.array([633e-9])
    one = np.ones(1)
    n = np.array([[2.1 + 0.05j], [1.9 + 2e-4j], [2.1 + 0.05j]])
    d0 = np.array([90e-9, 5e-6, 70e-9])
    period = 633e-9 / (2 * 1.9)
    ds = d0[1] + np.linspace(0, 3 * period, 600)

    def one_solve(t):
        return solve_arrays(n, jnp.asarray(d0).at[1].set(t), one, 1.5 * one, wl, 0.0, (False,) * 3, "s").R[0]

    Rc = np.asarray(jax.vmap(one_solve)(jnp.asarray(ds)))
    inc = float(solve_arrays(n, d0, one, 1.5 * one, wl, 0.0, (False, True, False), "s").R[0])
    fig, axes = plt.subplots(1, 2, figsize=(8, 3))
    ax = axes[0]
    ax.plot((ds - d0[1]) * 1e9, Rc, color=BLUE, lw=1.2, label="coherent")
    ax.axhline(Rc[:-1][: 2 * 200].mean(), color=AQUA, lw=2, label="coherent, phase-averaged")
    ax.axhline(inc, color=ORANGE, lw=1.5, ls="--", label="incoherent")
    ax.set(xlabel="slab thickness − 5 µm (nm)", ylabel="R", title="film | 5 µm slab | film", ylim=(0.03, 0.37))
    ax.legend(fontsize=7.5, loc="upper center", ncol=3, handlelength=1.5, columnspacing=1)
    # Residual of the thickness-scan average vs the slab thickness at fixed alpha*d = 1.
    ax = axes[1]
    res = []
    dsl = np.geomspace(5e-6, 5e-3, 7)
    for dslab in dsl:
        k = 633e-9 / (4 * np.pi * dslab)
        nn = n.copy()
        nn[1] = 1.9 + 1j * k
        dd = d0.copy()
        dd[1] = dslab
        inc = float(solve_arrays(nn, dd, one, 1.5 * one, wl, 0.0, (False, True, False), "s").T[0])
        scan = dslab + period * (np.arange(256) / 256 - 0.5)

        def f(t, nn=nn, dd=dd):
            return solve_arrays(nn, jnp.asarray(dd).at[1].set(t), one, 1.5 * one, wl, 0.0, (False,) * 3, "s").T[0]

        res.append(abs(float(jax.vmap(f)(jnp.asarray(scan)).mean()) - inc))
    alpha = 1.0 / dsl
    ax.loglog(alpha * period, res, color=BLUE, **{**MK, "ls": "-"})
    ax.set(xlabel="α × phase period (bias of the thickness scan)", ylabel="|⟨T⟩ − T_incoherent|",
           title="absorbing slab, αd = 1")
    save(fig, "coherent_incoherent.png")


def incoherent_breakdown():
    wl = np.array([700e-9])
    one = np.ones(1)
    theta = np.deg2rad(38.5)
    n = np.array([[0.15 + 0.35j], [2.4 + 0.1j]])
    d = np.geomspace(1e-9, 1e-5, 400)

    def f(t, inc):
        r = solve_arrays(n, jnp.array([t, 20e-9]), one, 1.5 * one, wl, theta, inc, "s")
        return r.R[0]

    Ri = np.asarray(jax.vmap(lambda t: f(t, (True, False)))(jnp.asarray(d)))
    Rc = np.asarray(jax.vmap(lambda t: f(t, (False, False)))(jnp.asarray(d)))
    fig, ax = plt.subplots(figsize=(6, 3))
    ax.axvspan(1e-9 * 1e9, 1e3, color=GRID, alpha=0.8, lw=0)
    ax.text(1.15, 0.95, "< 1 µm:\noptiTMM\nsolves\ncoherently", color=MUTED, fontsize=8, ha="left")
    ax.plot(d * 1e9, Rc, color=BLUE, label="coherent")
    ax.plot(d * 1e9, np.clip(Ri, -1.2, 1.5), color=ORANGE, ls="--", label="incoherent treatment (= tmm.inc_tmm)")
    ax.axhline(0, color=MUTED, lw=0.8)
    ax.text(6.5, -1.05, f"pole: R from {Ri.min():.0f} to > 1 (clipped)", color=ORANGE, fontsize=8)
    ax.set(xscale="log", xlabel="thickness of the absorbing layer (nm)", ylabel="R", ylim=(-1.2, 1.5),
           title="Air | layer n = 0.15 + 0.35i | 20 nm film | glass, 700 nm, 38.5°, s")
    ax.legend(fontsize=8, loc="lower right", bbox_to_anchor=(1.0, 0.12))
    save(fig, "incoherent_breakdown.png")


def fields():
    wl = np.array([550e-9])
    one = np.ones(1)
    n = np.array([[2.0 + 0.0j], [1.7 + 0.3j], [2.6 + 0.05j], [1.45 + 0j]])
    d = np.array([90e-9, 60e-9, 150e-9, 80e-9])
    fig, ax = plt.subplots(figsize=(6, 3))
    edges = np.concatenate([[0], np.cumsum(d)])
    for e in edges:
        ax.axvline(e * 1e9, color=MUTED, lw=0.6)
    for pol, color in (("s", BLUE), ("p", ORANGE)):
        r = solve_arrays(n, d, one, 1.5 * one, wl, np.deg2rad(55), (False,) * 4, pol)
        for j in range(4):
            x = np.linspace(0, d[j], 80)
            e2 = np.asarray(profile(r.e_f[j], r.e_b[j], r.e_x[j], r.alpha[j], r.q[j], d[j], x))[:, 0]
            ax.plot((edges[j] + x) * 1e9, e2, color=color, label=f"{pol}-pol" if j == 0 else None)
    ax.set(xlabel="depth (nm)", ylabel="|E|² / |E₀|²", title="Field through a 4-layer stack at 55°")
    ax.legend(fontsize=8, loc="upper right")
    save(fig, "fields.png")


def kk():
    specs = [
        ("Tauc–Lorentz", "tauc_lorentz", {"A": 60.0, "E0": 3.5, "C": 1.0, "Eg": 1.6}, an.tauc_lorentz_eps2),
        ("Cody–Lorentz", "cody_lorentz",
         {"A": 60.0, "E0": 3.5, "C": 1.0, "Eg": 1.6, "Ep": 1.0, "Et": 1.8, "Eu": 0.05}, an.cody_lorentz_eps2),
        ("Gaussian", "gaussian", {"A": 2.0, "E0": 1.8, "B": 0.2}, an.gaussian_eps2),
    ]
    fig, axes = plt.subplots(1, 3, figsize=(10, 3))
    E = np.linspace(0.6, 5.0, 300)
    Em = np.linspace(0.7, 4.9, 15)
    for ax, (title, term, p, e2) in zip(axes, specs):
        m = DispersionModel.from_spec([{"term": "eps_inf", "value": 2.0}, {"term": term, **p}])
        eps = np.asarray(m.eps(HC_EV_M / E))
        ax.plot(E, eps.real, color=BLUE, label="ε₁ optiTMM (KK matrix)")
        ax.plot(E, eps.imag, color=ORANGE, label="ε₂ optiTMM")
        ax.plot(Em, an.kk_eps1(lambda x: e2(x, **p), Em, 2.0), color=BLUE, **MK, label="ε₁ quadrature KK")
        ax.plot(Em, e2(Em, **p), color=ORANGE, **MK, label="ε₂ paper formula")
        ax.set(title=title, xlabel="photon energy (eV)")
    axes[0].set_ylabel("ε")
    axes[0].legend(fontsize=7)
    save(fig, "kk.png")


if __name__ == "__main__":
    for fn in (fresnel, ftir, bragg, coherent_incoherent, incoherent_breakdown, fields, kk):
        fn()
