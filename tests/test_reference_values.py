"""Pinned reference values for real devices with the bundled n,k data.

These guard against silent drift: any change to the physics, interpolation,
integration or data files that moves a device result shows up here. If a
change is intended, rerun the device, check the new value, and update the pin
with a note in the commit message. The OPV device is also recomputed
independently with Byrnes' tmm (inc_tmm) from the same n,k tables.
"""

from pathlib import Path

import numpy as np
import pytest
import tmm

import optitmm as ot
from optitmm.constants import C, H, Q
from optitmm.materials import load_nk_file

DATA = Path(__file__).resolve().parents[1] / "data"
SIM = DATA / "simsalabim"
AM15G = str(SIM / "AM15G.txt")


def opv_stack():
    return ot.Stack([ot.Layer("SiO2", 1e-3, coherent=False), ot.Layer("ITO", 110e-9), ot.Layer("PEDOT", 35e-9),
                     ot.Layer("P3HTPCBM_BHJ", 220e-9), ot.Layer("Ca", 7e-9), ot.Layer("Al", 200e-9)])


def test_opv_p3ht_pcbm_reference():
    """Burkhard, Hoke & McGehee (2010)-type cell, 350-800 nm, normal incidence."""
    run = ot.Run(opv_stack(), ot.wavelength_range(350e-9, 800e-9, 1e-9), materials_dir=SIM,
                 subcells={"active": ["P3HTPCBM_BHJ"]})
    res = run.solve()
    assert res.jsc_subcells["active"] == pytest.approx(139.4012821110158, rel=1e-9)  # A/m^2
    assert res.jsc_parasitic == pytest.approx(50.00356161418677, rel=1e-9)
    G = res.generation("P3HTPCBM_BHJ", np.array([0, 50e-9, 110e-9, 219e-9]))
    np.testing.assert_allclose(G, [6.86169286e27, 5.76134167e27, 1.63986690e27, 8.16657785e26], rtol=1e-8)


def test_opv_device_matches_byrnes_inc_tmm():
    """Same device and n,k tables through tmm.inc_tmm: Jsc_max of the active layer agrees to 1e-9."""
    wl = ot.wavelength_range(350e-9, 800e-9, 5e-9)
    res = ot.Run(opv_stack(), wl, materials_dir=SIM, subcells={"active": ["P3HTPCBM_BHJ"]}).solve()
    names = ["SiO2", "ITO", "PEDOT", "P3HTPCBM_BHJ", "Ca", "Al"]
    nk = {m: np.asarray(load_nk_file(SIM / f"nk_{m}.txt").nk(wl)) for m in names}
    d = [np.inf, 1e-3, 110e-9, 35e-9, 220e-9, 7e-9, 200e-9, np.inf]
    c = ["i", "i", "c", "c", "c", "c", "c", "i"]
    A = []
    for w, lam in enumerate(wl):
        n_list = [1.0] + [nk[m][w] for m in names] + [1.0]
        out = tmm.inc_tmm("s", n_list, d, c, 0.0, lam)
        A.append(tmm.inc_absorp_in_each_layer(out)[4])
    A = np.array(A)
    np.testing.assert_allclose(res.absorptance["P3HTPCBM_BHJ"], A, rtol=1e-9, atol=1e-12)
    irr = ot.Spectrum.from_file(AM15G, "I").at(wl)
    flux = irr * wl / (H * C)
    w = ot.run.trapezoid_weights(wl)
    assert res.jsc_layers["P3HTPCBM_BHJ"] == pytest.approx(Q * np.sum(w * flux * A), rel=1e-9)


def test_perovskite_pin_reference_oblique():
    """glass | ITO | PTAA | MAPI 500 nm | C60 | BCP | Ag at 30 deg, unpolarized."""
    st = ot.Stack([ot.Layer("glass", 1.1e-3, coherent=False), ot.Layer("ITO", 110e-9), ot.Layer("PTAA", 20e-9),
                   ot.Layer("MAPI", 500e-9), ot.Layer("C60_1", 30e-9), ot.Layer("BCP", 8e-9), ot.Layer("Ag", 100e-9)])
    res = ot.Run(st, ot.wavelength_range(350e-9, 800e-9, 1e-9), materials_dir=SIM, subcells={"pvk": ["MAPI"]},
                 angle_deg=30, polarization="unpolarized").solve()
    assert res.jsc_subcells["pvk"] == pytest.approx(212.99612263358242, rel=1e-9)
    assert res.jsc_parasitic == pytest.approx(20.066783221619097, rel=1e-9)


def test_silicon_wafer_with_sinx_coating_reference():
    """Notebook 05's example: Air | 72 nm SiNx | 180 um c-Si (incoherent) | Ag, refractiveindex.info data."""
    st = ot.Stack([ot.Layer("SiNx_Vogt", 72e-9, name="ARC"), ot.Layer("Si_Schinke", 180e-6, coherent=False, name="Si"),
                   ot.Layer("Ag_Johnson", 300e-9)])
    res = ot.Run(st, ot.wavelength_range(300e-9, 1200e-9, 2e-9), materials_dir=DATA / "refractiveindex",
                 illumination=AM15G, subcells={"wafer": ["Si"]}).solve()
    assert res.jsc_subcells["wafer"] == pytest.approx(368.89547150298165, rel=1e-9)
