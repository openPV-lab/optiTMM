"""refractiveindex.info parsing (offline: no downloads)."""

import numpy as np
import pytest

from optitmm import MaterialError, load_nk_file
from optitmm import refractiveindex as rii

MALITSON = """
REFERENCES: |
    I. H. Malitson. <a href="https://doi.org/10.1364/JOSA.55.001205"><i>J. Opt. Soc. Am.</i> <b>55</b>, 1205 (1965)</a>
COMMENTS: "Fused silica, 20 &deg;C"
DATA:
  - type: formula 1
    wavelength_range: 0.21 6.7
    coefficients: 0 0.6961663 0.0684043 0.4079426 0.1162414 0.8974794 9.896161
CONDITIONS:
    temperature: 293
"""

GLASS = """
DATA:
  - type: formula 5
    wavelength_range: 0.3 2.5
    coefficients: 1.5 0.004 -2
  - type: tabulated k
    data: |
        0.31 1e-6
        0.50 2e-7
        2.0  4e-6
"""

SPLIT = """
DATA:
  - type: tabulated n
    data: |
        0.3 1.6
        0.5 1.5
        1.1 1.4
  - type: tabulated k
    data: |
        0.4 0.2
        0.6 0.1
        1.0 0.0
"""

NK = """
DATA:
  - type: tabulated nk
    data: |
        0.40 0.05 2.0
        0.30 0.10 1.0
        0.60 0.04 4.0
"""

CATALOG = """
- DIVIDER: "Research data"
- SHELF: main
  name: "MAIN - simple inorganic materials"
  content:
    - DIVIDER: "Ag - Silver"
    - BOOK: Ag
      name: "Ag (Silver)"
      content:
        - DIVIDER: "Experimental data"
        - PAGE: Johnson
          name: "Johnson and Christy 1972: n,k 0.188–1.94 µm"
          data: main/Ag/nk/Johnson.yml
- SHELF: other
  name: "OTHER"
  content:
    - BOOK: CH3NH3PbI3
      name: "CH<sub>3</sub>NH<sub>3</sub>PbI<sub>3</sub> (Methylammonium lead iodide)"
      content:
        - PAGE: Phillips
          name: "Phillips et al. 2015: n,k 0.3–1.5 µm"
          data: other/perovskite/CH3NH3PbI3/nk/Phillips.yml
"""


def test_sellmeier_matches_published_value():
    e = rii.parse_entry(MALITSON, "main/SiO2/nk/Malitson.yml")
    assert e.nk(587.6e-9)[0] == pytest.approx(1.4585, abs=1e-4)  # fused silica, sodium d line
    assert not e.has_k and e.is_formula
    assert e.wavelength_range == pytest.approx((0.21e-6, 6.7e-6))
    assert "Malitson" in e.references and "<" not in e.references
    assert "(https://doi.org/10.1364/JOSA.55.001205)" in e.references  # links kept for citing
    assert e.comments == "Fused silica, 20 °C" and e.conditions == {"temperature": 293}


@pytest.mark.parametrize("kind, coeffs, lam, expected", [
    (2, [0, 1.03961212, 0.00600069867, 0.231792344, 0.0200179144, 1.01046945, 103.560653], 0.5876, 1.5168),  # N-BK7
    (6, [0, 0.05792105, 238.0185, 0.00167917, 57.362], 0.5876, 1.000277),                                    # air
    (5, [1.5, 0.004, -2], 0.5, 1.5 + 0.004 / 0.25),
    (3, [2.25, 0.01, -2], 0.5, np.sqrt(2.25 + 0.01 / 0.25)),
    (7, [1.5, 0.01, 0, 0, 0, 0], 0.6, 1.5 + 0.01 / (0.36 - 0.028)),
])
def test_formulas(kind, coeffs, lam, expected):
    assert rii.formula_n(kind, coeffs, np.array([lam]))[0] == pytest.approx(expected, abs=2e-6 if kind == 6 else 1e-4)


def test_formula4_reduces_to_sellmeier_and_formula8_inverts():
    lam = np.linspace(0.3, 2.0, 50)
    f1 = rii.formula_n(1, [0, 0.6961663, 0.0684043, 0.4079426, 0.1162414], lam)
    f4 = rii.formula_n(4, [1, 0.6961663, 2, 0.0684043, 2, 0.4079426, 2, 0.1162414, 2], lam)
    np.testing.assert_allclose(f4, f1, rtol=1e-12)
    n = rii.formula_n(8, [0.2, 0.05, 0.01, 0.0], lam)
    a = 0.2 + 0.05 * lam**2 / (lam**2 - 0.01)
    np.testing.assert_allclose((n**2 - 1) / (n**2 + 2), a, rtol=1e-12)


def test_formula_with_tabulated_k_and_split_tables():
    glass = rii.parse_entry(GLASS)
    assert glass.wavelength_range == pytest.approx((0.31e-6, 2.0e-6))  # intersection of n and k
    v = glass.nk(np.array([0.5e-6]))[0]
    assert v.real == pytest.approx(1.5 + 0.004 / 0.25) and v.imag == pytest.approx(2e-7)
    split = rii.parse_entry(SPLIT)
    assert split.wavelength_range == pytest.approx((0.4e-6, 1.0e-6))
    v = split.nk(np.array([0.5e-6]))[0]
    assert v.real == pytest.approx(1.5) and v.imag == pytest.approx(0.15)
    np.testing.assert_allclose(split.native_wavelengths(), np.array([0.4, 0.5, 0.6, 1.0]) * 1e-6)


def test_tabulated_nk_range_grid_and_save(tmp_path):
    e = rii.parse_entry(NK, "x.yml")
    np.testing.assert_allclose(e.nk(np.array([0.3e-6, 0.4e-6])), [0.10 + 1j, 0.05 + 2j])  # sorted on read
    with pytest.raises(MaterialError, match="covers"):
        e.nk(np.array([0.7e-6]))
    np.testing.assert_allclose(e.grid(), [0.3e-6, 0.4e-6, 0.6e-6])
    g = e.grid(step=10e-9, lo=250e-9, hi=0.45e-6)
    assert g[0] == pytest.approx(300e-9) and g[-1] == pytest.approx(450e-9) and g.size == 16
    path = e.save(tmp_path / "sub" / "nk_X.txt", step=5e-9)
    mat = load_nk_file(path)
    np.testing.assert_allclose(np.asarray(mat.nk(np.array([0.5e-6]))), e.nk(np.array([0.5e-6])), rtol=1e-6)
    assert path.read_text().splitlines()[0] == "lambda n k"
    assert e.to_material("X").name == "X"


def test_catalog_parse_search_find():
    cat = rii.parse_catalog(CATALOG)
    assert [c.id for c in cat] == ["main/Ag/Johnson", "other/CH3NH3PbI3/Phillips"]
    assert rii.search(cat, "methylammonium")[0].page == "Phillips"
    assert cat[1].book_name.startswith("CH3NH3PbI3")  # HTML removed
    assert rii.search(cat, book="ag")[0].data == "main/Ag/nk/Johnson.yml"
    assert rii.search(cat, "johnson", shelf="other") == []
    assert rii.find(cat, "other/CH3NH3PbI3/Phillips").web_url.endswith("book=CH3NH3PbI3&page=Phillips")
    with pytest.raises(MaterialError):
        rii.find(cat, "main/Xx/None")


def test_fetch_uses_cache(tmp_path):
    (tmp_path / "data" / "main" / "SiO2" / "nk").mkdir(parents=True)
    (tmp_path / "data" / "main" / "SiO2" / "nk" / "Malitson.yml").write_text(MALITSON)
    (tmp_path / "catalog-nk.yml").write_text(CATALOG)
    e = rii.fetch("main/SiO2/nk/Malitson.yml", cache_dir=tmp_path)  # no network needed
    assert e.nk(587.6e-9)[0] == pytest.approx(1.4585, abs=1e-4)
    assert len(rii.load_catalog(cache_dir=tmp_path)) == 2
    (tmp_path / "data" / "main" / "Ag" / "nk").mkdir(parents=True)
    (tmp_path / "data" / "main" / "Ag" / "nk" / "Johnson.yml").write_text(MALITSON)
    by_id = rii.fetch("main/Ag/Johnson", cache_dir=tmp_path)  # id resolved through the catalog
    assert by_id.catalog.id == "main/Ag/Johnson"
