"""Fetch n,k from the refractiveindex.info database and save them as SIMsalabim nk files.

The database (https://refractiveindex.info, Mikhail Polyanskiy) is public domain
(CC0 1.0). Its YAML files are read from the GitHub repository
``polyanskiy/refractiveindex.info-database``. An entry holds tabulated data
(``tabulated nk``, ``tabulated n``, ``tabulated k``) and/or one of nine
dispersion formulas, all with wavelengths in µm; this module converts to SI.

Entries can be searched in the catalog (:func:`load_catalog`, :func:`search`,
:func:`find`), fetched by catalog entry, by ``shelf/book/page`` id or by YAML
data path (:func:`fetch`), and turned into a tabulated material
(:meth:`Entry.to_material`) or a SIMsalabim nk file (:meth:`Entry.save`).

Downloads are cached (default ``~/.cache/optitmm/refractiveindex``) so a
notebook can be re-run offline.

Notes
-----
Typical use (needs network access on the first run)::

    from optitmm import refractiveindex as rii
    catalog = rii.load_catalog()
    entry = rii.fetch(rii.find(catalog, "main/Si/Schinke"))
    entry.save("data/refractiveindex/nk_Si_Schinke.txt", step=1e-9)
"""

from __future__ import annotations

import html
import os
import re
import urllib.error
import urllib.parse
import urllib.request
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Sequence

import numpy as np
import yaml

from .materials import MaterialError, TabulatedMaterial, write_nk_file

BASE_URL = "https://raw.githubusercontent.com/polyanskiy/refractiveindex.info-database/master/database"
CATALOG = "catalog-nk.yml"
WEB_URL = "https://refractiveindex.info/?shelf={shelf}&book={book}&page={page}"
UM = 1e-6


def default_cache_dir() -> Path:
    """Default directory for downloaded database files.

    Returns
    -------
    path : pathlib.Path
        ``$OPTITMM_CACHE/refractiveindex`` if the ``OPTITMM_CACHE`` environment
        variable is set, else ``~/.cache/optitmm/refractiveindex``.
    """
    return Path(os.environ.get("OPTITMM_CACHE", Path.home() / ".cache" / "optitmm")) / "refractiveindex"


def _download(relpath: str, cache_dir: str | os.PathLike | None, refresh: bool) -> str:
    """Return a database file as text, from the cache or downloaded (and then cached).

    Parameters
    ----------
    relpath : str
        Path of the file below ``database/`` in the GitHub repository, e.g.
        ``"catalog-nk.yml"`` or ``"data/main/Si/nk/Schinke.yml"``; also its path
        inside the cache directory.
    cache_dir : str, os.PathLike or None
        Cache directory; None uses :func:`default_cache_dir`.
    refresh : bool
        Download again even if the file is already cached.

    Returns
    -------
    text : str
        The file contents (UTF-8).

    Raises
    ------
    MaterialError
        If the download fails (URL error or timeout after 60 s).
    """
    cache = Path(cache_dir) if cache_dir is not None else default_cache_dir()
    local = cache / relpath
    if local.is_file() and not refresh:
        return local.read_text(encoding="utf-8")
    url = f"{BASE_URL}/{urllib.parse.quote(relpath)}"
    try:
        with urllib.request.urlopen(url, timeout=60) as r:
            text = r.read().decode("utf-8")
    except (urllib.error.URLError, TimeoutError) as e:
        raise MaterialError(f"Could not download {url}: {e}") from None
    local.parent.mkdir(parents=True, exist_ok=True)
    local.write_text(text, encoding="utf-8")
    return text


# ----------------------------------------------------------------------------
# Catalog
# ----------------------------------------------------------------------------


@dataclass(frozen=True)
class CatalogEntry:
    """One page of the database: a data set for one material from one source.

    Parameters
    ----------
    shelf : str
        Shelf id, e.g. ``"main"``.
    book : str
        Book id (usually the material), e.g. ``"Si"``.
    page : str
        Page id (usually the source), e.g. ``"Schinke"``.
    book_name : str
        Book name as plain text.
    name : str
        Page description as plain text, e.g.
        ``"Johnson and Christy 1972: n,k 0.188–1.94 µm"``.
    data : str
        Path of the YAML file below ``database/data``.
    """

    shelf: str
    book: str
    page: str
    book_name: str
    name: str  # page description, e.g. "Johnson and Christy 1972: n,k 0.188–1.94 µm"
    data: str  # path of the YAML file below database/data

    @property
    def id(self) -> str:
        """Entry id ``shelf/book/page``, e.g. ``main/Si/Schinke``."""
        return f"{self.shelf}/{self.book}/{self.page}"

    @property
    def web_url(self) -> str:
        """URL of the entry's page on the refractiveindex.info website."""
        return WEB_URL.format(shelf=self.shelf, book=urllib.parse.quote(self.book), page=urllib.parse.quote(self.page))

    def __str__(self) -> str:
        return f"{self.id:40s} {self.name}"


def parse_catalog(text: str) -> list[CatalogEntry]:
    """Flatten ``catalog-nk.yml`` (shelves > books > pages) into a list of entries.

    Shelves, books and pages without the expected keys (e.g. dividers) and pages
    without a data file are skipped.

    Parameters
    ----------
    text : str
        YAML text of the catalog.

    Returns
    -------
    entries : list of CatalogEntry
        One entry per page, in catalog order.
    """
    out = []
    for shelf in yaml.safe_load(text) or []:
        if "SHELF" not in shelf:
            continue
        for book in shelf.get("content") or []:
            if "BOOK" not in book:
                continue
            for page in book.get("content") or []:
                if "PAGE" in page and "data" in page:
                    out.append(CatalogEntry(str(shelf["SHELF"]), str(book["BOOK"]), str(page["PAGE"]),
                                            _clean(book.get("name", book["BOOK"])), _clean(page.get("name", "")),
                                            str(page["data"])))
    return out


def load_catalog(cache_dir=None, refresh: bool = False) -> list[CatalogEntry]:
    """All pages of the n,k catalog (downloaded once, then cached).

    Parameters
    ----------
    cache_dir : str or os.PathLike, optional
        Cache directory. Default is :func:`default_cache_dir`.
    refresh : bool, optional
        Download the catalog again even if it is cached. Default is False.

    Returns
    -------
    entries : list of CatalogEntry
        Every page of ``catalog-nk.yml``.

    Raises
    ------
    MaterialError
        If the catalog is not cached and cannot be downloaded.
    """
    return parse_catalog(_download(CATALOG, cache_dir, refresh))


def search(catalog: Sequence[CatalogEntry], text: str = "", book: str | None = None,
           shelf: str | None = None) -> list[CatalogEntry]:
    """Entries whose book, page or description contain ``text`` (case-insensitive).

    Parameters
    ----------
    catalog : sequence of CatalogEntry
        Entries to search, e.g. from :func:`load_catalog`.
    text : str, optional
        Substring looked for in the book id, book name, page id and page
        description (case-insensitive). Default ``""`` matches every entry.
    book : str, optional
        Keep only this book; matches exactly (case-insensitive) when given.
    shelf : str, optional
        Keep only this shelf; matches exactly (case-insensitive) when given.

    Returns
    -------
    entries : list of CatalogEntry
        Matching entries, in catalog order.
    """
    t = text.lower()
    out = []
    for e in catalog:
        if book is not None and e.book.lower() != book.lower():
            continue
        if shelf is not None and e.shelf.lower() != shelf.lower():
            continue
        if t and t not in " ".join((e.book, e.book_name, e.page, e.name)).lower():
            continue
        out.append(e)
    return out


def find(catalog: Sequence[CatalogEntry], entry_id: str) -> CatalogEntry:
    """The entry with id ``shelf/book/page``, e.g. ``main/Si/Schinke``.

    Parameters
    ----------
    catalog : sequence of CatalogEntry
        Entries to look in, e.g. from :func:`load_catalog`.
    entry_id : str
        Entry id ``shelf/book/page`` (case-sensitive).

    Returns
    -------
    entry : CatalogEntry
        The first entry with that id.

    Raises
    ------
    MaterialError
        If no entry has that id.
    """
    for e in catalog:
        if e.id == entry_id:
            return e
    raise MaterialError(f"No entry {entry_id!r} in the refractiveindex.info catalog")


# ----------------------------------------------------------------------------
# Dispersion formulas (wavelength in µm), as defined by refractiveindex.info
# ----------------------------------------------------------------------------


def _coeffs(c, n):
    """Coefficients ``c`` as a float array, zero-padded to at least ``n`` elements."""
    c = np.asarray(c, dtype=float)
    return np.concatenate([c, np.zeros(max(0, n - c.size))])


def _pairs(c, start):
    """Coefficient pairs ``(C[i], C[i+1])`` for ``i = start, start+2, ...``.

    Pairs whose first element is zero are skipped.
    """
    return [(c[i], c[i + 1]) for i in range(start, len(c) - 1, 2) if c[i] != 0]


def formula_n(kind: int, c, lam_um):
    """Refractive index n(λ) for refractiveindex.info formula ``kind`` (1-9).

    Parameters
    ----------
    kind : int
        Formula number as defined by refractiveindex.info: 1 Sellmeier,
        2 Sellmeier-2, 3 polynomial, 4 RefractiveIndex.INFO, 5 Cauchy, 6 gases,
        7 Herzberger, 8 retro, 9 exotic.
    c : array_like
        Formula coefficients C1, C2, ...; missing trailing coefficients are
        taken as zero.
    lam_um : array_like
        Wavelengths in µm (not SI).

    Returns
    -------
    n : numpy.ndarray
        Real refractive index at ``lam_um``, same shape.

    Raises
    ------
    MaterialError
        If ``kind`` is not 1-9.
    """
    lam = np.asarray(lam_um, dtype=float)
    c = np.asarray(c, dtype=float)
    l2 = lam**2
    if kind == 1:  # Sellmeier: n^2 - 1 = C1 + sum C_i l^2 / (l^2 - C_{i+1}^2)
        c = _coeffs(c, 3)
        return np.sqrt(1 + c[0] + sum(a * l2 / (l2 - b**2) for a, b in _pairs(c, 1)))
    if kind == 2:  # Sellmeier-2: n^2 - 1 = C1 + sum C_i l^2 / (l^2 - C_{i+1})
        c = _coeffs(c, 3)
        return np.sqrt(1 + c[0] + sum(a * l2 / (l2 - b) for a, b in _pairs(c, 1)))
    if kind == 3:  # polynomial: n^2 = C1 + sum C_i l^C_{i+1}
        c = _coeffs(c, 3)
        return np.sqrt(c[0] + sum(a * lam**b for a, b in _pairs(c, 1)))
    if kind == 4:  # RefractiveIndex.INFO
        c = _coeffs(c, 17)
        eps = c[0] + sum(c[i] * lam ** c[i + 1] / (l2 - c[i + 2] ** c[i + 3]) for i in (1, 5) if c[i] != 0)
        eps = eps + sum(a * lam**b for a, b in _pairs(c, 9))
        return np.sqrt(eps)
    if kind == 5:  # Cauchy: n = C1 + sum C_i l^C_{i+1}
        c = _coeffs(c, 3)
        return c[0] + sum(a * lam**b for a, b in _pairs(c, 1))
    if kind == 6:  # gases: n - 1 = C1 + sum C_i / (C_{i+1} - l^-2)
        c = _coeffs(c, 3)
        return 1 + c[0] + sum(a / (b - lam**-2) for a, b in _pairs(c, 1))
    if kind == 7:  # Herzberger
        c = _coeffs(c, 6)
        L = 1 / (l2 - 0.028)
        return c[0] + c[1] * L + c[2] * L**2 + c[3] * l2 + c[4] * l2**2 + c[5] * l2**3
    if kind == 8:  # retro: (n^2 - 1)/(n^2 + 2) = C1 + C2 l^2/(l^2 - C3) + C4 l^2
        c = _coeffs(c, 4)
        a = c[0] + c[1] * l2 / (l2 - c[2]) + c[3] * l2
        return np.sqrt((1 + 2 * a) / (1 - a))
    if kind == 9:  # exotic
        c = _coeffs(c, 6)
        return np.sqrt(c[0] + c[1] / (l2 - c[2]) + c[3] * (lam - c[4]) / ((lam - c[4]) ** 2 + c[5]))
    raise MaterialError(f"Unknown refractiveindex.info formula {kind}")


# ----------------------------------------------------------------------------
# Entries
# ----------------------------------------------------------------------------


def _clean(text: Any) -> str:
    """Convert HTML references/comments to plain text.

    Links are kept as ``text (url)``, ``<br>`` becomes a newline, other tags are
    removed and HTML entities are unescaped.

    Parameters
    ----------
    text : Any
        HTML text (converted with ``str``); a falsy value gives ``""``.

    Returns
    -------
    plain : str
        Plain text, stripped of surrounding whitespace.
    """
    if not text:
        return ""
    t = re.sub(r'<a\s+href="([^"]+)"[^>]*>(.*?)</a>', r"\2 (\1)", str(text), flags=re.S)
    t = re.sub(r"<br\s*/?>", "\n", t)
    t = re.sub(r"<[^>]+>", "", t)
    return html.unescape(t).strip()


@dataclass
class _Part:
    """One DATA block, giving n, k or both on [lo, hi] (m).

    Parameters
    ----------
    gives : str
        ``"nk"``, ``"n"`` or ``"k"``; formula blocks give ``"n"``.
    lo, hi : float
        Wavelength range of the block in m.
    wavelengths : numpy.ndarray, optional
        Tabulated wavelengths in m, ascending; None for a formula.
    values : numpy.ndarray, optional
        Tabulated values, shape ``(N, 1)`` (n or k) or ``(N, 2)`` (n and k).
    formula : int, optional
        refractiveindex.info formula number (see :func:`formula_n`).
    coefficients : numpy.ndarray, optional
        Formula coefficients.
    """

    gives: str  # "nk", "n" or "k"
    lo: float
    hi: float
    wavelengths: np.ndarray | None = None  # m, tabulated
    values: np.ndarray | None = None  # (N, 1 or 2)
    formula: int | None = None
    coefficients: np.ndarray | None = None

    def evaluate(self, wl):
        """Evaluate the block at ``wl`` (m).

        Tabulated values are interpolated linearly; a formula gives n.

        Parameters
        ----------
        wl : array_like
            Wavelengths in m, shape ``(W,)``.

        Returns
        -------
        values : numpy.ndarray
            Shape ``(W, 1)`` for a formula or one tabulated column, ``(W, 2)``
            (n, k) for ``tabulated nk``.
        """
        if self.formula is not None:
            return formula_n(self.formula, self.coefficients, np.asarray(wl) / UM)[:, None]
        return np.column_stack([np.interp(wl, self.wavelengths, v) for v in self.values.T])


@dataclass
class Entry:
    """A parsed database entry: n(λ) and k(λ) on a wavelength range (SI units).

    Usually made by :func:`fetch` or :func:`parse_entry`.

    Parameters
    ----------
    path : str
        Data path of the YAML file below ``database/data``, e.g.
        ``main/Si/nk/Schinke.yml``.
    parts : list of _Part
        The DATA blocks.
    references : str, optional
        Reference(s) as plain text. Default ``""``.
    comments : str, optional
        Comments as plain text. Default ``""``.
    conditions : dict, optional
        Measurement conditions given by the entry (e.g. temperature).
    catalog : CatalogEntry, optional
        The catalog page the entry was fetched from, if any.
    """

    path: str
    parts: list[_Part]
    references: str = ""
    comments: str = ""
    conditions: dict = field(default_factory=dict)
    catalog: CatalogEntry | None = None

    @property
    def has_k(self) -> bool:
        """True if any DATA block gives k; otherwise k is taken as zero."""
        return any(p.gives in ("nk", "k") for p in self.parts)

    @property
    def is_formula(self) -> bool:
        """True if any DATA block is a dispersion formula."""
        return any(p.formula is not None for p in self.parts)

    def _n_part(self):
        """First DATA block that gives n; raises ``MaterialError`` if there is none."""
        for p in self.parts:
            if p.gives in ("nk", "n"):
                return p
        raise MaterialError(f"{self.path} has no refractive-index data")

    def _k_part(self):
        """First DATA block that gives k, or None."""
        for p in self.parts:
            if p.gives in ("nk", "k"):
                return p
        return None

    @property
    def wavelength_range(self) -> tuple[float, float]:
        """``(min, max)`` wavelengths in m where both n and k (if any) are defined."""
        parts = [self._n_part()] + ([self._k_part()] if self._k_part() is not None else [])
        return max(p.lo for p in parts), min(p.hi for p in parts)

    def native_wavelengths(self) -> np.ndarray | None:
        """Tabulated wavelengths inside :attr:`wavelength_range`.

        Returns
        -------
        wavelengths : numpy.ndarray or None
            Sorted, unique tabulated wavelengths in m of all DATA blocks that lie
            inside the range, or None for formula-only entries.
        """
        lo, hi = self.wavelength_range
        grids = [p.wavelengths for p in self.parts if p.wavelengths is not None]
        if not grids:
            return None
        wl = np.unique(np.concatenate(grids))
        return wl[(wl >= lo) & (wl <= hi)]

    def nk(self, wavelengths) -> np.ndarray:
        """Complex n + ik at ``wavelengths`` (m).

        Tabulated data are interpolated linearly. k = 0 where the entry gives n
        only.

        Parameters
        ----------
        wavelengths : array_like
            Wavelengths in m (a scalar is treated as one wavelength).

        Returns
        -------
        nk : numpy.ndarray
            Complex refractive index n + ik, shape ``(W,)``.

        Raises
        ------
        MaterialError
            If a wavelength is outside :attr:`wavelength_range`.
        """
        wl = np.atleast_1d(np.asarray(wavelengths, dtype=float))
        lo, hi = self.wavelength_range
        if wl.min() < lo * (1 - 1e-9) or wl.max() > hi * (1 + 1e-9):
            raise MaterialError(f"{self.path} covers {lo * 1e9:.1f}-{hi * 1e9:.1f} nm, "
                                f"requested {wl.min() * 1e9:.1f}-{wl.max() * 1e9:.1f} nm")
        n_part, k_part = self._n_part(), self._k_part()
        n = n_part.evaluate(wl)[:, 0]
        if k_part is None:
            k = np.zeros_like(n)
        elif k_part is n_part:
            k = k_part.evaluate(wl)[:, 1]
        else:
            k = k_part.evaluate(wl)[:, -1]
        return n + 1j * k

    def grid(self, wavelengths=None, step: float | None = None, lo: float | None = None,
             hi: float | None = None) -> np.ndarray:
        """Output wavelengths (m): explicit, a uniform ``step`` grid or native points.

        ``lo``/``hi`` clip to a window; the result always stays inside the data range.

        Parameters
        ----------
        wavelengths : array_like, optional
            Explicit wavelengths in m, returned as given (not clipped).
        step : float, optional
            Spacing in m of a uniform grid from ``lo`` to ``hi``, starting at the
            first multiple of ``step`` at or above ``lo``. Default: the native
            (tabulated) wavelengths, or a 1 nm grid for formula-only entries.
        lo, hi : float, optional
            Window limits in m, clipped to :attr:`wavelength_range`.

        Returns
        -------
        wavelengths : numpy.ndarray
            Wavelengths in m.

        Raises
        ------
        MaterialError
            If the window holds no data (``lo >= hi`` after clipping).
        """
        rlo, rhi = self.wavelength_range
        lo = rlo if lo is None else max(lo, rlo)
        hi = rhi if hi is None else min(hi, rhi)
        if lo >= hi:
            raise MaterialError(f"{self.path}: no data between the requested limits")
        if wavelengths is not None:
            return np.asarray(wavelengths, dtype=float)
        if step is None:
            native = self.native_wavelengths()
            if native is not None:
                return native[(native >= lo) & (native <= hi)]
            step = 1e-9
        start = np.ceil(lo / step - 1e-9) * step
        return np.arange(start, hi + step * 1e-6, step)

    def to_material(self, name: str | None = None, **grid_kwargs) -> TabulatedMaterial:
        """An optiTMM tabulated material, tabulated on :meth:`grid`.

        Parameters
        ----------
        name : str, optional
            Material name. Default: the catalog id with ``/`` replaced by ``_``
            (e.g. ``main_Si_Schinke``), else the stem of the data path.
        **grid_kwargs
            Passed to :meth:`grid` (``wavelengths``, ``step``, ``lo``, ``hi``).

        Returns
        -------
        material : ~optitmm.materials.TabulatedMaterial
            Without extrapolation; its source is
            ``refractiveindex.info:<data path>``.
        """
        wl = self.grid(**grid_kwargs)
        nk = self.nk(wl)
        label = name or (self.catalog.id.replace("/", "_") if self.catalog else Path(self.path).stem)
        return TabulatedMaterial(label, wl, nk.real, nk.imag, False, f"refractiveindex.info:{self.path}")

    def save(self, path, **grid_kwargs) -> Path:
        """Write ``lambda n k`` (m) in SIMsalabim format on :meth:`grid`.

        Parent directories are created as needed.

        Parameters
        ----------
        path : str or os.PathLike
            Output nk file, e.g. ``nk_<name>.txt``.
        **grid_kwargs
            Passed to :meth:`grid` (``wavelengths``, ``step``, ``lo``, ``hi``).

        Returns
        -------
        path : pathlib.Path
            The path written.
        """
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        wl = self.grid(**grid_kwargs)
        write_nk_file(path, wl, self.nk(wl))
        return path

    def citation(self) -> str:
        """Reference(s) as plain text.

        Returns
        -------
        references : str
            The entry's references (``""`` if none).
        """
        return self.references


def parse_entry(text: str, path: str = "", catalog: CatalogEntry | None = None) -> Entry:
    """Parse the YAML text of a database entry.

    Tabulated wavelengths are sorted and converted from µm to m.

    Parameters
    ----------
    text : str
        YAML text of the entry.
    path : str, optional
        Data path of the entry, used in error messages and stored on the
        result. Default ``""``.
    catalog : CatalogEntry, optional
        Catalog page the entry belongs to, stored on the result.

    Returns
    -------
    entry : Entry
        The parsed entry, with references and comments as plain text.

    Raises
    ------
    MaterialError
        If a DATA block has an unknown type or there are no DATA blocks.
    """
    doc = yaml.safe_load(text) or {}
    parts = []
    for block in doc.get("DATA") or []:
        kind = str(block.get("type", "")).strip()
        if kind.startswith("tabulated"):
            gives = kind.split()[1]
            if gives not in ("nk", "n", "k"):
                raise MaterialError(f"{path}: unknown data type {kind!r}")
            rows = np.array([[float(v) for v in ln.split()] for ln in str(block["data"]).strip().splitlines()
                             if ln.strip()])
            order = np.argsort(rows[:, 0])
            wl = rows[order, 0] * UM
            parts.append(_Part(gives, wl[0], wl[-1], wl, rows[order, 1:]))
        elif kind.startswith("formula"):
            number = int(kind.split()[1])
            lo, hi = (float(v) * UM for v in str(block["wavelength_range"]).split())
            coeffs = np.array([float(v) for v in str(block["coefficients"]).split()])
            parts.append(_Part("n", lo, hi, formula=number, coefficients=coeffs))
        else:
            raise MaterialError(f"{path}: unknown data type {kind!r}")
    if not parts:
        raise MaterialError(f"{path}: no DATA blocks")
    return Entry(path, parts, _clean(doc.get("REFERENCES")), _clean(doc.get("COMMENTS")),
                 dict(doc.get("CONDITIONS") or {}), catalog)


def fetch(entry: CatalogEntry | str, cache_dir=None, refresh: bool = False) -> Entry:
    """Download (or read from the cache) and parse an entry.

    Parameters
    ----------
    entry : CatalogEntry or str
        A :class:`CatalogEntry`, an id ``shelf/book/page`` such as
        ``main/Si/Schinke`` (looked up in the catalog, see :func:`load_catalog`),
        or a data path ending in ``.yml`` such as ``main/Si/nk/Schinke.yml``.
    cache_dir : str or os.PathLike, optional
        Cache directory. Default is :func:`default_cache_dir`.
    refresh : bool, optional
        Download again (catalog and entry) even if cached. Default is False.

    Returns
    -------
    entry : Entry
        The parsed entry; ``catalog`` is set unless a data path was given.

    Raises
    ------
    MaterialError
        If the id is not in the catalog, a download fails or the entry cannot
        be parsed.
    """
    if isinstance(entry, str) and not entry.endswith(".yml"):
        entry = find(load_catalog(cache_dir, refresh), entry)
    cat = entry if isinstance(entry, CatalogEntry) else None
    rel = cat.data if cat else str(entry)
    return parse_entry(_download(f"data/{rel}", cache_dir, refresh), rel, cat)
