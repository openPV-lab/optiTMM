# Data

## `simsalabim/`

Copied unchanged from the `Data/` folder of [SIMsalabim](https://github.com/kostergroup/SIMsalabim), commit `cb60f4d` (2026-10-21). It contains n,k files in SIMsalabim format (`lambda n k`, wavelength in m) and the AM1.5G spectrum (`lambda I`, W m⁻² m⁻¹). SIMsalabim is distributed under the GNU LGPL v3. Please cite the original sources of each n,k data set, which are listed in [`simsalabim/Biblio_info_to_cite.txt`](simsalabim/Biblio_info_to_cite.txt).

## `nkfinder/`

Input data from [NKFinder](https://github.com/RobinKerremans/NKFinder), commit `d934828` (GNU GPL v3):

* `PCE12_IT4F_1_T.csv`, `PCE12_IT4F_2_T.csv`: transmittance (in %, wavelength in nm) of two PCE12:IT-4F films of different thickness on glass. These are NKFinder's `PCE12 IT4F 1.csv` and `PCE12 IT4F 2.csv`, renamed.
* `nk_Glass_AA.txt`: the `Glass_AA` columns of NKFinder's `Optical_Constants.xls`, converted to SIMsalabim format (wavelength in m).
* `nk_PCE12IT4F.txt`: n,k extracted from these spectra by `notebooks/02_nkfinder_style_inversion.ipynb`.

Reference: R. Kerremans, C. Kaiser, W. Li, N. Zarrabi, P. Meredith, A. Armin, "The Optical Constants of Solution-Processed Semiconductors—New Challenges with Perovskites and Non-Fullerene Acceptors", *Adv. Optical Mater.* 2020, 2000319. https://doi.org/10.1002/adom.202000319

## `refractiveindex/`

n,k from the [refractiveindex.info database](https://github.com/polyanskiy/refractiveindex.info-database) (public domain, CC0 1.0), fetched and converted to SIMsalabim format by `notebooks/05_refractiveindex_info.ipynb` with `optitmm.refractiveindex`. The values are on a uniform 1 nm grid inside each source's wavelength range, with no extrapolation. [`refractiveindex/SOURCES.md`](refractiveindex/SOURCES.md) lists each file's database entry and its original references; cite those, and M. N. Polyanskiy, "Refractiveindex.info database of optical constants", *Sci. Data* **11**, 94 (2024).
