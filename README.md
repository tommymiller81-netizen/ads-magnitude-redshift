# Magnitude–redshift data selection: CfA, SDSS and DESI DR1

[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.23587580.svg)](https://doi.org/10.5281/zenodo.23587580)

This repository reproduces the data selection, absolute-magnitude statistics and
comparison figures in T. Miller, *De Sitter reconsidered: redshift and rotation* (2026), prepared for submission to JHEP. It compares the Hubble relation
(q₀ = 1) with the de Sitter magnitude–redshift relation (appendix C of the paper) in three samples observed about a decade apart: the CfA Redshift Catalogue with the Hewitt & Burbidge quasar catalog (observations to 1995), SDSS-I/II (2000–2008) and DESI DR1 (2021–2022). The de Sitter relation used here is eq. (7) of Miller & Miller (1995), Ap&SS 227, 53. The repository also holds the scripts for the paper's supernova comparison (section 5), rotation-curve fits (section 6) comparison of the redshift-cutoff prediction with quasars and strong radio sources (section 7) and the test of the rotation term in galaxy clusters (section 8).

| Script | Reproduces | Run time |
|---|---|---|
| `cfa_hb_selection.py` | CfA + Hewitt & Burbidge sample and its statistics, with the values of Miller & Miller (1995) for comparison | <1 min (includes a 7 MB download) |
| `sdss_legacy_selection.py` | SDSS-I/II sample and its statistics | ~10 min (includes a 1.7 GB download) |
| `desi_bright_selection.py` | DESI DR1 bright-time sample and its statistics | ~10 min (`--test`: 1% slice) |
| `make_density_map.py` | the paper's figures: the distribution of absolute magnitude at each redshift (de Sitter and Hubble, each relative to its overall median) and, for the appendix, of apparent magnitude; CfA, SDSS and DESI; PDF and PNG. It also prints the paper's table (medians, spans of the running medians, slopes) and the q₀ check | ~1 min |
| `make_cutoff_figures.py` | the redshift-cutoff figure (predicted dN/dz for a uniform population in the static de Sitter metric, normalized to unit area) and the appendix A figure of volume, surface area and circumference against each radial coordinate; PDF and PNG; no data needed | seconds |
| `make_supernova_figure.py` | the supernova figure: absolute magnitudes of Pantheon+ Type Ia supernovae under the de Sitter relation, the Hubble relation (q₀ = 1) and flat ΛCDM, each relative to its overall median, on the axes of the redshift figure; PDF and PNG. It prints the numbers quoted in the paper's "Standard candles" subsection | seconds (includes a 0.6 MB download) |
| `make_rotation_figures.py` | the rotation section: fits of an anti-de Sitter term to the 175 SPARC rotation curves, the paper's rotation table, two figures and seven pages of all fits with a picture of each galaxy (appendix C); PDF and PNG; `sparc_rotation_fits.csv` and `sparc_rotation_stats.txt` | ~1 min |
| `cutoff_data.py` | the cutoff comparison figure: redshift distributions of SDSS quasars and of the radio-selected Parkes, 2-Jy and 3CRR samples against the predicted curve (section 7); PDF and PNG; `cutoff_data_stats.txt` | seconds (includes 8 MB of downloads) |
| `cluster_test.py` | the cluster section: the radius R for which the term of the rotation section supplies the mass of a galaxy cluster not supplied by gas and stars, for the 12 X-COP clusters in `cluster_data_table.csv`; `cluster_stats.txt` and `cluster_implied_R.csv` | <1 s |
| `make_figure.py` | supplementary figures from earlier versions: joint distributions of absolute magnitude (with galaxy and quasar running medians) and of apparent magnitude; PDF and PNG | ~1 min |

## Quick start

```bash
pip install -r requirements.txt
python cfa_hb_selection.py             # writes cfa_hb_sample.csv.gz
python sdss_legacy_selection.py        # writes sdss_legacy_sample.csv.gz
python desi_bright_selection.py        # writes desi_dr1_main_bright_sample.csv.gz
python make_density_map.py             # writes density_map_cfa_sdss_desi and apparent_density_map_cfa_sdss_desi (.png/.pdf); prints the table
python make_cutoff_figures.py          # writes cutoff_number_redshift and volume_area_circumference (.png/.pdf)
python make_supernova_figure.py        # writes supernova_magnitude_redshift (.png/.pdf) and supernova_stats.txt; downloads Pantheon+SH0ES.dat
python fetch_ned_redshifts.py          # optional: refreshes sparc_ned_redshifts.csv from NED (about 3 min)
python fetch_galaxy_images.py          # optional: rebuilds galaxy_images.jpg and galaxy_images.csv from the sky surveys (about 5 min)
python make_rotation_figures.py        # needs the two SPARC files (section 6); writes rotation_examples, rotation_summary, rotation_thumbnails_1 to _7 (.png/.pdf), sparc_rotation_fits.csv, sparc_rotation_stats.txt
python cutoff_data.py                  # writes cutoff_data (.png/.pdf) and cutoff_data_stats.txt; downloads four VizieR tables (section 7)
python cluster_test.py                 # writes cluster_stats.txt and cluster_implied_R.csv from cluster_data_table.csv (section 8)
python make_figure.py                  # optional: supplementary figures absolute_magnitude_cfa_sdss_desi and apparent_magnitude_cfa_sdss_desi
```

All data are public, and no accounts are needed. Each script prints the sample size and the statistics, so they can be checked against the tables below. Tested with Python 3.11.17, numpy 2.4.6, pandas 2.3.3, matplotlib 3.11.2, astropy 8.0.2, scipy 1.17.1 and requests 2.34.2.

## 1. CfA Redshift Catalogue and Hewitt & Burbidge quasars (to 1995)

This sample rebuilds the one in Miller & Miller (1995), Ap&SS 227, 53, from the latest versions of its catalogs, which are on the CDS archive (`https://cdsarc.cds.unistra.fr/ftp/cats/`):

- **Galaxies.** The CfA Redshift Catalogue, Version June 1995 (Huchra, Geller, Clemens, Tokarz & Michel 1995; CDS VII/193). The files are `zcat.dat` (57,536 entries, heliocentric velocities cz) and `zbig.dat` (1,202 high-redshift objects).
- **Quasars.** A Revised and Updated Catalog of Quasi-Stellar Objects (Hewitt & Burbidge 1993, ApJS 87, 451; CDS VII/158), file `table1_1.dat.gz` (7,315 records, complete to 1992 December 31).

The 1995 paper used the 1990 CfA catalog, ZBIG (Huchra & Clemens 1991) and Hewitt & Burbidge (1989), which are not available in machine-readable form.

| Step | Selection |
|---|---|
| galaxies, `zcat.dat` | cz > 0 and a magnitude, z = cz/c ≤ 0.33 (c = 299,792.5 km/s, as in the catalog); 26,754 |
| galaxies, `zbig.dat` | z > 0.33 and a magnitude; 527 |
| | CfA type −9 (QSO/AGN) excluded from both, because the quasars come from Hewitt & Burbidge |
| quasars | emission redshift z > 0 and a magnitude V; 7,031 (14 BL Lac objects) |
| duplicates | galaxies within 30″ and \|Δz\| < 0.02 of a Hewitt & Burbidge quasar are removed (73 zcat, 56 zbig) |
| quality cut | blue-band galaxy magnitudes only (below); removes 3,054 galaxies |

The sample contains **31,129** objects (24,098 galaxies and 7,031 quasars). The magnitude m is the CfA blue magnitude for galaxies and the Hewitt & Burbidge V magnitude (often a photographic magnitude) for quasars.

**Quality cut: blue-band magnitudes.** The CfA magnitude column is a blue magnitude, but some entries come from V, R or I photometry (source codes D, d, G, I, r, R, v, V, W) or have an unknown band (code 4, and blank codes in `zbig.dat`; in `zcat.dat` a blank code means B(0) of the First Reference Catalogue). Galaxies with these magnitudes are removed.

**Comparison with 1995.** The script prints the 1995 values next to its own. For all objects, the Hubble slope is −2.99 mag/dex with R² = 0.79 (1995: −3.0, R² = 0.81), and the de Sitter slope is +0.14 mag/dex with R² = 0.008 (1995: +0.076, R² = 0.0026). Before the blue-band cut, these are −2.92 and +0.20.

**Flux-limited core.** The 14,750 galaxies with Zwicky magnitudes (source codes 1 and H), the flux-limited CfA survey proper, have median z = 0.021. On their own they give a de Sitter slope of −1.76 mag/dex (R² = 0.29) and a Hubble slope of −4.32 (R² = 0.71). Within a flux-limited sample of this narrow redshift range, intrinsically brighter objects are seen to larger distances (Malmquist bias), which steepens both slopes. The script prints these values for reference.

## 2. SDSS-I/II (2000–2008)

**Spectra.** SDSS DR17 SkyServer (Abdurro'uf et al. 2022), `SpecObj` joined to `PhotoObj`, with `sciencePrimary = 1`, `zWarning = 0`, `z > 0`, class `GALAXY` or `QSO`, and `survey = 'sdss'`. This returns 936,278 spectra.

**Quasar redshifts.** These come from the DR16Q catalog (Lyke et al. 2020, ApJS 250, 8), file `DR16Q_v4.fits`, matched on (PLATE, MJD, FIBERID). The script checks the file's SHA-1 checksum after download.

- Matched spectra are quasars, with redshift `Z` from DR16Q.
- Unmatched `GALAXY` spectra are galaxies, with the SpecObj redshift.
- Unmatched `QSO` spectra are discarded.
- Finally, 0 < modelMag_r < 40 and redshift > 0 are required, and positive r-band flux, modelMag_r < 24.80 (quality cuts below).

The sample contains **921,067** objects (853,845 galaxies and 67,222 quasars).

## 3. DESI DR1, main survey, bright time (2021–2022)

The data are the DESI Data Release 1 redshift catalog (DESI Collaboration 2026, AJ 171, 285; arXiv:2503.14745), with the Legacy Surveys target photometry distributed with DR1. They are queried through the NOIRLab Astro Data Lab TAP service, `https://datalab.noirlab.edu/tap` (Nikutta et al. 2020).

```sql
SELECT z.targetid, z.z, z.spectype, p.flux_r, z.deltachi2
FROM desi_dr1.zpix AS z
JOIN desi_dr1.photometry AS p ON z.targetid = p.targetid
WHERE z.survey = 'main' AND z.program = 'bright'
  AND z.zcat_primary = 't' AND z.zwarn = 0
  AND z.spectype IN ('GALAXY','QSO')
  AND z.z > 0 AND p.flux_r > 0
```

| Cut | Purpose |
|---|---|
| `survey='main' AND program='bright'` | DESI main survey, bright-time program |
| `zcat_primary='t'` | one best spectrum per unique target |
| `zwarn=0` | DESI's flag for a redshift with no warnings |
| `spectype IN ('GALAXY','QSO')` | spectral class from the DESI pipeline (stars excluded) |
| `z>0`, `flux_r>0` | required to compute log z and m_r |

The query returns 6,015,420 objects. Galaxies must also pass the quality cuts below (`DELTACHI2 > 40` and z < 1.5); no other objects are removed. The sample contains **5,958,885** objects (5,890,529 galaxies and 68,356 quasars). The script splits the query into 100 equal slices of `random_id`, a uniform random column on [0, 100), purely to keep each download small.

## 4. Magnitudes and statistics

- m = m_r = 22.5 − 2.5 log₁₀(flux_r) for DESI (flux in nanomaggies, AB), m = modelMag_r for SDSS, and the catalog magnitudes for CfA (section 1). No extinction or K-correction is applied.
- de Sitter: M = m − 2.5 log₁₀[1 − (1+z)⁻²] + C_dS, with C_dS = −55.3
- Hubble (q₀ = 1): M = m − 5 log₁₀ z + C_H, with C_H = −43.0
- Other values of the constants shift every M by the same amount and do not change the spans, widths or slopes.
- Δ68 = P84 − P16, Δ95 = P97.5 − P2.5, Δ99.7 = P99.85 − P0.15. These use `numpy.percentile` with linear interpolation, over all objects pooled.
- The slope is an unweighted least-squares fit of M on log₁₀ z, with no clipping.
- The span is the difference between the largest and smallest values of the running median over −2.6 < log₁₀ z < 0.75; the overall median is taken over all objects of a sample.
- In the supplementary figures (`make_figure.py`), running medians use bins of 0.1 in log₁₀ z and need at least 100 galaxies or 100 quasars per bin.
- In the supplementary figures, shading is the fraction of each sample per cell, on one logarithmic scale for all panels; cells holding a single object are a fixed light gray. Magnitudes increase upward in all panels.
- The density maps plot each relation relative to its overall median (all objects), and m on its own scale. The density of M (or m) in each column of 0.01 in log₁₀ z is scaled to its maximum. Densities and percentiles use a Gaussian window in log₁₀ z with standard deviation 0.02, widened in steps up to 0.15 until it holds at least 400 objects (weighted by the window), and a Gaussian of 0.15 mag in magnitude, widened by (2000/N)^¼ where the weighted count N is below 2000. Only for CfA above log₁₀ z = 0.68 does the widest window hold fewer than 400 objects (at least 186). A short tick marks the log₁₀ z above which quasars are the majority (quasar fraction in bins of 0.02, smoothed with a Gaussian of 0.05): −0.57, −0.21 and −0.05 for CfA, SDSS and DESI. The appendix figure (one row of three panels) also marks the faint limits of the galaxy target selections: m = 15.7 for the Zwicky catalog (most CfA galaxy magnitudes), r = 17.77 for the SDSS main galaxy sample (Strauss et al. 2002, AJ 124, 1810) and r = 19.5 and 20.175 for the DESI Bright Galaxy Survey, bright and faint (Hahn et al. 2023, AJ 165, 253). These limits apply to extinction-corrected magnitudes (Petrosian for SDSS), so the observed edges lie about 0.1 mag fainter. The two colors are combined into opaque colors, so the PDFs contain no transparency.

Statistics printed by `make_density_map.py`:

| Sample | Quantity | Median [mag] | Span [mag] | Slope [mag/dex] |
|---|---|---|---|---|
| CfA + Hewitt & Burbidge | de Sitter M | −36.6 | 2.5 | +0.1 |
| CfA + Hewitt & Burbidge | Hubble M (q₀ = 1) | −19.9 | 10.4 | −3.0 |
| CfA + Hewitt & Burbidge | apparent m | 15.6 | 5.5 | +2.0 |
| SDSS-I/II | de Sitter M | −36.1 | 2.9 | +0.1 |
| SDSS-I/II | Hubble M (q₀ = 1) | −21.2 | 11.9 | −3.1 |
| SDSS-I/II | apparent m_r | 17.5 | 3.7 | +1.9 |
| DESI DR1 bright | de Sitter M | −34.8 | 4.0 | −0.4 |
| DESI DR1 bright | Hubble M (q₀ = 1) | −20.6 | 13.9 | −3.4 |
| DESI DR1 bright | apparent m_r | 19.3 | 2.2 | +1.6 |

The paper's table gives the spans and slopes only. The medians are printed for reference: they depend on the zero points C_dS = −55.3 (R = 1.17 × 10⁶ Mpc) and C_H = −43.0 (H₀ = 75 km/s/Mpc), which shift every magnitude by one constant and change none of the spans, slopes or figures.

All three samples are selected by apparent magnitude, so the running median of m provides a reference for those of M. For DESI, the script also prints the Hubble span and slope for q₀ = 0.5 (Mattig luminosity distance; 14.6 mag, −3.6) and flat ΛCDM with Ωm = 0.3 (15.5 mag, −3.9), against 13.9 mag and −3.4 for q₀ = 1; of the cases considered, q₀ = 1 gives the smallest span and the shallowest slope.

Supplementary statistics: full widths of the pooled distributions, printed by the selection scripts.

| Sample | Relation | Δ68 | Δ95 | Δ99.7 [mag] | Slope [mag/dex] |
|---|---|---|---|---|---|
| CfA + Hewitt & Burbidge | de Sitter | 2.3 | 5.2 | 8.8 | +0.1 |
| CfA + Hewitt & Burbidge | Hubble | 5.8 | 11.1 | 17.3 | −3.0 |
| CfA + Hewitt & Burbidge | apparent m (baseline) | 4.3 | 8.0 | 12.4 | +2.0 |
| SDSS-I/II | de Sitter | 1.4 | 3.3 | 7.6 | +0.1 |
| SDSS-I/II | Hubble | 2.2 | 6.7 | 12.5 | −3.1 |
| SDSS-I/II | apparent m_r (baseline) | 2.1 | 4.7 | 8.2 | +1.9 |
| DESI DR1 bright | de Sitter | 1.4 | 3.1 | 6.1 | −0.4 |
| DESI DR1 bright | Hubble | 2.0 | 4.5 | 10.8 | −3.4 |
| DESI DR1 bright | apparent m_r (baseline) | 1.6 | 3.5 | 5.7 | +1.6 |

All three samples are selected by apparent magnitude, so the spread of m provides a reference for the spread of M. The CfA sample combines catalogs with different magnitude limits and photometric systems; its spreads are wider than those of SDSS and DESI in all three rows.
For DESI, `desi_bright_selection.py` also prints the Hubble statistics for q₀ = 0.5 (2.0/4.6/11.2 mag)
and flat ΛCDM with Ωm = 0.3 (2.2/4.8/11.9 mag): smaller q₀ widens the Hubble distribution; of the cases considered,
q₀ = 1 gives the narrowest.

### Quality cuts

- **CfA: blue-band galaxy magnitudes** (section 1). This removes 3,054 galaxies.
- **SDSS: positive r-band flux.** SDSS magnitudes are asinh magnitudes (Lupton, Gunn & Szalay 1999), which stay finite at zero flux: in r, zero flux gives `modelMag_r` = 24.80 and negative flux gives fainter values. Requiring `modelMag_r` < 24.80 matches the DESI condition `flux_r > 0` and removes 504 objects (485 galaxies, 19 quasars), which would otherwise form faint diagonal sequences in the magnitude–redshift plane.
- **DESI galaxies: redshift quality.** Galaxies must satisfy DESI's redshift-success criterion for bright-time galaxies, `ZWARN = 0` and `DELTACHI2 > 40` (DESI Collaboration 2025, JCAP 07, 017), and z < 1.5 (Ratajczak et al. 2026, AJ 171, 71), which removes a pile-up below the z = 1.7 limit of the Redrock galaxy templates. Quasars are not cut. This removes 56,535 galaxies (0.94%): 51,735 with `DELTACHI2` ≤ 40 and 4,800 more at z ≥ 1.5.

All three selection scripts print the statistics before and after the cuts; the samples they write, and the figures, use the samples after the cuts.

| Before quality cuts | Relation | Δ68 | Δ95 | Δ99.7 [mag] | Slope [mag/dex] |
|---|---|---|---|---|---|
| CfA + Hewitt & Burbidge (34,183) | de Sitter | 2.3 | 5.4 | 8.9 | +0.2 |
| CfA + Hewitt & Burbidge | Hubble | 5.3 | 10.9 | 16.9 | −2.9 |
| SDSS-I/II (921,571) | de Sitter | 1.4 | 3.3 | 8.5 | +0.1 |
| SDSS-I/II | Hubble | 2.3 | 6.8 | 13.0 | −3.1 |
| DESI DR1 bright (6,015,420) | de Sitter | 1.4 | 3.2 | 6.3 | −0.5 |
| DESI DR1 bright | Hubble | 2.0 | 4.5 | 11.5 | −3.5 |

## 5. Type Ia supernovae (Pantheon+)

`make_supernova_figure.py` compares redshift–distance relations with Type Ia supernovae, whose peak magnitudes give relative distances without reference to redshift. It uses `Pantheon+SH0ES.dat` from the Pantheon+ release (Scolnic et al. 2022, ApJ 938, 113; `https://github.com/PantheonPlusSH0ES/DataRelease`, folder `Pantheon+_Data/4_DISTANCES_AND_COVAR`) and downloads the file if it is not next to the script. Of its 1,701 light curves, the 1,580 with `zHD` > 0.01 that are not Cepheid calibrators are used. Each relation gets one free constant (the weighted mean offset, with weights from `m_b_corr_err_DIAG`).

| Relation | rms about the relation [mag] | χ² per degree of freedom |
|---|---|---|
| de Sitter, D_L = R [1 − (1+z)⁻²]^½ | 1.88 | 70.2 |
| the same times (1+z)² | 1.19 | 28.5 |
| Hubble, q₀ = 1 | 0.28 | 1.5 |
| flat ΛCDM, Ω_m = 0.3 | 0.15 | 0.4 |

For 0.01 < z < 0.1 the slope of magnitude against log₁₀ z is 5.11 for the standardized magnitudes (`m_b_corr`) and 4.84 for the raw peak magnitudes (`mB`, no correction for light-curve width, color or selection). A redshift proportional to distance gives 5; the de Sitter relation gives 2.36 over this range.

## 6. Rotation curves (SPARC)

`make_rotation_figures.py` fits the 175 rotation curves of the SPARC database (Lelli, McGaugh & Schombert 2016, AJ 152, 157). Put `MassModels_Lelli2016c.mrt` and `SPARC_Lelli2016c.mrt`, from `https://astroweb.case.edu/SPARC/`, next to the script. The model adds components in quadrature,

    v² = V_gas|V_gas| + Υ (V_disk|V_disk| + 1.4 V_bul|V_bul|) + (c r / R)²,

with two free parameters per galaxy: the stellar mass-to-light ratio Υ at 3.6 µm and the galaxy's own radius R (λ = −3/R²). The weights are SPARC's velocity errors. The shape of a curve is set by its outer slope, d ln v / d ln r over the outer half of the points: rising (above 0.3; 32 galaxies), intermediate (0.1 to 0.3; 52), flat (−0.1 to 0.1; 67), falling (below −0.1; 20); four galaxies have too few points for a slope.

| Fit | Parameters per galaxy | Median χ² per degree of freedom | Galaxies below 1.5 |
|---|---|---|---|
| gas and stars alone | 1 | 11.5 | 25 |
| MOND, one constant for all galaxies | 1 | 3.08 | 51 |
| with the term, own R | 2 | 2.25 | 70 |
| with a pseudo-isothermal dark halo | 3 | 0.47 | 134 |

By shape, the medians with the term are 0.40 (rising), 1.92 (intermediate), 5.23 (flat) and 7.71 (falling). The fitted mass-to-light ratios have median 1.30 (16th–84th percentile 0.61–3.39); models of stellar populations give about 0.5. With its sign left free, λ comes out negative (the anti-de Sitter sign) in 165 galaxies and positive in 10. Ten fits have no term; counting their R as infinite, the fitted R has median 46 Mpc (16th–84th percentile 27–84 Mpc). The script also prints the R implied at each measured point and the fits with distance and inclination free.

The MOND fit uses v² = v_b² / (1 − exp(−√(g_b/a₀))), with v_b² the gas and stars of the equation above and g_b = v_b²/r (the function of McGaugh, Lelli & Schombert 2016, Phys. Rev. Lett. 117, 201101), and a₀ = 1.2 × 10⁻¹⁰ m s⁻² for all galaxies, so Υ is its only free parameter. By shape its medians are 2.54 (rising), 2.71 (intermediate), 4.04 (flat) and 7.44 (falling); its χ² per degree of freedom is below that of the term in 77 of the 175 galaxies; its fitted Υ has median 0.41 and is zero in 21 galaxies. Distances and inclinations are not adjusted. `thumbnail_figures(mond=True)` draws the MOND curve in each panel; the paper's figures do not show it.

Two further cases are reported in footnotes of the paper. With Υ limited to 0.2–0.8, the median χ² per degree of freedom is 8.44 with the term and 54.9 without it, the median R is 34 Mpc, and with its sign left free λ comes out negative in 171 galaxies. With one R for all galaxies (Υ free), the best R is 89 Mpc and the median χ² per degree of freedom is 6.94.

`rotation_thumbnails_1` to `_7` show every fit, 25 galaxies to a page, in order of redshift (lowest first). In these pages, in `rotation_examples` and in panel b of `rotation_summary` the horizontal axis is the angular radius, r/D with SPARC's distance D, in arcminutes. Each panel shows the measured speeds and the fit with the term; above it are a picture of the galaxy, its name and its redshift. χ² per degree of freedom of each fit is in `sparc_rotation_fits.csv` (column `chi2r_own`). `rotation_summary` is no longer used in the paper. `rotation_examples` shows a rising curve and a flat curve (UGC 4278 and UGC 8490) on one vertical scale and with no text in the panels, with the fit and the term in color and gas and stars in gray; their fitted values are in the paper's caption and in `sparc_rotation_stats.txt`. Each is the galaxy whose χ² per degree of freedom is closest to the median for its shape, among galaxies with SPARC's quality flag 1 and at least 15 points (`typical_examples()`); there is no limit on inclination. `thumbnail_figures(order="shape")` or `order="slope"` gives the pages grouped by curve shape or ordered by outer slope.

The pictures are made by `fetch_galaxy_images.py`, which writes `galaxy_images.jpg` (one sheet of 432 × 288 pixel tiles) and `galaxy_images.csv` (for each galaxy: its tile, the survey, the width of the picture on the sky, the position angle that was turned to the horizontal and where that angle came from). Both files are in the repository, so the figures can be made without the downloads. Each picture is centered on the galaxy, turned so that the major axis is horizontal, and cropped so that the galaxy fills a 3:2 frame; the brightness is set separately for each picture, and the bar in each gives the scale. Sizes and orientations are from HyperLEDA (`galaxy_hyperleda.csv`); where the catalog gives no angle, or one that differs by more than 20° from clearly elongated light, the angle is measured on the red plate of the Digitized Sky Survey (40 galaxies), and 11 nearly round galaxies are left north up. The pictures come from the first of these surveys that covers the whole frame: the Sloan Digital Sky Survey (127 galaxies), Pan-STARRS1 (38) and SkyMapper (10), through the hips2fits service of the Centre de Données astronomiques de Strasbourg. `galaxy_image_notes.csv` names another survey for seven galaxies whose first picture had a defect, and lists four pictures that still carry an artifact (NGC 2403, NGC 2841, NGC 6674, UGC 2885); these are marked with a dagger. No picture from the photographic Digitized Sky Survey is reproduced, because its license does not allow commercial use. The surveys ask for acknowledgments: SDSS (https://www.sdss.org/collaboration/), Pan-STARRS1 (https://panstarrs.stsci.edu), SkyMapper (https://skymapper.anu.edu.au/policies/).

The redshifts are from the NASA/IPAC Extragalactic Database (NED). `fetch_ned_redshifts.py` asks NED's name-lookup service for each of the 175 galaxies and writes `sparc_ned_redshifts.csv` (NED's preferred name, position, redshift, its uncertainty and reference code); a copy of that table, fetched on 2026-12-01, is in the repository, so the figures can be made without the lookup. The examples are UGC 12732 (rising), NGC 4183 (flat) and UGC 12506 (falling).

If `Pantheon+SH0ES.dat` is present (run `make_supernova_figure.py` first), the script also recomputes the 97 SPARC distances that were derived from redshift with the Hubble law, using the de Sitter relation calibrated on the 36 Cepheid host galaxies of that table (R = 253 Mpc), and refits: the median χ² per degree of freedom moves from 2.25 to 2.29 and the median R from 46 to 52 Mpc.

## 7. Redshift cutoff: quasars and strong radio sources

`cutoff_data.py` compares the redshift distribution that the static de Sitter metric predicts for a complete census of a uniform population (`make_cutoff_figures.py`) with four public samples, three of them selected by radio flux. The paper shows the result in its redshift-cutoff subsection. Survey samples are limited by apparent magnitude or flux, so the script uses the sources that stay above the survey limit over a whole redshift range under the paper's luminosity distance, D_L = r₁ (appendix C), with no K-correction. Within that range they form a complete sample under D_L = r₁. Their redshift distribution is compared with the predicted curve, whose amplitude is fitted to their number. In the two catalogs of strong radio sources (2-Jy, 3CRR), radio galaxies are used together with quasars, because these catalogs are selected by radio flux and the optical type of a source depends largely on the angle from which it is seen. The script downloads four tables from VizieR (about 8 MB) on the first run.

| Sample | Selection | Objects | Redshift range | Used | Median z, observed | Median z, predicted | Kolmogorov–Smirnov p |
|---|---|---|---|---|---|---|---|
| SDSS DR7, uniform selection (Shen et al. 2011) | 15 < i < 19.1 | quasars | 0.3–5 | 36,759 | 1.55 | 1.27 | < 10⁻¹⁰⁰ |
| Parkes quarter-jansky flat-spectrum sample (Jackson et al. 2002) | S(2.7 GHz) ≥ 0.25 Jy | quasars | 0.15–5 | 302 | 1.44 | 1.12 | 2 × 10⁻¹⁸ |
| 2-Jy sample (Wall & Peacock 1985) | S(2.7 GHz) ≥ 2 Jy | all sources | 0.05–3 | 57 | 0.97 | 0.86 | 0.026 |
| 3CRR (Laing, Riley & Longair 1983) | S(178 MHz) ≥ 10.9 Jy | all sources | 0.05–2.5 | 61 | 0.86 | 0.79 | 0.017 |

The last column is the probability of the observed redshifts under the predicted distribution. Only measured redshifts are used: 368 of the 441 Parkes quasars, 191 of the 233 2-Jy sources and 171 of the 173 3CRR sources have them. The Parkes sample is limited to quasars because most of its galaxies and BL Lac objects have no redshift; its range starts at z = 0.15 so that it includes 3C 273 (z = 0.158), which is also in the 2-Jy sample. These subsets are complete only if D_L = r₁; section 5 compares that relation with supernovae. All numbers are in `cutoff_data_stats.txt`.

## 8. Clusters of galaxies (X-COP)

`cluster_test.py` applies the term of section 6 to galaxy clusters. For each cluster it finds the radius R for which the term, (c r/R)², equals the part of G M(<r)/r that gas and stars do not supply:

R = c r^(3/2) / √[G M (1 − f_gas − f_star)].

The data are in `cluster_data_table.csv`. The test uses its 12 X-COP rows that have a gas fraction: radii and hydrostatic masses from Ettori et al. (2019, A&A 621, A39, Table 1) and gas fractions from Eckert et al. (2019, A&A 621, A40, Table 2), at r500 and r200, the radii inside which the mean density is 500 and 200 times the critical density (flat model, Ω_m = 0.3, H₀ = 70 km s⁻¹ Mpc⁻¹). The stellar fraction is the single value adopted by Eckert et al., 0.015. The other rows of the table (Vikhlinin et al. 2006 and the Coma cluster) are not used by the script.

Because r500 and r200 are defined by the mean density inside them, R at those radii equals (c/H) √[2/(Δ (1 − f_gas − f_star))] with Δ = 500 or 200; it depends on the cluster only through its gas fraction and redshift.

Results (`cluster_stats.txt`): gas and stars are a median 0.155 of the mass inside r500 and 0.164 inside r200; the median R is 286 Mpc at r500 (median 1.23 Mpc) and 453 Mpc at r200 (median 1.98 Mpc), against 46 Mpc for the rotation curves. The term must pull inward, as for galaxies.

The script also rescales the published values to de Sitter distances, D = R_dS √[1 − (1 + z)⁻²] with R_dS = 253 Mpc (the Cepheid calibration of section 6), in place of the angular-diameter distances of the published analysis. A radius and a hydrostatic mass scale with the distance, and a gas fraction with its 3/2 power. The distances fall to a median 0.34 of their published values and the median R to 92 Mpc and 145 Mpc. This is a rescaling of the published numbers, not a new analysis of the X-ray data, and the clusters (z = 0.047 to 0.091) lie beyond the redshifts of the calibration (z < 0.02).

## Citing this code

Please cite the Zenodo archive: T. Miller, *Magnitude–redshift analysis of CfA, SDSS and DESI galaxies and quasars*, Zenodo (2026), doi:[10.5281/zenodo.23587580](https://doi.org/10.5281/zenodo.23587580). This DOI always resolves to the latest version. Version v1.1.0 is doi:[10.5281/zenodo.23617979](https://doi.org/10.5281/zenodo.23617979); v1.0.0 is doi:[10.5281/zenodo.23587581](https://doi.org/10.5281/zenodo.23587581).

## Data credits

For the cutoff comparison, please cite Shen et al. (2011, ApJS 194, 45), Jackson et al. (2002, A&A 386, 97), Wall & Peacock (1985, MNRAS 216, 173) and Laing, Riley & Longair (1983, MNRAS 204, 151). For the supernova and rotation scripts, please cite Pantheon+ (Scolnic et al. 2022, ApJ 938, 113), the Cepheid distances of Riess et al. (2022, ApJL 934, L7) and SPARC (Lelli, McGaugh & Schombert 2016, AJ 152, 157). For the cluster test, please cite Ettori et al. (2019, A&A 621, A39) and Eckert et al. (2019, A&A 621, A40). When using these data, please cite the CfA Redshift Catalogue (Huchra et al. 1995, CDS VII/193) and its description (Huchra et al. 1992, Bull. Inf. CDS 41, 31), the Hewitt & Burbidge (1993) quasar catalog, SDSS DR17 (Abdurro'uf et al. 2022), DR16Q (Lyke et al. 2020), DESI DR1 (DESI Collaboration 2026) and Astro Data Lab (Nikutta et al. 2020).

## License

MIT; see `LICENSE`.
