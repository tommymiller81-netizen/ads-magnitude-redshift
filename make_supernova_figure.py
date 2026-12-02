"""
Type Ia supernovae against redshift-distance relations (the standard-candle test of the paper).

Data: Pantheon+SH0ES.dat from the Pantheon+ release (Scolnic et al. 2022, ApJ 938, 113),
https://github.com/PantheonPlusSH0ES/DataRelease, folder Pantheon+_Data/4_DISTANCES_AND_COVAR;
downloaded next to this script if it is not there. Light curves with zHD > 0.01 that are not
Cepheid calibrators.

Relations, each with one free constant (the weighted mean offset; weights from m_b_corr_err_DIAG):
    de Sitter   D_L = R [1 - (1+z)^-2]^(1/2)     (eq. dS_DL of the paper)
    Hubble      D_L = c z / H0                   (q0 = 1)
    flat LCDM   D_L = (1+z) (c/H0) int_0^z dz' / [0.3 (1+z')^3 + 0.7]^(1/2)
Magnitudes: m_b_corr (standardized peak magnitude); mB (raw peak magnitude, no correction for
light-curve width, color or selection) for the slope check.

Outputs: supernova_magnitude_redshift (.pdf for JHEP, .png preview) and supernova_stats.txt.
Usage:  python make_supernova_figure.py
Requires: numpy, pandas, scipy, matplotlib (house style from make_figure.py).
"""
import os, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np, pandas as pd
import matplotlib.pyplot as plt
from matplotlib.ticker import FuncFormatter
from scipy.integrate import quad
import make_figure  # noqa: F401  (house style)

HERE = os.path.dirname(os.path.abspath(__file__))
ZMIN, OMEGA_M = 0.01, 0.3
BLUE, VERMILION, GREEN = "#0072B2", "#D55E00", "#009E73"

r1 = lambda z: np.sqrt(1 - (1 + np.asarray(z, float)) ** -2)
lcdm = lambda z: np.array([(1 + x) * quad(lambda t: 1 / np.sqrt(OMEGA_M * (1 + t) ** 3 + 1 - OMEGA_M), 0, x)[0] for x in np.atleast_1d(z)])
LAWS = [("de Sitter", "de Sitter relation", r1, GREEN, "-"),
        ("Hubble", r"Hubble relation, $q_0$ = 1", lambda z: np.asarray(z, float), VERMILION, (0, (4, 2))),
        ("LCDM", r"flat $\Lambda$CDM", lcdm, BLUE, (0, (1, 1.5)))]


URL = ("https://raw.githubusercontent.com/PantheonPlusSH0ES/DataRelease/main/"
       "Pantheon%2B_Data/4_DISTANCES_AND_COVAR/Pantheon%2BSH0ES.dat")


def load():
    path = os.path.join(HERE, "Pantheon+SH0ES.dat")
    if not os.path.exists(path):                            # 0.6 MB, public
        import urllib.request
        urllib.request.urlretrieve(URL, path)
    sn = pd.read_csv(path, sep=r"\s+")
    return sn, sn[(sn.IS_CALIBRATOR == 0) & (sn.zHD > ZMIN)].copy()


def fit(z, m, e, f):
    mu = 5 * np.log10(f(z)); w = 1 / e ** 2
    off = np.sum(w * (m - mu)) / np.sum(w); res = m - mu - off
    return off, res, np.sqrt(np.mean(res ** 2)), np.sum((res / e) ** 2) / (len(z) - 1)


def statistics(sn, d):
    z, m, e, mraw = d.zHD.values, d.m_b_corr.values, d.m_b_corr_err_DIAG.values, d.mB.values
    L = [f"light curves in the table {len(sn)}; used (not calibrators, z > {ZMIN}) {len(d)}; z from {z.min():.4f} to {z.max():.3f}"]
    L.append(f"years of peak brightness (from PKMJD): {int(1858.874 + d.PKMJD.min() / 365.2425)} to {int(1858.874 + d.PKMJD.max() / 365.2425)}")
    for name, _, f, _, _ in LAWS:
        _, _, rms, c2 = fit(z, m, e, f); L.append(f"  {name:10s} all z: rms {rms:.2f} mag, chi2/dof {c2:.1f}")
    for n in (0.5, 1, 2):                                   # factors of (1+z) in the de Sitter luminosity distance
        _, _, rms, c2 = fit(z, m, e, lambda x: r1(x) * (1 + x) ** n)
        L.append(f"  de Sitter x (1+z)^{n:g} all z: rms {rms:.2f} mag, chi2/dof {c2:.1f}")
    lo = z < 0.1
    L.append(f"slope of m on log10 z, {ZMIN} < z < 0.1 (n = {lo.sum()}): standardized {np.polyfit(np.log10(z[lo]), m[lo], 1, w=1 / e[lo])[0]:.2f}, raw peak {np.polyfit(np.log10(z[lo]), mraw[lo], 1)[0]:.2f}")
    a, b = (z > 0.01) & (z < 0.0125), (z > 0.08) & (z < 0.125)
    za, zb = np.median(z[a]), np.median(z[b]); dobs = np.median(m[b]) - np.median(m[a])
    L.append(f"medians at z = {za:.4f} (n = {a.sum()}) and z = {zb:.4f} (n = {b.sum()}): observed fading {dobs:.2f} mag; "
             f"de Sitter {5 * np.log10(r1(zb) / r1(za)):.2f}; Hubble {5 * np.log10(zb / za):.2f}; "
             f"change of de Sitter absolute magnitude {dobs - 5 * np.log10(r1(zb) / r1(za)):.2f} mag")
    L.append(f"de Sitter relation, local slope d(5 log10 D_L)/d log10 z: {5 * np.polyfit(np.log10([0.01, 0.1]), np.log10(r1([0.01, 0.1])), 1)[0]:.2f} between z = 0.01 and 0.1")
    return "\n".join(L)


def figure(d):
    # One panel with the axes, panel size, line styles and colors of each panel of the redshift
    # figure (make_density_map.py): log10 z on XLIM; M = m_b_corr - 5 log10 D_L(z) for each relation,
    # relative to its overall median, on -10..+12 mag, magnitudes increasing upward. Solid lines are
    # running medians (40 light curves per window, half overlapping), dashed lines the 16th and 84th
    # percentiles (not drawn for flat LCDM, which lies on the Hubble relation).
    from matplotlib.lines import Line2D
    from matplotlib.ticker import FixedLocator, MultipleLocator
    from matplotlib.offsetbox import AnchoredOffsetbox, HPacker, TextArea
    from make_figure import XLIM, neg
    EDGE = {"de Sitter": "#00664a", "Hubble": "#9b4a7e", "LCDM": BLUE}   # line colors of the redshift figure
    z, m = d.zHD.values, d.m_b_corr.values
    order = np.argsort(z); lz = np.log10(z)[order]
    f1, a1 = plt.subplots(3, 1, figsize=(5.8, 6.9), sharex=True, gridspec_kw=dict(hspace=0.62))
    p = a1[0].get_position(); W, H, L = p.width * 5.8, p.height * 6.9, p.x0 * 5.8; plt.close(f1)
    B, T = 0.95, 0.40; FH = B + H + T                                    # same panel size in inches
    fig = plt.figure(figsize=(5.8, FH)); ax = fig.add_axes([L / 5.8, B / FH, W / 5.8, H / FH])
    nb = 40; idx = range(0, len(z) - nb, nb // 2)
    xs = np.array([np.median(lz[i:i + nb]) for i in idx]); span = {}
    for key, _, f, _, _ in LAWS:
        M = m - 5 * np.log10(f(z)); M = (M - np.median(M))[order]
        med = np.array([np.median(M[i:i + nb]) for i in idx])
        ax.plot(xs, med, color=EDGE[key], lw=1.3, ls="-" if key != "LCDM" else (0, (1, 1.5)), zorder=5)
        span[key] = float(med.max() - med.min())
    ax.axhline(0, color="0.15", lw=0.7, ls=(0, (1, 1.6)), zorder=4)
    ax.set_xlim(*XLIM); ax.set_ylim(-10.0, 12.0)
    ax.yaxis.set_major_locator(FixedLocator([-8, -4, 0, 4, 8])); ax.yaxis.set_minor_locator(MultipleLocator(1))
    ax.yaxis.set_major_formatter(FuncFormatter(lambda v, _: neg(f"{v:+.0f}") if v else "0"))
    ax.xaxis.set_major_locator(MultipleLocator(0.5)); ax.xaxis.set_minor_locator(MultipleLocator(0.25))
    ax.set_ylabel(r"$M - M_{\rm median}$ (mag)"); ax.set_xlabel(r"$\log_{10} z$")
    for x in np.arange(-2.5, 0.5 + 1e-9, 0.25):                         # N row, as in the redshift figure
        n = int(((lz >= x - 0.125) & (lz < x + 0.125)).sum())
        if n:
            ax.text(x, 1.015, str(n) if n < 1000 else f"{n / 1e3:.1f}k", transform=ax.get_xaxis_transform(),
                    ha="center", va="bottom", fontsize=7, color="0.4")
    ax.text(-0.012, 1.015, "N", transform=ax.transAxes, ha="right", va="bottom", fontsize=7, color="0.4")
    y0, y1 = (int(1858.874 + v / 365.2425) for v in (d.PKMJD.min(), d.PKMJD.max()))   # years of the first and last peak
    ax.set_title(rf"$\mathbf{{SN\ Ia}}$ ({y0}" + "\u2013" + f"{y1})", loc="left", pad=15)
    parts = [("medians span ", "0.35"), (f"de Sitter {span['de Sitter']:.1f} mag", EDGE["de Sitter"]),
             (", ", "0.35"), (f"Hubble {span['Hubble']:.1f} mag", EDGE["Hubble"])]
    box = HPacker(children=[TextArea(t, textprops=dict(color=c, fontsize=8)) for t, c in parts], align="baseline", pad=0, sep=0)
    ax.add_artist(AnchoredOffsetbox(loc="lower right", child=box, pad=0, borderpad=0, frameon=False,
                                    bbox_to_anchor=(1.0, 1.115), bbox_transform=ax.transAxes))
    handles = [Line2D([0], [0], color=EDGE["de Sitter"], lw=1.3, label="de Sitter"),
               Line2D([0], [0], color=EDGE["Hubble"], lw=1.3, label="Hubble"),
               Line2D([0], [0], color=EDGE["LCDM"], lw=1.3, ls=(0, (1, 1.5)), label=r"flat $\Lambda$CDM"),
               Line2D([0], [0], color="0.15", lw=0.7, ls=(0, (1, 1.6)), label="overall median")]
    ax.legend(handles=handles, loc="upper center", ncol=4, bbox_to_anchor=(0.5, -0.30), handlelength=1.6, columnspacing=1.4)
    fig.patch.set_edgecolor(fig.patch.get_facecolor())
    for a_ in fig.axes:
        a_.patch.set_edgecolor(a_.patch.get_facecolor())
    return fig


if __name__ == "__main__":
    sn, d = load()
    txt = statistics(sn, d); open(os.path.join(HERE, "supernova_stats.txt"), "w").write(txt + "\n"); print(txt)
    fig = figure(d); out = os.path.join(HERE, "supernova_magnitude_redshift")
    fig.savefig(out + ".pdf"); fig.savefig(out + ".png", dpi=300)
