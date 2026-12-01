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
    z, m, e = d.zHD.values, d.m_b_corr.values, d.m_b_corr_err_DIAG.values
    zz = np.logspace(np.log10(ZMIN), np.log10(2.3), 300); order = np.argsort(z)
    fig, (ax, axr) = plt.subplots(2, 1, figsize=(4.8, 4.2), sharex=True, gridspec_kw=dict(height_ratios=[2.2, 1], hspace=0.08))
    ax.plot(z, m, ".", ms=2.2, color="0.55", mec="none", zorder=1, label="Type Ia supernovae")
    for _, label, f, col, ls in LAWS:
        off, res, _, _ = fit(z, m, e, f)
        ax.plot(zz, 5 * np.log10(f(zz)) + off, color=col, ls=ls, lw=1.5, zorder=3, label=label)
        zs, rs, nb = z[order], res[order], 40
        axr.plot([np.median(zs[i:i + nb]) for i in range(0, len(zs) - nb, nb // 2)],
                 [np.median(rs[i:i + nb]) for i in range(0, len(zs) - nb, nb // 2)], color=col, ls=ls, lw=1.5)
    axr.axhline(0, color="0.3", lw=0.6)
    ax.set_xscale("log"); ax.set_xlim(ZMIN, 2.4); axr.set_ylim(-4.2, 2.2)
    ax.xaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:g}"))
    ax.set_ylabel("peak magnitude"); axr.set_ylabel("data minus relation\n(mag)"); axr.set_xlabel("redshift $z$")
    h, l = ax.get_legend_handles_labels()
    fig.legend(h, l, loc="upper center", bbox_to_anchor=(0.52, 0.03), ncol=2, fontsize=7.5, handlelength=2.2, columnspacing=1.2)
    fig.patch.set_edgecolor(fig.patch.get_facecolor())
    for a_ in fig.axes:
        a_.patch.set_edgecolor(a_.patch.get_facecolor())
    return fig


if __name__ == "__main__":
    sn, d = load()
    txt = statistics(sn, d); open(os.path.join(HERE, "supernova_stats.txt"), "w").write(txt + "\n"); print(txt)
    fig = figure(d); out = os.path.join(HERE, "supernova_magnitude_redshift")
    fig.savefig(out + ".pdf"); fig.savefig(out + ".png", dpi=300)
