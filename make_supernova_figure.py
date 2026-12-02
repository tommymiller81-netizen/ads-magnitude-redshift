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
    # One panel built like each panel of the redshift figure (make_density_map.py), with the same
    # axes, panel size, colors, header and legend: M = m_b_corr - 5 log10 D_L(z) for each relation,
    # relative to its overall median, magnitudes increasing upward. Color depth is the density of
    # light curves in magnitude at each log10 z for the de Sitter and Hubble relations (cond_map of
    # make_density_map.py, with windows of at least NB light curves and a magnitude smoothing of
    # SY_SN), drawn only over the redshifts that have data. Solid lines are running medians of NB
    # light curves (windows half overlapping) and dashed lines the 16th and 84th percentiles of the
    # same windows, taken from the data without smoothing. Flat LCDM is drawn as a median line only.
    from matplotlib.lines import Line2D
    from matplotlib.patches import Patch
    from matplotlib.ticker import FixedLocator
    import make_density_map as dm
    from make_figure import XLIM, neg
    NB, SY_SN = 40, 0.05
    EDGE = {"de Sitter": dm.EDGE["ds"], "Hubble": dm.EDGE["h"], "LCDM": BLUE}
    z, m = d.zHD.values, d.m_b_corr.values
    order = np.argsort(z); lz = np.log10(z)[order]
    f1, a1 = plt.subplots(3, 1, figsize=(5.8, 6.9), sharex=True, gridspec_kw=dict(hspace=0.62))
    p = a1[0].get_position(); W, H, L = p.width * 5.8, p.height * 6.9, p.x0 * 5.8; plt.close(f1)
    B, T = 0.95, 0.40; FH = B + H + T                                    # same panel size in inches
    fig = plt.figure(figsize=(5.8, FH)); ax = fig.add_axes([L / 5.8, B / FH, W / 5.8, H / FH])
    Mrel = {}
    for key, _, f, _, _ in LAWS:
        M = m - 5 * np.log10(f(z)); Mrel[key] = (M - np.median(M))[order]
    keep = (dm.NMIN, dm.SY0, dm.NREF); dm.NMIN, dm.SY0, dm.NREF = NB, SY_SN, 5 * NB   # as the redshift figure, scaled to this sample
    try:
        maps = {k: dm.cond_map(lz, Mrel[k]) for k in ("de Sitter", "Hubble")}
    finally:
        dm.NMIN, dm.SY0, dm.NREF = keep
    idx = list(range(0, len(z) - NB, NB // 2))                           # windows of NB light curves, half overlapping
    xs = np.array([np.median(lz[i:i + NB]) for i in idx])
    xc = maps["de Sitter"][0]; cv = (xc >= xs.min()) & (xc <= xs.max())  # density drawn over the range of the medians
    yc = 0.5 * (dm.YB[1:] + dm.YB[:-1]); rv = (yc >= dm.YLIM[0] - 1) & (yc <= dm.YLIM[1] + 1)
    dm.image(ax, xc[cv], dm.blend(maps["de Sitter"][1][cv][:, rv], maps["Hubble"][1][cv][:, rv]), yc, rv)
    span = {}
    for key in ("Hubble", "de Sitter", "LCDM"):
        q = np.array([np.percentile(Mrel[key][i:i + NB], [16, 50, 84]) for i in idx])
        ax.plot(xs, q[:, 1], color=EDGE[key], lw=1.3, ls="-" if key != "LCDM" else (0, (1, 1.5)), zorder=5)
        if key != "LCDM":
            for j in (0, 2):
                ax.plot(xs, q[:, j], color=EDGE[key], lw=0.55, ls=(0, (3, 1.5)), zorder=5)
        span[key] = float(q[:, 1].max() - q[:, 1].min())
    figure.info = (f"running medians of {NB} light curves: {len(idx)} windows, median log10 z from {xs.min():.2f} to {xs.max():.2f} "
                   f"(z from {10 ** xs.min():.3f} to {10 ** xs.max():.2f}); median spans: " + ", ".join(f"{k} {v:.1f} mag" for k, v in span.items()))
    ax.axhline(0, color="0.15", lw=0.7, ls=(0, (1, 1.6)), zorder=4)
    kf = dm.kfmt; dm.kfmt = lambda n: kf(n) if n else ""                # no label where there are no light curves
    try:
        dm.frame(ax, lz, dm.YLIM, FixedLocator([-8, -4, 0, 4, 8]), lambda v, _: neg(f"{v:+.0f}") if v else "0",
                 r"$M - M_{\rm median}$ (mag)")
    finally:
        dm.kfmt = kf
    ax.set_xlabel(r"$\log_{10} z$")
    y0, y1 = (int(1858.874 + v / 365.2425) for v in (d.PKMJD.min(), d.PKMJD.max()))   # years of the first and last peak
    dm.header(ax, "", r"SN\ Ia", f"{y0}\u2013{y1}", [("medians span ", "0.35"), (f"de Sitter {span['de Sitter']:.1f} mag", EDGE["de Sitter"]),
                                                    (", ", "0.35"), (f"Hubble {span['Hubble']:.1f} mag", EDGE["Hubble"])])
    sw = {k: tuple(dm.blend(np.array([[a]]), np.array([[b]]))[0, 0]) for k, (a, b) in
          {"ds": (1.0, 0.0), "h": (0.0, 1.0), "both": (1.0, 1.0)}.items()}
    handles = [Patch(facecolor=sw[k], edgecolor=sw[k], lw=0.0, label=lab) for k, lab in
               (("ds", "de Sitter"), ("h", "Hubble"), ("both", "both"))] + \
              [Line2D([0], [0], color=EDGE["LCDM"], lw=1.3, ls=(0, (1, 1.5)), label=r"flat $\Lambda$CDM"),
               Line2D([0], [0], color="0.15", lw=1.3, label="running median"),
               Line2D([0], [0], color="0.15", lw=0.7, ls=(0, (1, 1.6)), label="overall median"),
               Line2D([0], [0], color="0.15", lw=0.55, ls=(0, (3, 1.5)), label="16th and 84th percentiles")]
    ax.legend(handles=handles, loc="upper center", ncol=4, bbox_to_anchor=(0.5, -0.30), handlelength=1.6, columnspacing=1.2)
    fig.patch.set_edgecolor(fig.patch.get_facecolor())
    for a_ in fig.axes:
        a_.patch.set_edgecolor(a_.patch.get_facecolor())
    return fig


if __name__ == "__main__":
    sn, d = load()
    txt = statistics(sn, d); open(os.path.join(HERE, "supernova_stats.txt"), "w").write(txt + "\n"); print(txt)
    fig = figure(d); print(figure.info); out = os.path.join(HERE, "supernova_magnitude_redshift")
    fig.savefig(out + ".pdf", dpi=400); fig.savefig(out + ".png", dpi=300)
