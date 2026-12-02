"""
Redshift-cutoff comparison with quasars and strong radio sources (not in the paper).

The paper predicts that a complete census of a uniform population in de Sitter's static metric has
    dN/dz proportional to sqrt(z(z+2)) / (z+1)^3        (mode 0.22, median 1.48).
This script compares that curve with four public samples, three of them selected by radio flux. In the
two catalogs of strong radio sources (2-Jy, 3CRR) every source with a measured redshift is used, radio
galaxies as well as quasars: at low frequency a source is selected by its extended radio lobes, and its
optical type depends largely on viewing angle. The Parkes sample keeps quasars only, because most of its
galaxies and BL Lac objects have no redshift.

  SDSS    SDSS DR7 quasars, uniform selection (Shen et al. 2011; VizieR J/ApJS/194/45):
          15 < i < 19.1 (dereddened PSF magnitude), 0.3 < z < 5
  Parkes  Parkes quarter-jansky flat-spectrum sample (Jackson et al. 2002; J/A+A/386/97):
          S(2.7 GHz) >= 0.25 Jy, survey areas with a 0.25 Jy limit, quasars with measured redshifts
  2-Jy    Wall & Peacock (1985) 2-Jy sample (J/MNRAS/216/173): S(2.7 GHz) >= 2 Jy, all sources with
          measured (not estimated) redshifts
  3CRR    Laing, Riley & Longair (1983), 1992 update (J/MNRAS/204/151): S(178 MHz) >= 10.9 Jy, all sources
          with measured redshifts

Complete subsets. With the paper's luminosity distance D_L = r1, a source of de Sitter absolute
magnitude M (constant C_dS dropped) has apparent magnitude m = M + mu(z), mu(z) = 2.5 log10[1 - (1+z)^-2],
and mu rises with z toward 0. A quasar with M < m_faint - mu(z_b) is therefore brighter than the survey
limit at every z < z_b; for SDSS, M > m_bright - mu(z_a) also keeps it fainter than the bright limit for
z > z_a. Within [z_a, z_b] these quasars form a complete sample under D_L = r1, and their redshift
distribution must follow the curve above. The curve's one free number, its amplitude, is fitted to their
total count. For the radio samples m = -2.5 log10(S / S_limit), so m_faint = 0 and there is no bright
limit. No K-correction is applied, as elsewhere in the paper.

Usage:   python cutoff_data.py          (downloads four small VizieR tables on the first run)
Outputs: cutoff_data.pdf/.png, cutoff_data_stats.txt
"""
import os, sys, urllib.request
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np, pandas as pd
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
from matplotlib.offsetbox import AnchoredOffsetbox, HPacker, TextArea
from matplotlib.ticker import FixedLocator, FixedFormatter, NullLocator
from scipy import stats
import make_figure  # noqa: F401  (house style)

DS_LINE = "#00664a"                             # de Sitter: line color of the redshift figure
LINES = []


def log(s=""):
    print(s); LINES.append(s)


# ------------------------------------------------------------------ de Sitter relations (R drops out)
def mu(z):
    return 2.5 * np.log10(1.0 - (1.0 + np.asarray(z, float)) ** -2)


def dndz(z):
    z = np.asarray(z, float); return np.sqrt(z * (z + 2.0)) / (1.0 + z) ** 3


def n_below(z):
    z = np.asarray(z, float)
    return np.arctan(np.sqrt(z / (z + 2.0))) - np.sqrt(z * (z + 2.0)) / (2.0 * (z + 1.0) ** 2)


# ------------------------------------------------------------------ data
def fetch(fn, query):
    """Download a VizieR table as TSV (main CDS server first, then the CfA mirror) unless it is here."""
    if os.path.exists(fn):
        return fn
    for host in ("https://vizier.cds.unistra.fr", "https://vizier.cfa.harvard.edu"):
        try:
            urllib.request.urlretrieve(f"{host}/viz-bin/asu-tsv?{query}&-out.max=unlimited", fn)
            if open(fn, errors="replace").read(1) == "#":      # a VizieR TSV starts with comment lines
                return fn
            os.remove(fn); print(f"{host}: not a VizieR table")
        except Exception as e:
            print(f"{host}: {e}")
    raise RuntimeError(f"could not download {fn}")


def read_tsv(fn):
    """First table of a VizieR TSV file (header, units and dashes lines skipped)."""
    blocks, cur = [], []
    for line in open(fn, errors="replace"):
        if line.startswith("#"):
            continue
        if not line.strip():
            if cur:
                blocks.append(cur); cur = []
            continue
        cur.append(line.rstrip("\n"))
    if cur:
        blocks.append(cur)
    b = blocks[0]
    d = pd.DataFrame([r.split("\t") for r in b[3:]], columns=b[0].split("\t"))
    return d.apply(lambda c: c.str.strip())


def num(s):
    return pd.to_numeric(s, errors="coerce")


def load():
    S = {}
    q = read_tsv(fetch("dr7q.tsv", "-source=J/ApJS/194/45/catalog&-out=SDSS,z,Uni,Flag,imag,e_imag,imag0,iMAG,BAL"))
    z, i, uni = num(q.z), num(q.imag0), num(q.Uni)
    s = (uni == 1) & (z > 0.3) & (z < 5.0) & (i > 15.0) & (i < 19.1)
    S["SDSS"] = dict(z=z[s].values, m=i[s].values, mb=15.0, mf=19.1, za=0.3, zb=5.0, nb=47,
                     title="SDSS quasars (optical)", note=f"{int(s.sum())} uniform DR7 quasars, 15 < i < 19.1")
    p = read_tsv(fetch("parkes_tablea1.tsv", "-source=J/A%2bA/386/97/tablea1&-out.all"))
    z, S27, lim = num(p.z), num(p["S2.7GHz"]), num(p.Limit)
    base = (p.f_PKS != "X") & (S27 >= 0.25) & (lim <= 0.25) & (p.Ident == "Q")
    s = base & z.notna() & (p.l_z != ">") & (z >= 0.15) & (z < 5.0)
    S["Parkes"] = dict(z=z[s].values, m=-2.5 * np.log10(S27[s].values / 0.25), mb=-np.inf, mf=0.0, za=0.15,
                       zb=5.0, nb=12, title="Parkes quasars (2.7 GHz)",
                       note=f"{int(base.sum())} quasars, {int((base & z.notna() & (p.l_z != '>')).sum())} with measured z")
    w = read_tsv(fetch("wp85_2jy.tsv", "-source=J/MNRAS/216/173/11cmasky&-out.all"))
    z, S27 = num(w.z), num(w.S11cm)
    base = S27 >= 2.0
    s = base & z.notna() & (w.f_z != "*") & (z >= 0.05) & (z < 3.0)
    S["2-Jy"] = dict(z=z[s].values, m=-2.5 * np.log10(S27[s].values / 2.0), mb=-np.inf, mf=0.0, za=0.05,
                     zb=3.0, nb=10, title="2-Jy sources (2.7 GHz)",
                     note=f"{int(base.sum())} sources ({int((base & (w.Otype == 'Q')).sum())} quasars), "
                          f"{int((base & (w.f_z != '*')).sum())} with measured z")
    c = read_tsv(fetch("3crr.tsv", "-source=J/MNRAS/204/151/table3&-out.all"))
    z, S178 = num(c.z), num(c.S178)
    base = S178 >= 10.9
    s = base & z.notna() & (c.f_z != "*") & (z >= 0.05) & (z < 2.5)
    S["3CRR"] = dict(z=z[s].values, m=-2.5 * np.log10(S178[s].values / 10.9), mb=-np.inf, mf=0.0, za=0.05,
                     zb=2.5, nb=10, title="3CRR sources (178 MHz)",
                     note=f"{int(base.sum())} sources ({int((base & c.OT.isin(['Q', 'Q*'])).sum())} quasars), "
                          f"{int((base & z.notna() & (c.f_z != '*')).sum())} with measured z")
    return S


# ------------------------------------------------------------------ test
def always_visible(s):
    za, zb = s["za"], s["zb"]
    M_lo = s["mb"] - mu(za) if np.isfinite(s["mb"]) else -np.inf      # bright limit, worst case at z_a
    M_hi = s["mf"] - mu(zb)                                            # faint limit, worst case at z_b
    M = s["m"] - mu(s["z"])
    sel = (M > M_lo) & (M < M_hi) & (s["z"] >= za) & (s["z"] < zb)
    z = np.sort(s["z"][sel])
    edges = np.linspace(za, zb, s["nb"] + 1)
    n, _ = np.histogram(z, edges)
    V = n_below(edges[1:]) - n_below(edges[:-1])
    A = n.sum() / V.sum()                                              # amplitude: total count
    cdf = lambda x: (n_below(np.clip(x, za, zb)) - n_below(za)) / (n_below(zb) - n_below(za))
    ks = stats.kstest(z, cdf)
    return dict(M_lo=M_lo, M_hi=M_hi, z=z, edges=edges, n=n, pred=A * V, A=A, ks=ks)


def figure(S, AV):
    order = ["SDSS", "Parkes", "2-Jy", "3CRR"]
    fig, axes = plt.subplots(2, 2, figsize=(5.7, 4.3))
    fig.subplots_adjust(left=0.105, right=0.985, top=0.95, bottom=0.165, wspace=0.2, hspace=0.36)
    for ax, k in zip(axes.ravel(), order):
        a, s = AV[k], S[k]
        e = a["edges"]; w = np.diff(e); zc = 0.5 * (e[:-1] + e[1:])
        if k == "SDSS":
            ax.axvspan(2.7, 3.5, color="0.9", lw=0, zorder=0)
        zz = np.linspace(e[0], e[-1], 400)
        ax.plot(zz, a["A"] * dndz(zz), color=DS_LINE, lw=1.2, zorder=2)
        ok = a["n"] > 0
        ax.errorbar(zc[ok], a["n"][ok] / w[ok], yerr=np.sqrt(a["n"][ok]) / w[ok], fmt="o", ms=2.6, color="0.1",
                    mew=0, elinewidth=0.6, capsize=0, zorder=3)
        if (~ok).any():
            ax.plot(zc[~ok], np.full((~ok).sum(), 0.6 * (a["n"][ok] / w[ok]).min()), "v", ms=2.8, color="0.1",
                    mew=0, zorder=3)
        ax.set_yscale("log"); ax.set_xlim(0, 5 if k in ("SDSS", "Parkes") else 3)
        ax.xaxis.set_major_locator(FixedLocator(list(range(0, 6)) if k in ("SDSS", "Parkes") else [0, 1, 2, 3]))
        lo, hi = ax.get_ylim()                                   # plain-number ticks: 1-3-10 steps or decades
        cand = [1, 3, 10, 30, 100, 300, 1000, 3000, 10000, 30000, 100000]
        t = [v for v in cand if lo <= v <= hi]
        if len(t) > 5:
            t = [v for v in t if str(v).startswith("1")]
        ax.yaxis.set_major_locator(FixedLocator(t)); ax.yaxis.set_minor_locator(NullLocator())
        ax.yaxis.set_major_formatter(FixedFormatter([f"{v:,}" for v in t]))
        name, _, band = s["title"].partition(" (")                # bold sample name, as in the other figures
        box = HPacker(children=[TextArea(name, textprops=dict(fontsize=8, fontweight="bold")),
                                TextArea(f" ({band}, N = {len(a['z']):,}", textprops=dict(fontsize=8))], align="baseline", pad=0, sep=0)
        ax.add_artist(AnchoredOffsetbox(loc="lower left", child=box, pad=0, borderpad=0, frameon=False,
                                        bbox_to_anchor=(0.0, 1.02), bbox_transform=ax.transAxes))
        if k in ("2-Jy", "3CRR"):                                 # axis labels once per row and column
            ax.set_xlabel(r"redshift $z$", fontsize=8)
        if k in ("SDSS", "2-Jy"):
            ax.set_ylabel("sources per unit $z$" if k == "2-Jy" else "quasars per unit $z$", fontsize=8)
    h = [Line2D([], [], color=DS_LINE, lw=1.2), Line2D([], [], color="0.1", marker="o", ms=2.6, lw=0, mew=0),
         Line2D([], [], color="0.1", marker="v", ms=2.8, lw=0, mew=0), Patch(facecolor="0.9", edgecolor="0.9")]
    fig.legend(h, ["static de Sitter, uniform population", "observed", "none observed",
                   "SDSS color-selection gap"], loc="lower center", bbox_to_anchor=(0.54, -0.005), ncol=2,
               fontsize=7, handlelength=2.2, columnspacing=1.6)
    return fig


if __name__ == "__main__":
    S = load()
    log("Redshift-cutoff comparison with quasars and strong radio sources (cutoff_data.py). D_L = r1, no K-correction.")
    log("Each subset is complete under D_L = r1 over [z_a, z_b]; the curve's amplitude is fitted to its total.")
    AV = {}
    for k, s in S.items():
        a = always_visible(s); AV[k] = a
        e = a["edges"]
        log(f"\n### {k}: {s['note']}; {len(s['z'])} in {s['za']} <= z < {s['zb']}; "
            f"always visible ({a['M_lo']:.3f} < M < {a['M_hi']:.3f}): N = {len(a['z'])}")
        D, p, N = a["ks"].statistic, a["ks"].pvalue, len(a["z"])
        ptxt = f"p = {p:.2g}" if p > 0 else \
            f"p below double precision; asymptotic 2 exp(-2 N D^2) = 10^{np.log10(2) - 2 * N * D**2 / np.log(10):.0f}"
        log(f"   Kolmogorov-Smirnov test against the predicted distribution: D = {D:.3f}, {ptxt}")
        for part in np.array_split(np.arange(len(a["n"])), 3 if s["nb"] <= 6 else 4):
            o, pr = a["n"][part].sum(), a["pred"][part].sum()
            log(f"   z {e[part[0]]:.2f}-{e[part[-1] + 1]:.2f}: observed {int(o):6d}  predicted {pr:8.1f}  "
                f"obs/pred {o / pr:5.2f}")
        zmed_obs = float(np.median(a["z"]))
        lo, hi = n_below(s["za"]), n_below(s["zb"])
        zmed_pred = float(np.interp((lo + hi) / 2, n_below(np.linspace(s["za"], s["zb"], 20001)),
                                    np.linspace(s["za"], s["zb"], 20001)))
        log(f"   median redshift: observed {zmed_obs:.2f}, predicted {zmed_pred:.2f}")
    fig = figure(S, AV)
    fig.patch.set_edgecolor(fig.patch.get_facecolor())
    for ax in fig.axes:
        ax.patch.set_edgecolor(ax.patch.get_facecolor())
    fig.savefig("cutoff_data.pdf"); fig.savefig("cutoff_data.png", dpi=300)
    open("cutoff_data_stats.txt", "w").write("\n".join(LINES) + "\n")
