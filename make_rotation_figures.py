"""
Rotation section of the paper: anti-de Sitter fits of the 175 SPARC rotation curves.

Model, eq. (vfit) of the paper (components added in quadrature):
    v^2 = Vgas|Vgas| + U (Vdisk|Vdisk| + 1.4 Vbul|Vbul|) + (c r / R)^2
U is the stellar mass-to-light ratio at 3.6 um and R is the anti-de Sitter radius (lambda = -3/R^2).
U is free (U >= 0). The weights are SPARC's velocity errors.

Fits per galaxy:
  1. gas and stars alone                  (one parameter, U)
  2. with the term, the galaxy's own R    (two parameters, U and R)
  3. the same with the term free to take either sign (s = +-c^2/R^2)
  4. gas and stars with a pseudo-isothermal halo   (three parameters; a yardstick for chi^2)
  4b. modified Newtonian dynamics (MOND), v^2 = Vbar^2 / (1 - exp(-sqrt(g_bar/a0))) with g_bar = Vbar^2/r and
      a0 = A0_MOND for all galaxies (one parameter, U)
  5. as 2, with distance and inclination as extra parameters held by SPARC's quoted errors
  6. as 1 and 2 with U limited to U_LIM (a footnote of the paper)
  6b. as 2 with one R shared by all galaxies (a footnote of the paper)
  7. as 2, with the Hubble-flow distances recomputed from the de Sitter relation (needs Pantheon+SH0ES.dat,
     which make_supernova_figure.py downloads; skipped if the file is absent)
No-fit quantities, for U = U_REF:
  R implied at each point, c r / (Vobs^2 - Vbar^2)^(1/2); the extra acceleration (Vobs^2 - Vbar^2)/r.
The outer slope is the least-squares slope of ln Vobs on ln r over the outer half of the points. Shapes:
rising (slope above 0.3), intermediate (0.1 to 0.3), flat (-0.1 to 0.1), falling (below -0.1).

Data (next to this script): MassModels_Lelli2016c.mrt and SPARC_Lelli2016c.mrt from
Lelli, McGaugh & Schombert 2016, AJ 152, 157 (https://astroweb.case.edu/SPARC/).
Outputs: sparc_rotation_fits.csv, sparc_rotation_stats.txt, rotation_examples, rotation_summary and
rotation_thumbnails_1 to _7 (.pdf for JHEP, .png previews). The captions are in the paper (LaTeX).
In rotation_examples, panel b of rotation_summary and the thumbnails the horizontal axis is the angular radius, r/D with SPARC's distance D.
Redshifts printed in those figures are read from sparc_ned_redshifts.csv (fetch_ned_redshifts.py; NASA/IPAC Extragalactic Database).

Usage:  python make_rotation_figures.py
Requires: numpy, pandas, scipy, matplotlib (house style from make_figure.py).
"""
import os, re, sys
import glob
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np, pandas as pd
import matplotlib
import matplotlib.pyplot as plt
import matplotlib.patheffects as pe
from matplotlib.ticker import FuncFormatter, NullFormatter, LogLocator, MultipleLocator, MaxNLocator
from scipy.optimize import least_squares, minimize_scalar
from matplotlib.offsetbox import AnchoredOffsetbox, HPacker, TextArea
import make_figure  # noqa: F401  (sets the house style: fonts, open frame, frameless legends)

HERE = os.path.dirname(os.path.abspath(__file__))
C_KMS = 299792.458                      # speed of light [km/s]
KPC_M = 3.0856775814913673e19           # kiloparsec [m]
U_LO, U_HI, U_REF = 0.0, np.inf, 0.5    # the mass-to-light ratio is free; reference value for the no-fit quantities
U_LIM = (0.2, 0.8)                      # limits of the mass-to-light ratio in the paper's footnote
BULGE = 1.4                             # bulge-to-disk ratio of mass-to-light ratios (SPARC)
SHAPES = [("rising", "outer slope above 0.3", lambda x: x > 0.3),            # shape of a curve from its outer slope
          ("intermediate", "outer slope 0.1 to 0.3", lambda x: (x > 0.1) & (x <= 0.3)),
          ("flat", "outer slope \u22120.1 to 0.1", lambda x: (x >= -0.1) & (x <= 0.1)),
          ("falling", "outer slope below \u22120.1", lambda x: x < -0.1)]
GOOD = 1.5                              # chi^2 per degree of freedom below this is counted
A0_MOND = 1.2e-10                       # MOND's acceleration constant [m/s^2] (McGaugh, Lelli & Schombert 2016)
EXAMPLES = [("UGC04278", "UGC 4278", "rising"), ("UGC08490", "UGC 8490", "flat")]       # what typical_examples() returns
EXAMPLE_RULE = dict(Q=1, points=15)     # SPARC quality flag and least number of points; no limit on inclination
H0 = 75.0                               # km/s/Mpc, as in the paper's Redshift section
H0_SPARC = 73.0                         # km/s/Mpc, used by SPARC for its Hubble-flow distances
OK = dict(orange="#E69F00", sky="#56B4E9", green="#009E73", blue="#0072B2", vermilion="#D55E00")
sq = lambda v: v * np.abs(v)
arcmin = lambda r_kpc, D_Mpc: np.degrees(np.asarray(r_kpc) / (D_Mpc * 1e3)) * 60     # angle subtended by a radius, at SPARC's distance


# ---------------------------------------------------------------- data
def read_mass_models(path):
    lines = open(path, encoding="latin-1").read().splitlines()
    start = max(i for i, l in enumerate(lines) if l.startswith("-----")) + 1
    rows = [dict(ID=l[0:11].strip(), D=float(l[12:18]), r=float(l[19:25]), Vobs=float(l[26:32]), eV=float(l[33:38]),
                 Vgas=float(l[39:45]), Vdisk=float(l[46:52]), Vbul=float(l[53:59])) for l in lines[start:] if l.strip()]
    return pd.DataFrame(rows)


def read_galaxy_table(path):
    lines = open(path, encoding="latin-1").read().splitlines()
    start = max(i for i, l in enumerate(lines) if l.startswith("-----")) + 1
    rows = []
    for l in lines[start:]:
        t = l.split()
        if len(t) >= 18:
            rows.append(dict(ID=t[0], D=float(t[2]), eD=float(t[3]), fD=int(t[4]), Inc=float(t[5]), eInc=float(t[6]), Q=int(t[17])))
    return pd.DataFrame(rows).set_index("ID")


def arrays(g):
    return dict(r=g.r.values, v=g.Vobs.values, e=g.eV.values, gas=sq(g.Vgas.values),
                star=sq(g.Vdisk.values) + BULGE * sq(g.Vbul.values))


def vmodel(a, u, s):
    """s = c^2/R^2 in (km/s/kpc)^2; s > 0 is the anti-de Sitter sign."""
    return np.sqrt(np.clip(a["gas"] + u * a["star"] + s * a["r"] ** 2, 0, None))


# ---------------------------------------------------------------- fits
def fit_u(a, s, lo=U_LO, hi=U_HI):
    """Best chi^2 and U for a fixed term s."""
    f = lambda u: np.sum(((a["v"] - vmodel(a, u, s)) / a["e"]) ** 2)
    us = np.linspace(lo, min(hi, 50.0), 60); cs = [f(u) for u in us]; j = int(np.argmin(cs))
    o = minimize_scalar(f, bounds=(us[max(j - 1, 0)], us[min(j + 1, len(us) - 1)]), method="bounded", options=dict(xatol=1e-6))
    return (o.fun, o.x) if o.fun < cs[j] else (cs[j], us[j])


def fit_us(a, lo=U_LO, hi=U_HI, signed=False):
    """Best chi^2, U and s. signed=False keeps the anti-de Sitter sign, s >= 0."""
    res = lambda p: (a["v"] - vmodel(a, p[0], p[1] if signed else p[1] ** 2)) / a["e"]
    best = None
    for k0 in ([-10, -1, 0, 1, 10, 100] if signed else [0.3, 1.0, 3.0, 10.0]):
        o = least_squares(res, [min(max(0.5, lo), hi), k0], bounds=([lo, -np.inf if signed else 0.0], [hi, np.inf]))
        c2 = float(np.sum(o.fun ** 2))
        if best is None or c2 < best[0]:
            best = (c2, o.x[0], o.x[1] if signed else o.x[1] ** 2)
    return best


def fit_halo(a, lo=U_LO, hi=U_HI):
    """Pseudo-isothermal halo, v_h^2 = V^2 [1 - (rc/r) arctan(r/rc)]: best chi^2."""
    def res(p):
        x = a["r"] / p[2]
        return (a["v"] - np.sqrt(np.clip(a["gas"] + p[0] * a["star"] + p[1] ** 2 * (1 - np.arctan(x) / x), 0, None))) / a["e"]
    return min(float(np.sum(least_squares(res, [0.5, V0, rc0], bounds=([lo, 0, 1e-3], [hi, 2000, 500])).fun ** 2))
               for V0 in (50, 150, 300) for rc0 in (0.5, 3, 10))


def vmond(a, u, a0=A0_MOND):
    """MOND with the function of the radial acceleration relation: g = g_bar / (1 - exp(-sqrt(g_bar/a0)))."""
    vb2 = np.clip(a["gas"] + u * a["star"], 0, None); y = vb2 / a["r"] / (a0 * KPC_M / 1e6)      # g_bar / a0
    out = np.zeros_like(vb2); ok = y > 0; out[ok] = vb2[ok] / (1 - np.exp(-np.sqrt(y[ok])))
    return np.sqrt(out)


def fit_mond(a, lo=U_LO, hi=U_HI, a0=A0_MOND):
    """Best chi^2 and U for MOND; a0 is fixed, so U is the only free parameter."""
    f = lambda u: np.sum(((a["v"] - vmond(a, u, a0)) / a["e"]) ** 2)
    top = min(hi, 50.0); us = np.unique(np.clip(np.concatenate([np.linspace(0, 3, 121), np.linspace(3.1, 50, 80)]), lo, top))
    cs = [f(u) for u in us]; j = int(np.argmin(cs))
    o = minimize_scalar(f, bounds=(us[max(j - 1, 0)], us[min(j + 1, len(us) - 1)]), method="bounded", options=dict(xatol=1e-6))
    return (o.fun, o.x) if o.fun < cs[j] else (cs[j], us[j])


def fit_nuisance(a, D0, eD, i0, ei, lo=U_LO, hi=U_HI):
    """As fit_us, with distance D and inclination i as parameters held by Gaussian terms (D0, eD), (i0, ei).
    At fixed angles r scales as D, the baryonic v^2 as D, and the observed v as sin(i0)/sin(i)."""
    s0 = np.sin(np.radians(i0))
    def res(p):
        u, k, D, inc = p; d = D / D0
        vm = np.sqrt(np.clip(d * (a["gas"] + u * a["star"]) + (k * a["r"] * d) ** 2, 0, None))
        return np.concatenate([(a["v"] - vm * np.sin(np.radians(inc)) / s0) / a["e"], [(D - D0) / eD, (inc - i0) / ei]])
    best = None
    for k0 in (0.3, 1.0, 3.0, 10.0):
        o = least_squares(res, [min(max(0.5, lo), hi), k0, D0, min(i0, 89.0)], bounds=([lo, 0, 0.05 * D0, 5], [hi, np.inf, 5 * D0, 89.9]))
        c2 = float(np.sum(o.fun ** 2))
        if best is None or c2 < best[0]:
            best = (c2, o.x[2], o.x[3])
    return best


def read_redshifts(path):
    """Redshifts from NED (sparc_ned_redshifts.csv, written by fetch_ned_redshifts.py); an empty Series if the file is absent."""
    return pd.read_csv(path).set_index("ID").z if os.path.exists(path) else pd.Series(dtype=float)


def fmt_z(z):
    return f"{z:.4f}".replace("-", "\u2212")


def outer_slope(g):
    h = g.iloc[len(g) // 2:]; h = h[h.Vobs > 0]
    return np.polyfit(np.log(h.r), np.log(h.Vobs), 1)[0] if len(h) >= 3 else np.nan


def run(mm, gal, full=True):
    rows = []
    for gid, g in mm.groupby("ID", sort=False):
        a = arrays(g); n = len(g)
        c_bar, u_bar = fit_u(a, 0.0)
        c_own, u_own, s_own = fit_us(a)
        d = dict(ID=gid, n=n, Q=gal.Q[gid], D=gal.D[gid], slope_out=outer_slope(g),
                 chi2_bar=c_bar, chi2r_bar=c_bar / (n - 1), ups_bar=u_bar,
                 chi2_own=c_own, chi2r_own=c_own / (n - 2), ups_own=u_own, R_own=C_KMS / np.sqrt(s_own) / 1e3 if s_own > 1e-12 else np.inf)
        if full:
            c_sig, u_sig, s_sig = fit_us(a, signed=True)
            c_halo = fit_halo(a)
            c_mond, u_mond = fit_mond(a)
            c_nui, D_nui, i_nui = fit_nuisance(a, *gal.loc[gid, ["D", "eD", "Inc", "eInc"]])
            cl_bar, _ = fit_u(a, 0.0, *U_LIM); cl_own, ul_own, sl_own = fit_us(a, *U_LIM); cl_sig, _, sl_sig = fit_us(a, *U_LIM, signed=True)
            x2 = g.Vobs.values ** 2 - (a["gas"] + U_REF * a["star"]); pos = x2 > 0
            Rimp = np.where(pos, C_KMS * g.r.values / np.sqrt(np.where(pos, x2, 1.0)) / 1e3, np.nan)   # Mpc
            k3 = n // 3
            d.update(s_signed=s_sig, dchi2_signed=c_bar - c_sig, chi2r_halo=c_halo / (n - 3) if n > 3 else np.nan,
                     chi2r_nui=c_nui / (n - 2), pull_D=(D_nui - gal.D[gid]) / gal.eD[gid], pull_inc=(i_nui - gal.Inc[gid]) / gal.eInc[gid],
                     chi2r_bar_lim=cl_bar / (n - 1), chi2r_own_lim=cl_own / (n - 2), ups_own_lim=ul_own,
                     R_own_lim=C_KMS / np.sqrt(sl_own) / 1e3 if sl_own > 1e-12 else np.inf, s_signed_lim=sl_sig,
                     Rimp_out_in=(np.nanmedian(Rimp[-k3:]) / np.nanmedian(Rimp[:k3])) if n >= 6 and np.isfinite(Rimp[-k3:]).any() and np.isfinite(Rimp[:k3]).any() else np.nan,
                     chi2_mond=c_mond, chi2r_mond=c_mond / (n - 1), ups_mond=u_mond)
        rows.append(d)
    return pd.DataFrame(rows).set_index("ID")


def shared_radius(mm, res):
    """One R for all galaxies (the paper's footnote): minimize the summed chi^2 over log R, with U free in each galaxy.
    Returns R [Mpc] and chi^2 per degree of freedom of each galaxy (one parameter, U)."""
    A = {gid: arrays(g) for gid, g in mm.groupby("ID", sort=False)}
    tot = lambda lr: sum(fit_u(a, (C_KMS / 10 ** lr / 1e3) ** 2)[0] for a in A.values())
    grid = np.linspace(np.log10(15), np.log10(3000), 47); cs = [tot(x) for x in grid]; j = int(np.argmin(cs))
    o = minimize_scalar(tot, bounds=(grid[j - 1], grid[j + 1]), method="bounded", options=dict(xatol=1e-4))
    R = 10 ** o.x; s = (C_KMS / R / 1e3) ** 2
    c = pd.Series({gid: fit_u(A[gid], s)[0] for gid in res.index})
    return R, c / (res.n - 1), c


# ---------------------------------------------------------------- de Sitter distances
def desitter_distances(mm, gal, sn_path):
    """SPARC distances derived from redshift with the Hubble law (flag fD = 1, H0 = 73) recomputed with
    the de Sitter relation D = R [1 - (1+z)^-2]^(1/2). R is set by the Cepheid host galaxies of the
    Pantheon+SH0ES table (IS_CALIBRATOR = 1, zHD > 0.002): the mean of log10(D_Cepheid / [1 - (1+z)^-2]^(1/2)).
    At fixed angles, radii scale as D and the gas and stellar v^2 as D. Returns the rescaled mass models and
    galaxy table, R and the number of Cepheid hosts."""
    r1 = lambda z: np.sqrt(1 - (1 + z) ** -2)
    sn = pd.read_csv(sn_path, sep=r"\s+")
    cal = sn[(sn.IS_CALIBRATOR == 1) & (sn.zHD > 0.002)].drop_duplicates("CEPH_DIST")
    R = 10 ** np.mean((cal.CEPH_DIST.values - 25) / 5 - np.log10(r1(cal.zHD.values)))
    hf = gal.fD == 1
    f = pd.Series(1.0, index=gal.index); f[hf] = R * r1(H0_SPARC * gal.D[hf] / C_KMS) / gal.D[hf]
    m2 = mm.copy(); ff = m2.ID.map(f).values
    m2["r"] = m2.r * ff
    for c in ("Vgas", "Vdisk", "Vbul"):
        m2[c] = m2[c] * np.sqrt(ff)
    g2 = gal.copy(); g2["D"] = gal.D * f; g2["eD"] = gal.eD * f
    return m2, g2, R, len(cal), int(hf.sum())


# ---------------------------------------------------------------- statistics
def point_table(mm):
    p = mm.copy()
    p["x2"] = p.Vobs ** 2 - (sq(p.Vgas) + U_REF * (sq(p.Vdisk) + BULGE * sq(p.Vbul)))
    p = p[p.x2 > 0].copy()
    p["Rimp"] = C_KMS * p.r / np.sqrt(p.x2) / 1e3          # Mpc
    p["gx"] = p.x2 * 1e6 / (p.r * KPC_M)                    # m/s^2
    return p


def parameter_correlation(mm, res):
    """Correlation coefficient between the two fitted parameters, U and c^2/R^2, of each fit that has a
    term: from the covariance matrix (J^T J)^-1 of the weighted least-squares problem at the best fit."""
    out = {}
    for gid, g in mm.groupby("ID", sort=False):
        R = res.R_own[gid]
        if not np.isfinite(R) or len(g) < 4:
            continue
        a = arrays(g); v = vmodel(a, res.ups_own[gid], (C_KMS / (R * 1e3)) ** 2)
        if (v <= 0).any():
            continue
        J = np.column_stack([a["star"] / (2 * v), a["r"] ** 2 / (2 * v)]) / a["e"][:, None]
        C = np.linalg.inv(J.T @ J); out[gid] = C[0, 1] / np.sqrt(C[0, 0] * C[1, 1])
    return pd.Series(out)


def typical_examples(res, shapes=("rising", "flat")):
    """For each shape, the galaxy whose chi^2 per degree of freedom with the term is closest (in the logarithm) to the
    median of all galaxies of that shape, among galaxies that pass EXAMPLE_RULE. Returns {shape: (ID, candidates)}."""
    ok = (res.Q == EXAMPLE_RULE["Q"]) & (res.n >= EXAMPLE_RULE["points"]); out = {}
    for name, _, f in SHAPES:
        if name in shapes:
            m = f(res.slope_out); d = np.abs(np.log(res.chi2r_own[ok & m] / res.chi2r_own[m].median())).sort_values(kind="stable")
            out[name] = (d.index[0], len(d))
    return out


def statistics(res, mm, gal):
    L = []; add = L.append
    med = lambda c: float(np.nanmedian(c)); good = lambda c: int((c < GOOD).sum())
    sel = [(k, f(res.slope_out)) for k, _, f in SHAPES]
    add(f"galaxies {len(res)}, points {int(res.n.sum())}; outer slope: " + ", ".join(f"{k} {int(v.sum())}" for k, v in sel) + f", undefined {int(res.slope_out.isna().sum())}")
    add(f"mass-to-light ratio free; chi2/dof: median (number below {GOOD})")
    for lab, c in [("gas and stars alone", "chi2r_bar"), ("with the term, own R", "chi2r_own"), ("halo", "chi2r_halo"), ("MOND", "chi2r_mond"), ("own R, distance and inclination free", "chi2r_nui")]:
        add(f"  {lab:38s} all {med(res[c]):6.2f} ({good(res[c]):3d})   " + "   ".join(f"{k} {med(res[c][v]):6.2f} ({good(res[c][v]):2d})" for k, v in sel))
    add(f"term lowers chi2 in {int((res.chi2_own < res.chi2_bar - 1e-6).sum())} galaxies")
    um = res.ups_mond
    add(f"MOND (a0 = {A0_MOND:.1e} m/s^2 for all galaxies; ratio free): chi2/dof below that of the term in {int((res.chi2r_mond < res.chi2r_own).sum())} of {len(res)} galaxies; "
        f"fitted ratio 16% {um.quantile(0.16):.2f}, median {um.median():.2f}, 84% {um.quantile(0.84):.2f}; at zero: {int((um < 1e-3).sum())}")
    pos, neg = res.s_signed > 0, res.s_signed < 0
    add(f"signed term: anti-de Sitter sign {pos.sum()}, de Sitter sign {neg.sum()}; with chi2 lowered by more than 9: {int((pos & (res.dchi2_signed > 9)).sum())} and {int((neg & (res.dchi2_signed > 9)).sum())}")
    u = res.ups_own
    add(f"fitted mass-to-light ratio (with the term): 16% {u.quantile(0.16):.2f}, median {u.median():.2f}, 84% {u.quantile(0.84):.2f}, largest {u.max():.1f}; "
        f"below {U_LIM[0]}: {int((u < U_LIM[0]).sum())}, above {U_LIM[1]}: {int((u > U_LIM[1]).sum())}, above 2: {int((u > 2).sum())}, above 5: {int((u > 5).sum())}")
    add(f"fitted mass-to-light ratio without the term: median {res.ups_bar.median():.2f}; lower with the term in {int((u < res.ups_bar - 1e-6).sum())} of {len(res)} galaxies")
    rho = parameter_correlation(mm, res)
    add(f"correlation between the fitted ratio and c^2/R^2 ({len(rho)} fits with a term): median {rho.median():.2f}, "
        f"16% {rho.quantile(0.16):.2f}, 84% {rho.quantile(0.84):.2f}; negative in {int((rho < 0).sum())}")
    q = res.R_own.quantile([0.16, 0.5, 0.84]).values
    add(f"own R [Mpc]: fits with no term {int((~np.isfinite(res.R_own)).sum())} (counted as infinite); 16% {q[0]:.1f}, median {q[1]:.1f}, 84% {q[2]:.1f}; c/R at the median {C_KMS / q[1] / 1e3:.1f} km/s/kpc")
    G_SI, MPC_M, PC_M, MSUN = 6.6743e-11, 3.0856776e22, 3.0856776e16, 1.98847e30
    dens = lambda R: 3 * (C_KMS * 1e3) ** 2 / (8 * np.pi * G_SI * (R * MPC_M) ** 2)      # rho = 3 c^2 / (8 pi G R^2), kg/m^3
    add("equivalent density of the term, rho = 3c^2/(8 pi G R^2): " + "; ".join(
        f"{lab} {dens(v):.2e} kg/m^3 = {dens(v) / (MSUN / PC_M ** 3):.2e} Msun/pc^3" for lab, v in (("median R", q[1]), ("16% R", q[0]), ("84% R", q[2])))
        + "; the term equals the pull of ordinary matter of uniform density 2 rho")
    typ = typical_examples(res)
    add(f"examples: for each shape the galaxy with chi2/dof closest to the median of the shape, among galaxies with quality flag {EXAMPLE_RULE['Q']} "
        f"and {EXAMPLE_RULE['points']} or more points: " + ", ".join(f"{k} {v[0]} (of {v[1]})" for k, v in typ.items())
        + ("" if [v[0] for v in typ.values()] == [e[0] for e in EXAMPLES] else "; THE FIGURE SHOWS OTHER GALAXIES: " + ", ".join(e[0] for e in EXAMPLES)))
    for gid, name, kind in EXAMPLES:
        r = res.loc[gid]; m = [f for k, _, f in SHAPES if k == kind][0](res.slope_out)
        add(f"  {name} ({kind}): {int(r.n)} points, ratio {r.ups_own:.2f}, R {r.R_own:.1f} Mpc, chi2/dof {r.chi2r_own:.2f} (gas and stars alone {r.chi2r_bar:.2f}; "
            f"halo {r.chi2r_halo:.2f}; MOND {r.chi2r_mond:.2f}; median of the {int(m.sum())} {kind} curves {res.chi2r_own[m].median():.2f}); outer slope {r.slope_out:.2f}; inclination {gal.Inc[gid]:.0f} deg")
    pl, ng = res.s_signed_lim > 0, res.s_signed_lim < 0
    add(f"footnote, ratio limited to {U_LIM[0]}-{U_LIM[1]}: median chi2/dof {med(res.chi2r_own_lim):.2f} with the term ({good(res.chi2r_own_lim)} below {GOOD}), {med(res.chi2r_bar_lim):.2f} without; "
        f"median R {res.R_own_lim.median():.1f} Mpc; anti-de Sitter sign {pl.sum()}, de Sitter sign {ng.sum()}; ratio at the upper limit {int((res.ups_own_lim > U_LIM[1] - 1e-3).sum())}")
    p = point_table(mm)
    sR = np.array([np.polyfit(np.log10(g.r), np.log10(g.Rimp), 1)[0] for _, g in p.groupby("ID") if len(g) >= 5])
    sg = np.array([np.polyfit(np.log10(g.r), np.log10(g.gx), 1)[0] for _, g in p.groupby("ID") if len(g) >= 5])
    add(f"no-fit quantities (ratio {U_REF}): {len(p)} of {len(mm)} points with Vobs^2 > Vbar^2; {len(sR)} galaxies with 5 or more")
    add(f"  R implied, outer third / inner third: median {res.Rimp_out_in.median():.2f} ({int((res.Rimp_out_in > 1).sum())} of {int(res.Rimp_out_in.notna().sum())} above 1)")
    add(f"  slope of log R implied on log r: median {np.median(sR):.2f}, 16-84% {np.percentile(sR, 16):.2f} to {np.percentile(sR, 84):.2f} (model: 0)")
    add(f"  slope of log extra acceleration on log r: median {np.median(sg):.2f}, 16-84% {np.percentile(sg, 16):.2f} to {np.percentile(sg, 84):.2f} (model: +1)")
    add(f"  extra acceleration over points [1e-11 m/s^2]: 16% {np.percentile(p.gx, 16) / 1e-11:.1f}, median {np.median(p.gx) / 1e-11:.1f}, 84% {np.percentile(p.gx, 84) / 1e-11:.1f}")
    add(f"distance and inclination free: moved by more than 2 sigma: distance {int((res.pull_D.abs() > 2).sum())}, inclination {int((res.pull_inc.abs() > 2).sum())}; quoted distance errors: median {100 * (gal.eD / gal.D).median():.0f}%")
    add(f"for comparison: c/H0 = {C_KMS / H0:.0f} Mpc (H0 = {H0:g}); c r/R at r = 20 kpc: {H0 * 0.02:.1f} km/s for R = c/H0, {C_KMS * 20 / (q[1] * 1e3):.0f} km/s for R = {q[1]:.0f} Mpc")
    return "\n".join(L)


# ---------------------------------------------------------------- figures
def compress_pictures(path, quality=85):
    """Store the photographs in a PDF as JPEG. Needs PyMuPDF; without it the file is left as written, several times larger."""
    try:
        import pymupdf
    except ImportError:
        return
    doc = pymupdf.open(path); n = 0
    for page in doc:
        for im in page.get_images(full=True):
            pix = pymupdf.Pixmap(doc, im[0])
            if pix.n - pix.alpha == 3 and pix.width * pix.height > 10000:
                page.replace_image(im[0], stream=pix.tobytes("jpeg", jpg_quality=quality)); n += 1
            pix = None                                          # release each picture before the file is closed
    if n:
        doc.save(path + ".tmp", garbage=4, deflate=True)
    doc.close()
    if n:
        os.replace(path + ".tmp", path)


def save(fig, out):
    fig.patch.set_edgecolor(fig.patch.get_facecolor())          # opaque outlines only (no transparency in the PDF)
    for a in fig.axes:
        a.patch.set_edgecolor(a.patch.get_facecolor())
    fig.savefig(out + ".pdf"); fig.savefig(out + ".png", dpi=300)
    if any(a.images for a in fig.axes):
        compress_pictures(out + ".pdf")


def examples_figure(mm, res, zned=None):
    """Example fits, with no text inside the panels (the caption of the paper gives the fitted values): a rising and a
    flat curve, chosen by typical_examples(). Above each panel are the shape and the name. The panels share the vertical scale. The horizontal axis is the angular radius, r/D with SPARC's distance D, in arcminutes."""
    fig, axs = plt.subplots(1, len(EXAMPLES), figsize=(5.9, 2.7), sharey=True, gridspec_kw=dict(wspace=0.10))
    top = 0.0
    for ax, (gid, name, kind) in zip(axs, EXAMPLES):
        g = mm[mm.ID == gid]; a = arrays(g); r = res.loc[gid]; s = (C_KMS / r.R_own / 1e3) ** 2
        x = arcmin(g.r.values, r.D); rr = np.linspace(0, g.r.max() * 1.03, 200)
        ax.plot(x, np.sqrt(np.abs(a["gas"])), color="0.60", lw=1.1, ls=(0, (1, 1.5)), label="gas")              # ordinary matter in gray:
        ax.plot(x, np.sqrt(r.ups_own * a["star"]), color="0.35", lw=1.1, ls=(0, (4, 2)), label="stars")          # the fit and the term keep the colors
        ax.plot(arcmin(rr, r.D), np.sqrt(s) * rr, color=OK["blue"], lw=1.1, ls=(0, (5, 1.5, 1, 1.5)), label=r"$\lambda$")
        ax.plot(x, vmodel(a, r.ups_own, s), color=OK["vermilion"], lw=1.7, label="quadrature sum")
        ax.errorbar(x, g.Vobs, yerr=g.eV, fmt="o", ms=2.6, color="0.1", elinewidth=0.6, capsize=0, zorder=5, label="observed")
        top = max(top, (g.Vobs + g.eV).max(), vmodel(a, r.ups_own, s).max())
        ax.set_xlim(0, x.max() * 1.05); ax.xaxis.set_major_locator(MaxNLocator(5, steps=[1, 2, 5, 10]))
        head = ax.text(0.0, 1.03, f"{kind.capitalize()} curve", transform=ax.transAxes, fontsize=9, fontweight="bold", va="bottom")
        fig.canvas.draw(); x1 = head.get_window_extent().transformed(ax.transAxes.inverted()).x1
        ax.text(x1 + 0.03, 1.03, name, transform=ax.transAxes, fontsize=9, va="bottom")
    axs[0].set_ylim(0, 20 * np.ceil(1.05 * top / 20)); axs[0].yaxis.set_major_locator(MultipleLocator(20))
    axs[0].set_ylabel(r"rotation velocity (km s$^{-1}$)")
    fig.text(0.5, 0.0, "angular radius (arcmin)", fontsize=9, ha="center", va="top")            # one label for the panels
    h, l = axs[0].get_legend_handles_labels(); order = [4, 3, 2, 1, 0]
    fig.legend([h[i] for i in order], [l[i] for i in order], loc="upper center", bbox_to_anchor=(0.5, -0.07), ncol=5, fontsize=7.5,
               handlelength=2.1, columnspacing=1.2, handletextpad=0.5)
    return fig


def summary_figure(mm, res, bx="arcmin"):
    fmt = FuncFormatter(lambda v, _: f"{v:g}")
    fig = plt.figure(figsize=(5.7, 2.75))            # 5.9 in wide with labels; JHEP text width is 5.95 in
    a = fig.add_axes([0.085, 0.30, 0.335, 0.62]); b = fig.add_axes([0.545, 0.30, 0.30, 0.62])
    c = fig.add_axes([0.868, 0.30, 0.122, 0.62], sharey=b)
    # a: chi^2 per degree of freedom against the outer slope
    a.scatter(res.slope_out, res.chi2r_bar, s=6, color="0.78", lw=0, zorder=1, label=r"without $\lambda$ (gas and stars alone)")
    a.scatter(res.slope_out, res.chi2r_own, s=8, color=OK["vermilion"], lw=0, zorder=3, label=r"with $\lambda$")
    a.axhline(1, color="0.35", lw=0.7, ls=(0, (2, 2)), zorder=2)
    a.set_yscale("log"); a.set_ylim(0.008, 9000); a.set_xlim(-0.36, 1.02)
    a.yaxis.set_major_locator(LogLocator(base=10, numticks=8)); a.yaxis.set_major_formatter(fmt); a.yaxis.set_minor_formatter(NullFormatter())
    a.xaxis.set_major_locator(MultipleLocator(0.5)); a.xaxis.set_minor_locator(MultipleLocator(0.1))
    a.set_xlabel("outer slope, d ln $v$ / d ln $r$"); a.set_ylabel(r"$\chi^2$ per degree of freedom")
    a.text(0.0, 0.012, "flat", fontsize=7, color="0.3", ha="center"); a.text(1.0, 0.03, r"$v \propto r$", fontsize=7, color="0.3", ha="right")
    for (gid, name, _), xy in zip(EXAMPLES, [(0.40, 0.014), (0.09, 0.035), (-0.34, 0.045)]):
        r = res.loc[gid]
        a.scatter([r.slope_out], [r.chi2r_own], s=24, facecolor="none", edgecolor="k", lw=0.7, zorder=4)
        a.annotate(name, xy=(r.slope_out, r.chi2r_own), xytext=xy, fontsize=7, va="center", ha="left",
                   arrowprops=dict(arrowstyle="-", lw=0.5, color="0.3", shrinkA=1, shrinkB=3))
    a.legend(loc="upper center", bbox_to_anchor=(0.5, -0.27), fontsize=7, handletextpad=0.1, markerscale=1.4, borderaxespad=0)
    # b: R implied at each point; c: the fitted R of each galaxy on the same axis
    # horizontal axis of b: "arcmin" (angular radius, r/D with SPARC's distance), "fraction" (r / last measured radius) or "kpc"
    p = point_table(mm)
    if bx == "arcmin":
        p["x"] = arcmin(p.r.values, p.ID.map(res.D).values); xlab, xlim, lab = "angular radius (arcmin)", (0.02, 60), [(0.027, 45), (0.6, 2.1), (0, 0)]
    elif bx == "fraction":
        p["x"] = p.r / p.ID.map(mm.groupby("ID").r.max()); xlab, xlim, lab = "radius / last measured radius", (0.008, 1.25), [(0.0105, 60), (0.11, 2.1), (0, 0)]
    else:
        p["x"] = p.r; xlab, xlim, lab = "radius (kpc)", (0.07, 160), [(0.085, 45), (2.4, 2.1), (12, 1.5)]
    for gid, g in p.groupby("ID"):
        b.plot(g.x, g.Rimp, lw=0.35, color="0.62", zorder=1)
    for (gid, name, _), col, xy in zip(EXAMPLES, (OK["blue"], OK["green"], OK["vermilion"]), lab):
        g = p[p.ID == gid]; b.plot(g.x, g.Rimp, lw=1.5, color=col, zorder=3)
        b.annotate(name, xy=(g.x.iloc[0], g.Rimp.iloc[0]), xytext=xy, fontsize=7, color=col, ha="left", va="center", zorder=5,
                   path_effects=[pe.withStroke(linewidth=2.0, foreground="white")],
                   arrowprops=dict(arrowstyle="-", lw=0.6, color=col, shrinkA=2, shrinkB=2))
    b.set_xscale("log"); b.set_yscale("log"); b.set_xlim(*xlim); b.set_ylim(0.8, 1500)
    b.xaxis.set_major_formatter(fmt); b.yaxis.set_major_formatter(fmt)
    b.set_xlabel(xlab); b.set_ylabel("R implied at each point (Mpc)")
    b.plot([], [], lw=0.6, color="0.5", label="one line per galaxy")
    b.legend(loc="upper center", bbox_to_anchor=(0.5, -0.27), fontsize=7, handlelength=1.6, borderaxespad=0)

    fin = res.R_own[np.isfinite(res.R_own) & (res.R_own < 1500)]
    c.hist(fin, bins=np.logspace(0, 3.2, 33), orientation="horizontal", color="0.3", histtype="stepfilled", ec="none")
    c.tick_params(labelleft=False); c.set_xlabel("galaxies"); c.set_xlim(0, 36); c.set_xticks([0, 15, 30])
    c.text(0.5, 1.03, "fitted R", transform=c.transAxes, fontsize=7, ha="center", va="bottom")
    for ax_, let in zip((a, b), "ab"):
        ax_.text(-0.02, 1.03, let, transform=ax_.transAxes, fontsize=10, fontweight="bold", ha="right", va="bottom")
    return fig


# ---------------------------------------------------------------- thumbnails of all galaxies
def pretty(gid):
    """'NGC3109' -> 'NGC 3109', 'UGC09133' -> 'UGC 9133'; other names unchanged."""
    k = re.match(r"^(NGC|UGCA|UGC|IC|DDO|PGC)0*(\d.*)$", gid)
    return f"{k.group(1)} {k.group(2)}" if k else gid


def fmt_chi(x):
    return f"{x:.2f}" if x < 0.095 else (f"{x:.1f}" if x < 9.95 else f"{x:.0f}")


HALO = [pe.withStroke(linewidth=1.6, foreground="white")]      # opaque white outline keeps the numbers off the data


SURVEY_NAMES = {"SDSS": "Sloan Digital\nSky Survey", "Pan-STARRS1": "Pan-STARRS1", "SkyMapper": "SkyMapper", "none": "No picture"}


def load_pictures(here=HERE):
    """Pictures of the galaxies, written by fetch_galaxy_images.py: ({ID: array}, table). Empty if the sheet is absent."""
    sheet, table = os.path.join(here, "galaxy_images.jpg"), os.path.join(here, "galaxy_images.csv")
    if not (os.path.exists(sheet) and os.path.exists(table)):
        return {}, pd.DataFrame()
    from PIL import Image
    im = np.asarray(Image.open(sheet).convert("RGB")); t = pd.read_csv(table, index_col=0)
    w, h = im.shape[1] // (t.column.max() + 1), im.shape[0] // (t.row.max() + 1)
    return {gid: im[r.row * h:(r.row + 1) * h, r.column * w:(r.column + 1) * w] for gid, r in t.iterrows()}, t


def scale_bar(width_arcmin, most=0.30):
    """Length [arcsec] and label of the longest round bar that takes at most `most` of a picture width_arcmin wide."""
    L = max(v for v in (0.5, 1, 2, 5, 10, 20, 30, 60, 120, 300, 600) if v <= max(most * 60 * width_arcmin, 0.5))
    return L, (f"{L:g}\u2033" if L < 60 else f"{L / 60:g}\u2032")


def thumbnail_figures(mm, res, zned, nrow=5, ncol=5, label=9.0, big=7.0, small=6.0, order="z", pictures=None, mond=False):
    """All galaxies on pages of nrow x ncol panels. Above each curve is a picture of the galaxy with its major axis
    horizontal (fetch_galaxy_images.py), with a scale bar in arcseconds or arcminutes; above the picture are the name of the galaxy and the redshift
    listed by NED. A dagger after the name marks a picture with a survey artifact. The curve panel shows the measured
    speeds and the fit with the term; its horizontal axis is the angular radius, r/D with SPARC's distance D, in arcminutes.
    mond=True adds the MOND fit to each panel (not used for the paper).
    order="z" (the paper) gives one sequence in order of redshift and "slope" one in order of outer slope; "survey" groups
    the galaxies by the survey of the picture, each group starting on a new row with a card that names the survey, in
    order of redshift within a group; "shape" groups them by the shape of the curve. No type is smaller than 6 points. Returns one figure per page."""
    pics, ptab = load_pictures() if pictures is None else pictures

    def panel(ax, g, r):
        a = arrays(g); s = 0.0 if not np.isfinite(r.R_own) else (C_KMS / r.R_own / 1e3) ** 2
        x = arcmin(g.r.values, r.D)
        vm = vmond(a, r.ups_mond) if mond else np.zeros(1)
        if mond:
            ax.plot(x, vm, color=OK["blue"], lw=0.9, ls=(0, (4, 1.5)))
        ax.plot(x, vmodel(a, r.ups_own, s), color=OK["vermilion"], lw=1.0)
        ax.errorbar(x, g.Vobs, yerr=g.eV, fmt="o", ms=1.3, mew=0, color="0.1", elinewidth=0.4, capsize=0, zorder=5)
        top = max((g.Vobs + g.eV).max(), vmodel(a, r.ups_own, s).max(), vm.max())
        ax.set_ylim(0, 1.08 * top); ax.set_xlim(0, x.max() * 1.06)
        ax.xaxis.set_major_locator(MaxNLocator(3, steps=[1, 2, 5, 10])); ax.yaxis.set_major_locator(MaxNLocator(2, steps=[1, 2, 5, 10]))
        ax.xaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:g}"))                   # 0, 0.5, 1: no "0.0" beside the zero of the other axis
        ax.tick_params(labelsize=small, length=2, pad=1.5, width=0.5)
        for sp in ax.spines.values():
            sp.set_linewidth(0.5)

    def picture(ax, gid):
        ax.set_xticks([]); ax.set_yticks([])
        for sp in ax.spines.values():
            sp.set_visible(False)
        if ptab.source[gid] == "none":
            ax.set_facecolor("0.84"); ax.text(0.5, 0.5, "no image", transform=ax.transAxes, fontsize=small, color="0.3", ha="center", va="center")
            return
        ax.imshow(pics[gid], interpolation="none", aspect="auto"); ax.set_xticks([]); ax.set_yticks([])    # the PDF keeps the pixels of the picture
        L, label = scale_bar(ptab.width_arcmin[gid]); f = L / (60 * ptab.width_arcmin[gid])              # bar length as a fraction of the width
        edge = [pe.withStroke(linewidth=1.6, foreground="0.05")]
        ax.plot([0.05, 0.05 + f], [0.09, 0.09], transform=ax.transAxes, color="white", lw=1.1, solid_capstyle="butt", path_effects=edge)
        ax.text(0.05, 0.15, label, transform=ax.transAxes, fontsize=small, color="white", va="bottom", ha="left", path_effects=edge)

    def card(ax, name, rule, n):
        ax.axis("off")
        ax.text(0.0, 1.0, name, transform=ax.transAxes, fontsize=big, fontweight="bold", va="top", linespacing=1.25)
        ax.text(0.0, 1.0 - 0.17 * (1 + name.count("\n")) - 0.08, f"{n} galaxies\n{rule}", transform=ax.transAxes, fontsize=small, va="top",
                linespacing=1.4, color="0.2")

    def low(gid):                                         # redshift from NED; without it, the angular diameter of the curve
        if gid in zned.index:
            return fmt_z(zned[gid])
        d = 2 * arcmin(mm[mm.ID == gid].r.values, res.loc[gid].D).max()
        return (f"{d:.1f}" if d < 9.95 else f"{d:.0f}") + "\u2032"

    def block(name, rule, ids_):                          # a group: its card, its galaxies, blanks to the end of the row
        b = [("card", name, rule, len(ids_))] + [("gal", gid) for gid in ids_]
        return b + [None] * (-len(b) % ncol)

    cells = []
    if order == "survey" and len(ptab):                   # groups by the survey of the picture, in order of redshift within a group
        for src in [k for k in SURVEY_NAMES if (ptab.source == k).any()]:
            sub = [gid for gid in ptab.index[ptab.source == src] if gid in res.index]
            sub = list(zned.reindex(sub).sort_values(na_position="last", kind="stable").index)
            cells += block(SURVEY_NAMES[src], "in order of redshift", sub)
    elif order == "shape":                                # groups by shape, in order of outer slope within a group
        for name, rule, f in SHAPES + [("no slope", "too few points", lambda x: x.isna())]:
            sub = res[f(res.slope_out)]
            sub = sub.sort_values("slope_out", ascending=False, kind="stable") if sub.slope_out.notna().any() else sub.sort_index()
            cells += block(name.capitalize(), rule, list(sub.index))
    else:                                                 # one sequence without groups: "z" (redshift, rising) or "slope" (outer slope, falling)
        key = zned.reindex(res.index) if order != "slope" else res.slope_out
        cells = [("gal", gid) for gid in key.sort_values(ascending=(order != "slope"), na_position="last", kind="stable").index]
    per = nrow * ncol; pages = [cells[i:i + per] for i in range(0, len(cells), per)]; figs = []
    W, FULL, BOT, TOP = 5.9, 7.9, 0.60, 0.17                          # page width and full height, bottom and top margins [in]
    LEFT, RIGHT, COL = 0.47, 0.03, 0.2025                             # side margins and gap between columns [in]
    pw = (W - LEFT - RIGHT - (ncol - 1) * COL) / ncol                 # panel width [in]
    NAME, GAP, TICK, ROW = 0.10, 0.035, 0.13, 0.11                    # name line, picture-to-curve gap, tick labels, gap between rows [in]
    ih = pw / 1.5 if pics else 0.0                                    # picture height [in]: 3:2 frames
    pitch = (FULL - BOT - TOP + ROW) / nrow                           # row pitch [in], the same on every page
    ph = pitch - NAME - ih - (GAP if pics else 0.0) - TICK - ROW      # height of the curve panel [in]
    for page in pages:
        nr = int(np.ceil(len(page) / ncol))
        H = BOT + TOP + nr * pitch - ROW                              # a short last page is only as tall as its rows
        fig = plt.figure(figsize=(W, H))
        for k, c in enumerate(page):
            if c is None:
                continue
            i, j = divmod(k, ncol); x0 = LEFT + j * (pw + COL); ytop = H - TOP - i * pitch - NAME          # top of the picture [in]
            if c[0] == "card":
                card(fig.add_axes([x0 / W, (ytop - ih - GAP - ph) / H, pw / W, (ih + GAP + ph) / H]), *c[1:]); continue
            gid = c[1]
            panel(fig.add_axes([x0 / W, (ytop - ih - (GAP if pics else 0.0) - ph) / H, pw / W, ph / H]), mm[mm.ID == gid], res.loc[gid])
            flaw = gid in pics and isinstance(ptab.flaw[gid], str) and ptab.flaw[gid] != ""
            if gid in pics:
                picture(fig.add_axes([x0 / W, (ytop - ih) / H, pw / W, ih / H]), gid)
            fig.text(x0 / W, (ytop + 0.022) / H, pretty(gid) + ("\u2020" if flaw else ""), fontsize=small, color="0.3", va="bottom")
            fig.text((x0 + pw) / W, (ytop + 0.022) / H, low(gid), fontsize=small, color=OK["blue"], va="bottom", ha="right")
        xc = (LEFT + (W - RIGHT)) / 2 / W
        fig.text(xc, 0.31 / H, "angular radius (arcmin)", fontsize=label, ha="center")           # 9 pt, as in the examples figure: the exponent is 6 pt
        fig.text(0.010, (BOT + (H - BOT - TOP) / 2) / H, r"rotation velocity (km s$^{-1}$)", fontsize=label, rotation=90, va="center")
        h = [plt.Line2D([], [], marker="o", ms=2.0, mew=0, color="0.1", lw=0.5), plt.Line2D([], [], color=OK["vermilion"], lw=1.2)]
        names = ["observed", "fit"]
        if mond:
            h.append(plt.Line2D([], [], color=OK["blue"], lw=1.1, ls=(0, (4, 1.5)))); names = ["observed", r"fit with $\lambda$", "MOND"]
        leg = fig.legend(h, names, loc="lower left", bbox_to_anchor=(0.0, 0.0), ncol=len(h), fontsize=big, handlelength=2.2,
                         columnspacing=1.6, borderaxespad=0.0)
        # key to the number above each picture, on the legend row; legend and key are centered together under the panels
        kw = dict(fontsize=big)
        key = HPacker(children=[TextArea("0.0025", textprops=dict(color=OK["blue"], **kw)), TextArea(" redshift", textprops=kw)],
                      align="baseline", pad=0, sep=0)
        kbox = AnchoredOffsetbox(loc="lower left", child=key, pad=0, borderpad=0, frameon=False,
                                 bbox_to_anchor=(0.0, 0.0), bbox_transform=fig.transFigure)
        fig.add_artist(kbox); fig.canvas.draw()
        inv = fig.transFigure.inverted(); lb = leg.get_window_extent().transformed(inv); kb = kbox.get_window_extent().transformed(inv)
        tb = leg.get_texts()[0].get_window_extent().transformed(inv); gap = 0.03
        xl = xc - (lb.width + gap + kb.width) / 2
        leg.set_bbox_to_anchor((xl, 0.0), transform=fig.transFigure)
        kbox.set_bbox_to_anchor((xl + lb.width + gap, tb.y0 - (kb.height - tb.height) / 2), transform=fig.transFigure)
        figs.append(fig)
    return figs

if __name__ == "__main__":
    mm = read_mass_models(os.path.join(HERE, "MassModels_Lelli2016c.mrt"))
    gal = read_galaxy_table(os.path.join(HERE, "SPARC_Lelli2016c.mrt"))
    res = run(mm, gal)
    R_shared, res["chi2r_shared"], c_shared = shared_radius(mm, res)
    res.to_csv(os.path.join(HERE, "sparc_rotation_fits.csv"), float_format="%.5g")
    txt = statistics(res, mm, gal)
    txt += (f"\nfootnote, one R for all galaxies (ratio free): R = {R_shared:.1f} Mpc; median chi2/dof {res.chi2r_shared.median():.2f} "
            f"({int((res.chi2r_shared < GOOD).sum())} below {GOOD}); chi2 above that of gas and stars alone in {int((c_shared > res.chi2_bar + 1e-6).sum())} galaxies")
    sn_path = os.path.join(HERE, "Pantheon+SH0ES.dat")
    if os.path.exists(sn_path):                             # written by make_supernova_figure.py
        m2, g2, R_dS, ncal, nhf = desitter_distances(mm, gal, sn_path)
        res2 = run(m2, g2, full=False)
        txt += (f"\nde Sitter distances for the {nhf} Hubble-flow galaxies (R = {R_dS:.0f} Mpc from {ncal} Cepheid hosts): "
                f"median chi2/dof {res2.chi2r_own.median():.2f} (SPARC distances {res.chi2r_own.median():.2f}); "
                f"median own R {res2.R_own.median():.1f} Mpc (SPARC distances {res.R_own.median():.1f})")
    open(os.path.join(HERE, "sparc_rotation_stats.txt"), "w").write(txt + "\n"); print(txt)
    zned = read_redshifts(os.path.join(HERE, "sparc_ned_redshifts.csv"))
    save(examples_figure(mm, res, zned), os.path.join(HERE, "rotation_examples"))
    save(summary_figure(mm, res), os.path.join(HERE, "rotation_summary"))
    with matplotlib.rc_context({"savefig.bbox": "standard"}):          # every page keeps its exact size
        for old in glob.glob(os.path.join(HERE, "rotation_thumbnails_*.p*")):      # the number of pages can change
            os.remove(old)
        for k, fig in enumerate(thumbnail_figures(mm, res, zned, order="z" if len(zned) else "shape"), 1):     # the paper orders them by redshift
            save(fig, os.path.join(HERE, f"rotation_thumbnails_{k}"))
