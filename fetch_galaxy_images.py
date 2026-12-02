#!/usr/bin/env python3
"""Pictures of the 175 SPARC galaxies for the rotation-curve pages (make_rotation_figures.py).

Writes galaxy_images.jpg, one sheet of 432 x 288 pixel tiles, and galaxy_images.csv, which lists for each
galaxy its tile, the survey the picture comes from, the width of the picture on the sky and the position angle
that was turned to the horizontal.

Each picture is centered on the galaxy (coordinates from NED, sparc_ned_redshifts.csv), turned so that the major
axis is horizontal, and cropped so that the visible galaxy fills the frame: the long axis spans the width unless
the galaxy is too round for the 3:2 frame, in which case it spans the height. All cutouts come from the hips2fits
service of the Centre de Donnees astronomiques de Strasbourg (CDS).

  1. Size and orientation. Diameter D25, axis ratio and position angle from HyperLEDA (VizieR VII/237, kept in
     galaxy_hyperleda.csv). Where the
     position angle is missing, or differs by more than 20 deg from that of clearly elongated light on the plate,
     it is measured from the red plate of the Second Digitized Sky Survey (DSS2), by
     second moments of the light joined to the center; galaxies that come out round are left north up.
  2. Picture. The first of these surveys that covers the whole frame: the Sloan Digital Sky Survey (SDSS, DR9 color),
     Pan-STARRS1 (north of declination -30 deg), SkyMapper DR4 (the far south). galaxy_image_notes.csv can name another
     survey for a galaxy whose picture has a defect, and records defects that remain; these are marked in the figure.
     The photographic Digitized Sky Survey is not reproduced: its pictures are licensed for non-commercial use only.
  3. Brightness. The sky level is set to black and a power-law stretch is applied (exponent 0.6 to 0.75, raised toward
     1 if more than 3% of the frame would saturate), separately for each picture.

Downloads are kept in galaxy_image_cache/ so that a second run does not repeat them.
"""
import hashlib, os, sys, time
import numpy as np, pandas as pd, requests, certifi
from PIL import Image
from astropy.io import fits
from scipy import ndimage as ndi
from scipy.ndimage import gaussian_filter

HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
import make_rotation_figures as mrf

HIPS2FITS = "https://alasky.cds.unistra.fr/hips-image-services/hips2fits"
VIZIER = "https://vizier.cfa.harvard.edu/viz-bin/asu-tsv"
DSS_RED = "CDS/P/DSS2/red"                # used only to measure the orientation; no plate is reproduced
CACHE = os.path.join(HERE, "galaxy_image_cache")
ASPECT, TILE = 1.5, (432, 288)          # frame width / height; tile size in pixels
WIDE = (800, 600)                       # size of the downloaded frame, cropped afterwards
SCALE = WIDE[0] / 400                   # lengths in pixels below are given for a frame 400 pixels wide
NCOL = 14                               # tiles per row of the sheet


def download(name, params, url=HIPS2FITS, valid=lambda b: len(b) >= 2000):
    """Fetch url with params into the cache, under a name that carries a digest of the request, so that a changed
    request is never answered from an old file. Raises if no valid answer comes."""
    stem, ext = os.path.splitext(name)
    digest = hashlib.sha1(repr((url, sorted(params.items()))).encode()).hexdigest()[:10]
    path = os.path.join(CACHE, f"{stem}_{digest}{ext}")
    if os.path.exists(path) and valid(open(path, "rb").read()):
        return path
    for attempt in range(8):
        try:
            r = requests.get(url, params=params, timeout=120, verify=certifi.where())
            if r.status_code == 200 and valid(r.content):
                open(path, "wb").write(r.content); return path
        except requests.RequestException:
            pass
        time.sleep(3 + 4 * attempt)
    raise RuntimeError(f"download failed: {name}")


def cutout(name, hips, ra, dec, fov_arcmin, size, rot=0.0, fmt="jpg"):
    return download(name, dict(hips=hips, ra=round(float(ra), 6), dec=round(float(dec), 6), fov=round(fov_arcmin / 60, 6), width=size[0],
                               height=size[1], projection="TAN", rotation_angle=round(float(rot), 2), format=fmt))


def hyperleda(gid, ra, dec, table={}):
    """log D25 [0.1 arcmin], log axis ratio and position angle of the largest galaxy within 90 arcsec (NaN where
    the catalog has none). The values are kept in galaxy_hyperleda.csv; a galaxy that is not in that file is looked
    up at VizieR and added to it. A VizieR error page is not accepted as an answer."""
    path = os.path.join(HERE, "galaxy_hyperleda.csv")
    if not table and os.path.exists(path):
        table.update(pd.read_csv(path, index_col=0).to_dict("index"))
    if gid not in table:
        got = download(f"{gid}_leda.tsv", {"-source": "VII/237/pgc", "-c": f"{ra:.6f} {dec:+.6f}", "-c.rs": 90,
                                            "-out": "PGC,logD25,logR25,PA,_r", "-sort": "_r", "-out.max": 5}, url=VIZIER,
                       valid=lambda b: b.startswith(b"#") and b"Error=" not in b and b"VII/237" in b)
        rows = [l.split("\t") for l in open(got).read().splitlines() if l and not l.startswith("#")][3:]
        num = lambda s: float(s) if s.strip() else np.nan
        rows = [tuple(num(v) for v in r[:5]) for r in rows if len(r) >= 5]
        best = max(rows, key=lambda r: (r[1] if np.isfinite(r[1]) else -9) - r[4] / 60.0) if rows else (np.nan,) * 5
        table[gid] = dict(zip(("PGC", "logD25", "logR25", "PA", "separation_arcsec"), best))
        pd.DataFrame.from_dict(table, orient="index").rename_axis("ID").to_csv(path)
    t = table[gid]
    return t["logD25"], t["logR25"], t["PA"]


def plate_moments(path, thr=3.0, smooth=1.5):
    """position angle [deg, north through east], semi-major axis [fraction of the half frame] and axis ratio of
    the light joined to the center of a north-up red plate; None if nothing is there"""
    d = fits.getdata(path).astype(float); d = np.where(np.isfinite(d), d, np.nanmedian(d))[::-1]
    n = d.shape[0]; s = gaussian_filter(d, smooth); med = np.median(s); sig = 1.4826 * np.median(np.abs(s - med)) + 1e-9
    lab, nl = ndi.label(s > med + thr * sig); yy, xx = np.indices(d.shape); c = (n - 1) / 2; best = None
    for k in range(1, nl + 1):
        m = lab == k; npx = m.sum()
        if npx >= 12 and np.hypot(xx[m] - c, yy[m] - c).min() < 0.08 * n and (best is None or npx > best[1]):
            best = (k, npx)
    if best is None:
        return None
    m = lab == best[0]; w = np.clip(s[m] - med, 0, 15 * sig)                 # clipped weights: bright stars count little
    x = xx[m] - np.average(xx[m], weights=w); y = yy[m] - np.average(yy[m], weights=w)
    ev, evec = np.linalg.eigh(np.cov(np.vstack([x, y]), aweights=w)); v = evec[:, 1]
    pa = np.degrees(np.arctan2(-v[0], -v[1])) % 180                          # east is left, north is up
    return pa, np.percentile(np.abs(x * v[0] + y * v[1]), 97) / (n / 2), np.sqrt(ev[0] / ev[1])


def load(path):
    return np.asarray(Image.open(path).convert("RGB")) / 255.0


def covered(path):
    a = load(path)                                                           # outside a survey the service returns white (or black)
    return (a.min(axis=2) > 0.98).mean() < 0.02 and (a.max(axis=2) < 0.01).mean() < 0.5


def complete(path):
    a = load(path)                                                           # SDSS: no pixel without data (pure black) in the frame
    return (a.max(axis=2) == 0).mean() < 0.01 and (a.min(axis=2) > 0.98).mean() < 0.01


# Surveys in order of preference: name -> (cache tag, HiPS, exponent of the stretch, declinations served, test of coverage).
# All three release their pictures for reuse with credit; the photographic Digitized Sky Survey does not (non-commercial only).
SURVEYS = {"SDSS": ("sdss", "CDS/P/SDSS9/color", 0.6, lambda dec: True, complete),
           "Pan-STARRS1": ("ps1", "CDS/P/PanSTARRS/DR1/color-z-zg-g", 0.75, lambda dec: dec > -30, covered),
           "SkyMapper": ("skymapper", "CDS/P/SkyMapper/DR4/color", 0.7, lambda dec: dec < 16, covered)}


def extent(a, ap, bp, thr=3.0):
    """signal in the core in units of the sky noise, and the visible half-width and half-height [pixels] of the
    galaxy at the center of a frame in which its catalog semi-axes are ap and bp pixels"""
    lum = gaussian_filter(a.mean(axis=2), 2.0 * SCALE); H, W = lum.shape; yy, xx = np.indices(lum.shape); xc, yc = (W - 1) / 2, (H - 1) / 2
    sky = ((xx - xc) / (1.45 * ap)) ** 2 + ((yy - yc) / max(1.45 * bp, 0.5 * ap)) ** 2 > 1
    med = np.median(lum[sky]); sig = max(1.4826 * np.median(np.abs(lum[sky] - med)), 0.004)
    core = ((xx - xc) / (0.5 * ap)) ** 2 + ((yy - yc) / (0.5 * bp)) ** 2 < 1
    vis = np.median((lum[core] - med) / sig)
    lab, nl = ndi.label(lum > med + thr * sig); k = lab[int(round(yc)), int(round(xc))]
    if k == 0:
        d = int(8 * SCALE); near = lab[int(yc) - d:int(yc) + d + 1, int(xc) - d:int(xc) + d + 1]; ks = near[near > 0]
        if len(ks) == 0:
            return vis, ap, bp
        k = np.bincount(ks).argmax()
    m = lab == k
    hx = np.percentile(np.abs(xx[m] - xc), 97); hy = np.percentile(np.abs(yy[m] - yc), 97)
    return vis, float(np.clip(hx, 0.6 * ap, 1.45 * ap)), float(np.clip(hy, 0.6 * bp, 1.45 * max(bp, 0.3 * ap)))


def brighten(a, gamma):
    sky = np.percentile(a.reshape(-1, 3), 30, axis=0)                        # sky level of each color, so that the sky comes out neutral
    a = np.clip((a - sky) / max(1 - sky.max(), 1e-6), 0, 1)
    for g in np.arange(gamma, 1.0001, 0.1):                                  # milder stretch if the frame would saturate
        b = a ** g
        if (b.max(axis=2) > 0.97).mean() <= 0.03:
            break
    return b


def crop(a, hx, hy, margin=1.08):
    H, W = a.shape[:2]; xc, yc = (W - 1) / 2, (H - 1) / 2
    w2 = min(max(margin * hx, ASPECT * margin * hy), W / 2 - 1, ASPECT * (H / 2 - 1)); h2 = w2 / ASPECT
    box = tuple(int(round(v)) for v in (xc - w2, yc - h2, xc + w2, yc + h2))
    im = Image.fromarray(np.round(255 * a).astype(np.uint8)).crop(box).resize(TILE, Image.LANCZOS)
    return im, 2 * w2


if __name__ == "__main__":
    os.makedirs(CACHE, exist_ok=True)
    mm = mrf.read_mass_models(os.path.join(HERE, "MassModels_Lelli2016c.mrt"))
    gal = mrf.read_galaxy_table(os.path.join(HERE, "SPARC_Lelli2016c.mrt"))
    ned = pd.read_csv(os.path.join(HERE, "sparc_ned_redshifts.csv")).set_index("ID")
    nfile = os.path.join(HERE, "galaxy_image_notes.csv")   # per galaxy: a survey to use instead of the first that covers it; a flaw to mark
    NOTES = pd.read_csv(nfile, index_col=0).to_dict("index") if os.path.exists(nfile) else {}
    stem = "galaxy_images"
    ids = list(gal.index); rows = []; sheet = Image.new("RGB", (NCOL * TILE[0], int(np.ceil(len(ids) / NCOL)) * TILE[1]))
    for k, gid in enumerate(ids):
        ra, dec = ned.ra_deg[gid], ned.dec_deg[gid]
        rmax = float(mrf.arcmin(mm[mm.ID == gid].r.values, gal.D[gid]).max())          # last measured radius [arcmin]
        logd, logr, pa_cat = hyperleda(gid, ra, dec)
        mom = plate_moments(cutout(f"{gid}_red.fits", DSS_RED, ra, dec, 2 * rmax, (200, 200), fmt="fits"))
        pa_img, a_img, q_img = (mom[0], mom[1] * rmax, mom[2]) if mom else (np.nan, np.nan, np.nan)
        a = 10 ** logd / 20 if np.isfinite(logd) else (a_img if np.isfinite(a_img) else rmax / 2)   # semi-major axis [arcmin]
        q = float(np.clip(10 ** -logr if np.isfinite(logr) else (q_img if np.isfinite(q_img) else 1.0), 0.15, 1.0))
        differ = np.isfinite(pa_cat) and np.isfinite(pa_img) and q_img < 0.7 and abs((pa_img - pa_cat + 90) % 180 - 90) > 20
        if np.isfinite(pa_cat) and not differ:
            pa, origin = pa_cat, "HyperLEDA"
        elif np.isfinite(pa_img) and q_img < 0.85:
            pa, origin = pa_img, "plate"
        else:
            pa, origin = 90.0, "north up"
        a_gen = max(a, a_img) if np.isfinite(a_img) and a_img < 2.2 * a else a
        fov = 3.2 * a_gen; ap = a_gen / (fov / WIDE[0]); bp = ap * q                   # frame width [arcmin]; semi-axes [pixels]
        wide = lambda tag, hips: cutout(f"{gid}_{tag}.bin", hips, ra, dec, fov, WIDE, rot=90 - pa)
        def take(name):                                    # the picture from one survey, or None if the survey does not cover the galaxy
            tag, hips, gamma, where, full = SURVEYS[name]
            if not where(dec):
                return None
            path = wide(tag, hips)
            return (path, name, gamma) if full(path) else None
        order = ([NOTES[gid]["use"]] if gid in NOTES and isinstance(NOTES[gid]["use"], str) else []) + list(SURVEYS)
        got = next((g for g in (take(n) for n in order) if g), None)
        if got is None:                                    # no picture: a gray tile; the figure writes "no image" on it
            im, w_px, source, vis = Image.new("RGB", TILE, (214, 214, 214)), 2 * 1.08 * max(ap, ASPECT * bp), "none", np.nan
        else:
            path, source, gamma = got
            vis, hx, hy = extent(load(path), ap, bp)
            im, w_px = crop(brighten(load(path), gamma), hx, hy)
        flaw = NOTES[gid]["flaw"] if gid in NOTES and isinstance(NOTES[gid]["flaw"], str) else ""
        sheet.paste(im, ((k % NCOL) * TILE[0], (k // NCOL) * TILE[1]))
        rows.append(dict(ID=gid, column=k % NCOL, row=k // NCOL, source=source, width_arcmin=round(w_px * fov / WIDE[0], 3),
                         position_angle=round(pa, 1), angle_from=origin, visibility=round(vis, 1), flaw=flaw,
                         logD25=logd, logR25=logr, PA_HyperLEDA=pa_cat))
        print(f"{k + 1:3d} {gid:12s} {source}", flush=True)
    sheet.save(os.path.join(HERE, stem + ".jpg"), quality=90, subsampling=0)
    out = pd.DataFrame(rows).set_index("ID"); out.to_csv(os.path.join(HERE, stem + ".csv"))
    print(out.source.value_counts().to_string()); print(out.angle_from.value_counts().to_string())
