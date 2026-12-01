"""
Redshifts of the 175 SPARC galaxies from the NASA/IPAC Extragalactic Database (NED).

For each galaxy in SPARC_Lelli2016c.mrt the script asks NED's name-lookup service
(https://ned.ipac.caltech.edu/srs/ObjectLookup) for the object and stores NED's preferred name,
position and redshift with its uncertainty and reference code. Names that NED does not list in SPARC's
form are tried in other forms (for example 'LSBC F563-01' for F563-1 and 'ESO 563- G 021' for ESO563-G021).

Usage:   python fetch_ned_redshifts.py
Output:  sparc_ned_redshifts.csv (read by make_rotation_figures.py)
Requires: requests, certifi, pandas; make_rotation_figures.py and SPARC_Lelli2016c.mrt next to this script.
"""
import os, re, sys, time
import certifi, requests, pandas as pd
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
URL = "https://ned.ipac.caltech.edu/srs/ObjectLookup"


def variants(gid):
    k = re.match(r"^(NGC|UGCA|UGC|IC|DDO)0*(\d.*)$", gid)
    if k: return [f"{k.group(1)} {k.group(2)}"]
    k = re.match(r"^PGC0*(\d+)$", gid)
    if k: return [f"PGC {k.group(1)}", f"LEDA {k.group(1)}"]
    k = re.match(r"^ESO0*(\d+)-G0*(\d+)$", gid)
    if k: return [f"ESO {int(k.group(1)):03d}- G {int(k.group(2)):03d}", f"ESO {int(k.group(1))}-G{int(k.group(2))}"]
    k = re.match(r"^([FD])(\d+)-(V?)(\d+)$", gid)
    if k:
        a, n1, v, n2 = k.groups(); n2 = int(n2)
        return [f"LSBC {a}{n1}-{v}{n2:02d}", f"LSBC {a}{n1}-{v}{n2}", f"{a}{n1}-{v}{n2}"]
    k = re.match(r"^KK98-(\d+)$", gid)
    if k: return [f"[KK98] {k.group(1)}", f"KK98 {k.group(1)}"]
    return {"CamB": ["Camelopardalis B", "Cam B"]}.get(gid, [gid])


def lookup(name, tries=3):
    for _ in range(tries):
        q = requests.get(URL, params={"name": name, "aliases": "false"}, timeout=40, verify=certifi.where())
        if q.status_code == 200:
            j = q.json()
            return j if j.get("ResultCode") == 3 and j.get("Preferred") else None
        time.sleep(2)
    return None


if __name__ == "__main__":
    import make_rotation_figures as m
    gal = m.read_galaxy_table(os.path.join(HERE, "SPARC_Lelli2016c.mrt"))
    rows = []
    for gid in gal.index:
        row = dict(ID=gid)
        for name in variants(gid):
            j = lookup(name); time.sleep(0.25)
            if j:
                p = j["Preferred"]; z = p.get("Redshift") or {}; pos = p.get("Position") or {}
                row.update(name_queried=name, ned_preferred_name=p.get("Name"), z=z.get("Value"), z_unc=z.get("Uncertainty"), z_ref=z.get("RefCode"),
                           ra_deg=pos.get("RA"), dec_deg=pos.get("Dec"))
                break
        rows.append(row)
    t = pd.DataFrame(rows).set_index("ID"); t.to_csv(os.path.join(HERE, "sparc_ned_redshifts.csv"))
    print(f"{t.z.notna().sum()} of {len(t)} galaxies with a redshift")
