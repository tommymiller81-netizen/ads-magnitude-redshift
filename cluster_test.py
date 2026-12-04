"""Cluster test of the lambda term (section "Clusters of galaxies").

For each cluster, the radius R of the term (c r/R)^2 that supplies, at radius r, the part of the
circular speed squared G M(<r)/r not supplied by gas and stars:

    (c r / R)^2 = G M (1 - f_gas - f_star) / r      ->      R = c r^(3/2) / sqrt(G M (1 - f_gas - f_star))

Data: cluster_data_table.csv, the 12 X-COP clusters with hydrostatic masses (Ettori et al. 2019,
A&A 621, A39, Table 1) and gas fractions (Eckert et al. 2019, A&A 621, A40, Table 2), both for
H0 = 70 km/s/Mpc. The stellar fraction is the single value adopted by Eckert et al. (their eq. 4),
0.015, at both radii. r500 and r200 are the radii inside which the mean density is 500 and 200
times the critical density. Writes cluster_stats.txt and cluster_implied_R.csv.

De Sitter distances. The published radii and masses rest on angular-diameter distances of the
standard model (flat, Omega_m = 0.3, H0 = 70). With the de Sitter relation of the paper,
D = R_dS sqrt(1 - (1+z)^-2) with R_dS = 253 Mpc (the Cepheid calibration of the rotation section),
each distance changes by the factor q = D / d_A. A radius scales as q, a hydrostatic mass as q, and
a gas mass as q^(5/2), so the gas fraction scales as q^(3/2); the stellar fraction is left at 0.015.
R then scales as q sqrt[(1 - f_gas - f_star) / (1 - q^(3/2) f_gas - f_star)].
"""
import numpy as np, pandas as pd

G, C = 6.6743e-11, 299792458.0                      # SI
MPC, MSUN = 3.0856775814913673e22, 1.98847e30
R_ROTATION = 46.2                                   # median R of the rotation fits [Mpc] (sparc_rotation_stats.txt)
F_STAR = 0.015                                      # Eckert et al. 2019, eq. 4
H0, OMEGA_M = 70.0, 0.3                             # cosmology of the published masses
R_DESITTER = 253.0                                  # de Sitter radius from the Cepheid calibration [Mpc]

def d_angular(z, n=2001):
    """Angular-diameter distance [Mpc], flat model with OMEGA_M and H0."""
    u = np.linspace(0.0, z, n); y = 1.0 / np.sqrt(OMEGA_M * (1 + u) ** 3 + 1 - OMEGA_M)
    return C / 1e3 / H0 * np.sum((y[1:] + y[:-1]) / 2 * np.diff(u)) / (1 + z)

def d_desitter(z):
    return R_DESITTER * np.sqrt(1 - (1 + z) ** -2)

def R_implied(r_kpc, M_1e14, f_baryon):
    r = r_kpc * 1e-3 * MPC; M_missing = M_1e14 * 1e14 * MSUN * (1 - f_baryon)
    return C * r ** 1.5 / np.sqrt(G * M_missing) / MPC

def main():
    t = pd.read_csv("cluster_data_table.csv")
    x = t[(t["sample"] == "X-COP") & t.fgas_500.notna()].copy()
    x["R_r500_Mpc"] = R_implied(x.r500_kpc, x.M500_1e14Msun, x.fgas_500 + F_STAR)
    x["R_r200_Mpc"] = R_implied(x.r200_kpc, x.M200_1e14Msun, x.fgas_200 + F_STAR)
    x["v_circ_r500_kms"] = np.sqrt(G * x.M500_1e14Msun * 1e14 * MSUN / (x.r500_kpc * 1e-3 * MPC)) / 1e3
    out = []; add = out.append
    add(f"clusters: {len(x)} (X-COP; hydrostatic masses, H0 = 70)")
    add(f"median r500 {x.r500_kpc.median() / 1e3:.2f} Mpc, median r200 {x.r200_kpc.median() / 1e3:.2f} Mpc")
    add(f"gas + stars as a fraction of the mass: median {np.median(x.fgas_500 + F_STAR):.3f} inside r500, {np.median(x.fgas_200 + F_STAR):.3f} inside r200 (stars {F_STAR} adopted for all)")
    for k, lab in (("R_r500_Mpc", "r500"), ("R_r200_Mpc", "r200")):
        add(f"R at {lab}: median {x[k].median():.0f} Mpc, range {x[k].min():.0f} to {x[k].max():.0f}")
    ratio = x.R_r200_Mpc / x.R_r500_Mpc
    add(f"R at r200 over R at r500: median {ratio.median():.2f}, range {ratio.min():.2f} to {ratio.max():.2f}; above 1 in {(ratio > 1).sum()} of {len(x)}")
    add(f"circular speed sqrt(G M500 / r500): median {x.v_circ_r500_kms.median():.0f} km/s")
    for lab in ("500", "200"):
        g = G * x[f"M{lab}_1e14Msun"] * 1e14 * MSUN * (1 - x[f"fgas_{lab}"] - F_STAR) / (x[f"r{lab}_kpc"] * 1e-3 * MPC) ** 2
        add(f"acceleration not supplied by gas and stars at r{lab}: median {g.median():.2e} m/s^2, range {g.min():.2e} to {g.max():.2e} (galaxies, sparc_rotation_stats.txt: median 3.4e-11)")
    q = np.array([d_desitter(z) / d_angular(z) for z in x.z])
    add(f"de Sitter distances (R = {R_DESITTER:.0f} Mpc) over published distances: median {np.median(q):.2f}, range {q.min():.2f} to {q.max():.2f} (z {x.z.min()} to {x.z.max()})")
    for lab in ("500", "200"):
        fg = x[f"fgas_{lab}"]; R0 = x[f"R_r{lab}_Mpc"]
        Rq = R0 * q * np.sqrt((1 - fg - F_STAR) / (1 - q ** 1.5 * fg - F_STAR))
        add(f"R at r{lab} with de Sitter distances: median {Rq.median():.0f} Mpc, range {Rq.min():.0f} to {Rq.max():.0f} (distance factor alone: median {(R0 * q).median():.0f}); median radius {np.median(x[f'r{lab}_kpc'] * q) / 1e3:.2f} Mpc")
    add(f"term with the rotation median R = {R_ROTATION} Mpc at the median r500: c r/R = {C * x.r500_kpc.median() * 1e-3 / R_ROTATION / 1e3:.0f} km/s")
    add("Jackson 1970 (MNRAS 148, 249), lambda in s^-2 converted with R = c sqrt(3/|lambda|): "
        + ", ".join(f"{lam:.1e} -> {C * np.sqrt(3 / lam) / MPC:.0f} Mpc" for lam in (2.9e-33, 7.3e-34, 5.0e-34, 1.3e-34)))
    open("cluster_stats.txt", "w").write("\n".join(out) + "\n"); print("\n".join(out))
    x[["name", "z", "r500_kpc", "M500_1e14Msun", "fgas_500", "R_r500_Mpc", "r200_kpc", "M200_1e14Msun", "fgas_200", "R_r200_Mpc", "v_circ_r500_kms"]].round(3).to_csv("cluster_implied_R.csv", index=False)

if __name__ == "__main__":
    main()
