"""DR4 exoplanet candidates with wide co-moving companions: data pull (5 Dec 2026).

Purpose: the screening sample for the question "which Gaia DR4 planet candidates are really the
pull of a wide companion star?" (generalises the Stein 2051 B result, doi:10.5281/zenodo.24851258).
This script only gathers data. It makes no claim about any candidate.

Why DR3 astrometry for the pairing: in DR4's gaia_source, stars with a non-single-star solution
(every candidate host) have empty parallax and proper motion; their astrometry lives in the NSS
tables. DR3 has a five-parameter solution for almost all of them, and DR3 is what the standard
wide-binary catalogue (El-Badry, Rix & Heintz 2021, MNRAS 506, 2269) was built from.

Steps
1. Map the 9,595 candidate DR4 source_ids to DR3 through gaiadr4.dr3_neighbourhood.
2. DR3 neighbours of each host inside a projected 3,000 au (radius = 3 * parallax arcsec),
   with neighbour parallax > half the host's (cuts unrelated
   background stars server-side).
3. Co-moving test (local, El-Badry et al. 2021 section 2): parallaxes consistent within
   3 sigma (combined), and proper-motion difference within what a bound orbit of 5 solar masses
   allows plus 2 sigma: dmu_orb = 0.44 mas/yr * (plx/mas)^1.5 * (theta/arcsec)^-0.5.
4. DR4 ids of the companions, then DR4 nss_acceleration_astro, nss_two_body_orbit and
   gaia_source rows for hosts and companions.
Outputs go to data/pairs/ with a log.json (row counts, errors, UTC time).
"""
import json
import os
import sys
import time

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(__file__))

OUT = "data/pairs"
CAND = "data/dr4_exoplanet_candidates.csv.gz"
AU_LIMIT = 3000.0


def dmu_orbit(plx_mas, theta_arcsec):
    """Largest proper-motion difference (mas/yr) a bound 5 M_sun orbit allows (El-Badry et al. 2021, eq. 3)."""
    theta = np.maximum(np.asarray(theta_arcsec, float), 1e-3)
    return 0.44 * np.asarray(plx_mas, float) ** 1.5 * theta ** -0.5


def comoving(h, n, theta_arcsec):
    """Boolean array: is neighbour n co-moving with host h? h and n are dict-like of equal-length arrays
    with parallax, parallax_error, pmra, pmra_error, pmdec, pmdec_error. Rows with a missing value are False."""
    p1, p2 = np.asarray(h["parallax"], float), np.asarray(n["parallax"], float)
    e1, e2 = np.asarray(h["parallax_error"], float), np.asarray(n["parallax_error"], float)
    dplx_ok = np.abs(p1 - p2) <= 3.0 * np.hypot(e1, e2)
    dra = np.asarray(h["pmra"], float) - np.asarray(n["pmra"], float)
    ddec = np.asarray(h["pmdec"], float) - np.asarray(n["pmdec"], float)
    dmu = np.hypot(dra, ddec)
    sig = np.hypot(np.hypot(np.asarray(h["pmra_error"], float), np.asarray(n["pmra_error"], float)),
                   np.hypot(np.asarray(h["pmdec_error"], float), np.asarray(n["pmdec_error"], float)))
    pm_ok = dmu <= dmu_orbit(p1, theta_arcsec) + 2.0 * sig
    good = np.isfinite(p1) & np.isfinite(p2) & np.isfinite(dmu) & np.isfinite(sig) & (p1 > 0)
    return good & dplx_ok & pm_ok


def neighbour_query(dr3_ids):
    idl = ",".join(str(int(i)) for i in dr3_ids)
    cols = ("source_id, ra, dec, parallax, parallax_error, pmra, pmra_error, pmdec, pmdec_error, "
            "phot_g_mean_mag, bp_rp, ruwe, radial_velocity, radial_velocity_error")
    ncols = ", ".join(f"n.{c.strip()} AS n_{c.strip()}" for c in cols.split(","))
    hcols = ", ".join(f"c.{c.strip()} AS h_{c.strip()}" for c in cols.split(","))
    return (f"SELECT {hcols}, {ncols}, "
            f"DISTANCE(POINT(c.ra, c.dec), POINT(n.ra, n.dec)) * 3600 AS sep_arcsec "
            f"FROM gaiadr3.gaia_source AS c JOIN gaiadr3.gaia_source AS n "
            f"ON 1 = CONTAINS(POINT(n.ra, n.dec), CIRCLE(c.ra, c.dec, "
            f"{AU_LIMIT / 1000.0} * c.parallax / 3600.0)) "
            f"WHERE c.source_id IN ({idl}) AND c.parallax > 0 AND n.source_id <> c.source_id "
            f"AND n.parallax > 0.5 * c.parallax")


def main():
    from dr4lookup import tap, by_ids
    os.makedirs(OUT, exist_ok=True)
    log = {"utc_start": time.strftime("%Y-%m-%d %H:%M", time.gmtime())}
    cand = pd.read_csv(CAND)
    ids4 = cand.source_id.astype("int64").unique().tolist()
    log["candidates"] = len(cand)
    log["unique_hosts"] = len(ids4)

    # 1. DR4 -> DR3 map (keep the best match per DR4 source)
    m = by_ids("gaiadr4.dr3_neighbourhood", ids4, cols="*", id_col="source_id", batch=400)
    m.columns = [c.lower() for c in m.columns]
    m = m.sort_values(["source_id", "probable_match", "angular_distance"], ascending=[True, False, True])
    m = m.drop_duplicates("source_id").rename(columns={"source_id": "dr4_source_id"})
    m.to_csv(f"{OUT}/host_dr4_dr3_map.csv", index=False)
    log["hosts_mapped_to_dr3"] = int(m.dr3_source_id.notna().sum())

    # 2. neighbours in DR3 (batches; positional self-join on the server)
    dr3 = m.dr3_source_id.dropna().astype("int64").unique().tolist()
    parts, errs = [], []
    for k in range(0, len(dr3), 150):
        try:
            parts.append(tap(neighbour_query(dr3[k:k + 150]), use_async=True))
        except Exception as e:  # keep going; report every failed batch
            errs.append({"batch_start": k, "error": repr(e)[:300]})
        time.sleep(2)
    nb = pd.concat(parts, ignore_index=True) if parts else pd.DataFrame()
    nb.columns = [c.lower() for c in nb.columns]
    nb.to_csv(f"{OUT}/neighbours_dr3.csv.gz", index=False)
    log["neighbour_rows"] = len(nb)
    log["neighbour_batch_errors"] = errs

    if len(nb):
        # 3. co-moving test
        h = {k: nb[f"h_{k}"] for k in ("parallax", "parallax_error", "pmra", "pmra_error", "pmdec", "pmdec_error")}
        n = {k: nb[f"n_{k}"] for k in ("parallax", "parallax_error", "pmra", "pmra_error", "pmdec", "pmdec_error")}
        nb["comoving"] = comoving(h, n, nb["sep_arcsec"])
        nb["sep_au"] = nb["sep_arcsec"] * 1000.0 / nb["h_parallax"]
        cm = nb[nb.comoving].copy()
        cm = cm.merge(m[["dr4_source_id", "dr3_source_id"]], left_on="h_source_id", right_on="dr3_source_id", how="left")
        cm.to_csv(f"{OUT}/comoving_pairs.csv", index=False)
        log["comoving_pairs"] = len(cm)
        log["hosts_with_comoving_partner"] = int(cm.h_source_id.nunique())

        # 4. companions' DR4 ids, then DR4 NSS rows for hosts and companions
        cm4 = by_ids("gaiadr4.dr3_neighbourhood", cm.n_source_id.astype("int64").unique().tolist(),
                     cols="*", id_col="dr3_source_id", batch=400)
        cm4.columns = [c.lower() for c in cm4.columns]
        cm4 = cm4.sort_values(["dr3_source_id", "probable_match", "angular_distance"], ascending=[True, False, True])
        cm4 = cm4.drop_duplicates("dr3_source_id")
        cm4.to_csv(f"{OUT}/companion_dr3_dr4_map.csv", index=False)
        all4 = sorted(set(cm.dr4_source_id.dropna().astype("int64")) | set(cm4.source_id.dropna().astype("int64")))
        log["dr4_ids_for_nss"] = len(all4)
        for table in ("nss_acceleration_astro", "nss_two_body_orbit", "gaia_source"):
            try:
                cols = "*" if table != "gaia_source" else (
                    "source_id, ra, dec, parallax, parallax_error, pmra, pmra_error, pmdec, pmdec_error, "
                    "phot_g_mean_mag, bp_rp, ruwe, radial_velocity, radial_velocity_error, astrometric_params")
                d = by_ids(f"gaiadr4.{table}", all4, cols=cols, batch=400)
                d.to_csv(f"{OUT}/dr4_{table}.csv", index=False)
                log[f"dr4_{table}"] = len(d)
            except Exception as e:
                log[f"dr4_{table}_error"] = repr(e)[:300]
            time.sleep(2)

    log["utc_end"] = time.strftime("%Y-%m-%d %H:%M", time.gmtime())
    json.dump(log, open(f"{OUT}/log.json", "w"), indent=1, default=str)
    print(json.dumps(log, indent=1, default=str))


if __name__ == "__main__":
    main()
