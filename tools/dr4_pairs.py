"""DR4 exoplanet candidates with wide co-moving companions: data pull (5 Dec 2026, audit round 1 fixes).

Purpose: the screening sample for the question "which Gaia DR4 planet candidates are really the
pull of a wide companion star?" (generalises the Stein 2051 B result, doi:10.5281/zenodo.24851258).
This script only gathers data. It makes no claim about any candidate.

Why DR3 astrometry for the pairing: in DR4's gaia_source, stars with a non-single-star solution
(every candidate host) have empty parallax and proper motion; their astrometry lives in the NSS
tables. DR3 has a five-parameter solution for almost all of them, and DR3 is what the standard
wide-binary catalogue (El-Badry, Rix & Heintz 2021, MNRAS 506, 2269; "EB21") was built from.

Steps
1. Map the candidate DR4 source_ids to DR3 through gaiadr4.dr3_neighbourhood, keeping only rows with
   probable_match = True. A host with no such row falls back to the same id in DR3 (DR4 keeps most
   DR3 ids; about 0.2% have no neighbourhood row). Counts of each route are logged.
2. Check which mapped hosts exist in DR3 and have a positive parallax; the others are counted and listed
   (hosts_no_dr3_parallax, hosts_not_in_dr3) instead of silently vanishing.
3. DR3 neighbours of each host inside a projected 3,000 au (radius = 3 * parallax arcsec), keeping
   neighbours with parallax > half the host's, plus any neighbour within 5 arcsec that has no parallax
   (2-parameter solutions next to bright stars; written to unmeasured_neighbours.csv, never paired).
4. Co-moving test (local, EB21 section 2):
   - both stars parallax_over_error > 5 and parallax_error < 2 mas;
   - |plx1 - plx2| < b * sqrt(e1^2 + e2^2), with b = 6 below 4 arcsec and 3 beyond (EB21 eq. 2);
   - proper-motion difference <= dmu_orbit + 2 sigma_dmu, with sigma_dmu projected on the direction of the
     difference (EB21 eq. 5) and dmu_orbit = 0.44 mas/yr * (plx/mas)^1.5 * (theta/arcsec)^-0.5, a circular
     orbit of 5 solar masses (EB21 eq. 6).
   Pairs closer than 0.5 arcsec are flagged possible_duplicate. Triples are kept on purpose (EB21 removes them).
5. DR4 ids of the companions (probable_match = True only, else the same id), then DR4 nss_acceleration_astro,
   nss_two_body_orbit (explicit columns: SELECT * breaks astropy's VOTable reader on a char 50x field) and
   gaia_source rows for hosts and companions.
log.json is rewritten after every step (checkpoint) and always at the end; "complete" is true only if every
step and every batch succeeded. data/pairs is emptied at the start so no earlier run's files survive.
Limits: Gaia DR3 misses many pairs closer than 1 to 2 arcsec, so "no companion found" is not "no companion";
no chance-alignment estimate yet (planned: shifted-position control and a cross-match to EB21).
"""
import json
import os
import shutil
import sys
import time

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(__file__))

OUT = "data/pairs"
CAND = "data/dr4_exoplanet_candidates.csv.gz"
AU_LIMIT = 3000.0
UNMEASURED_RADIUS_ARCSEC = 5.0
BATCH_NEIGHBOURS = 250     # async jobs: ceil(9,581 / 250) = 39, under the archive's 50-job anonymous limit
BATCH_HOSTS = 250

DR3_COLS = ["source_id", "ra", "dec", "parallax", "parallax_error", "pmra", "pmra_error", "pmdec", "pmdec_error",
            "phot_g_mean_mag", "bp_rp", "ruwe", "radial_velocity", "radial_velocity_error"]
ORBIT_COLS = ("source_id, solution_id, solution_type, subtype, flags, significance, gof, bic, ra, dec, parallax, "
              "parallax_error, pmra, pmra_error, pmdec, pmdec_error, period, period_error, t_periastron, "
              "t_periastron_error, eccentricity, eccentricity_error, a_thiele_innes, a_thiele_innes_error, "
              "b_thiele_innes, b_thiele_innes_error, f_thiele_innes, f_thiele_innes_error, g_thiele_innes, "
              "g_thiele_innes_error, semi_major_axis, semi_major_axis_error, mass_function, "
              "astrometric_jitter, astrometric_n_good_obs_al")
SOURCE_COLS = ("source_id, ra, dec, parallax, parallax_error, pmra, pmra_error, pmdec, pmdec_error, "
               "phot_g_mean_mag, bp_rp, ruwe, radial_velocity, radial_velocity_error, astrometric_params")


def dmu_orbit(plx_mas, theta_arcsec):
    """Largest proper-motion difference (mas/yr) a circular 5 M_sun orbit allows (El-Badry et al. 2021, eq. 6)."""
    theta = np.maximum(np.asarray(theta_arcsec, float), 1e-3)
    return 0.44 * np.asarray(plx_mas, float) ** 1.5 * theta ** -0.5


def comoving(h, n, theta_arcsec):
    """Boolean array: is neighbour n co-moving with host h (El-Badry et al. 2021 section 2)?
    h and n are dict-like of equal-length arrays with parallax, parallax_error, pmra, pmra_error, pmdec,
    pmdec_error. Rows with a missing value are False."""
    theta = np.asarray(theta_arcsec, float)
    p1, p2 = np.asarray(h["parallax"], float), np.asarray(n["parallax"], float)
    e1, e2 = np.asarray(h["parallax_error"], float), np.asarray(n["parallax_error"], float)
    with np.errstate(divide="ignore", invalid="ignore"):
        quality = (p1 / e1 > 5) & (p2 / e2 > 5) & (e1 < 2) & (e2 < 2)
        b = np.where(theta < 4.0, 6.0, 3.0)
        dplx_ok = np.abs(p1 - p2) < b * np.hypot(e1, e2)
        dra = np.asarray(h["pmra"], float) - np.asarray(n["pmra"], float)
        ddec = np.asarray(h["pmdec"], float) - np.asarray(n["pmdec"], float)
        dmu = np.hypot(dra, ddec)
        va = np.asarray(h["pmra_error"], float) ** 2 + np.asarray(n["pmra_error"], float) ** 2
        vd = np.asarray(h["pmdec_error"], float) ** 2 + np.asarray(n["pmdec_error"], float) ** 2
        # eq. 5; for dmu = 0 the projection is undefined: use the larger axis (conservative, tiny case)
        sig = np.where(dmu > 0, np.sqrt(va * dra ** 2 + vd * ddec ** 2) / np.where(dmu > 0, dmu, 1.0),
                       np.sqrt(np.maximum(va, vd)))
        pm_ok = dmu <= dmu_orbit(p1, theta) + 2.0 * sig
    good = np.isfinite(p1) & np.isfinite(p2) & np.isfinite(dmu) & np.isfinite(sig) & (p1 > 0) & np.isfinite(theta)
    return good & quality & dplx_ok & pm_ok


def neighbour_query(dr3_ids):
    idl = ",".join(str(int(i)) for i in dr3_ids)
    ncols = ", ".join(f"n.{c} AS n_{c}" for c in DR3_COLS)
    hcols = ", ".join(f"c.{c} AS h_{c}" for c in DR3_COLS)
    return (f"SELECT {hcols}, {ncols}, "
            f"DISTANCE(POINT(c.ra, c.dec), POINT(n.ra, n.dec)) * 3600 AS sep_arcsec "
            f"FROM gaiadr3.gaia_source AS c JOIN gaiadr3.gaia_source AS n "
            f"ON 1 = CONTAINS(POINT(n.ra, n.dec), CIRCLE(c.ra, c.dec, "
            f"{AU_LIMIT / 1000.0} * c.parallax / 3600.0)) "
            f"WHERE c.source_id IN ({idl}) AND c.parallax > 0 AND n.source_id <> c.source_id "
            f"AND (n.parallax > 0.5 * c.parallax OR (n.parallax IS NULL AND "
            f"DISTANCE(POINT(c.ra, c.dec), POINT(n.ra, n.dec)) < {UNMEASURED_RADIUS_ARCSEC / 3600.0}))")


def host_query(dr3_ids):
    idl = ",".join(str(int(i)) for i in dr3_ids)
    return f"SELECT c.source_id, c.parallax FROM gaiadr3.gaia_source AS c WHERE c.source_id IN ({idl})"


def _true(s):
    return s.astype(str).str.strip().str.lower().isin(["true", "1"])


def best_map(m, id_col):
    """Rows with probable_match True only; nearest first; one row per id_col. Returns (kept, n_rejected_ids)."""
    if m is None or len(m) == 0:
        return pd.DataFrame(columns=["source_id", "dr3_source_id"]), 0
    m = m.copy()
    m.columns = [c.lower() for c in m.columns]
    ok = _true(m["probable_match"])
    rejected = set(m.loc[~ok, id_col]) - set(m.loc[ok, id_col])
    m = m[ok].sort_values([id_col, "angular_distance"]).drop_duplicates(id_col)
    return m, len(rejected)


def _write_log(log):
    log["utc_last_write"] = time.strftime("%Y-%m-%d %H:%M:%S", time.gmtime())
    with open(f"{OUT}/log.json", "w") as f:
        json.dump(log, f, indent=1, default=str)


def main():
    if os.path.isdir(OUT):
        shutil.rmtree(OUT)
    os.makedirs(OUT, exist_ok=True)
    log = {"utc_start": time.strftime("%Y-%m-%d %H:%M", time.gmtime()), "complete": False, "errors": {}}
    try:
        _run(log)
    except Exception as e:  # anything unexpected: keep the log and the files written so far
        log["errors"]["fatal"] = repr(e)[:500]
    finally:
        log["complete"] = not log["errors"] and not log.get("neighbour_batch_errors")
        log["utc_end"] = time.strftime("%Y-%m-%d %H:%M", time.gmtime())
        _write_log(log)
        print(json.dumps(log, indent=1, default=str))


def _run(log):
    from dr4lookup import tap, by_ids
    cand = pd.read_csv(CAND)
    ids4 = cand.source_id.astype("int64").unique().tolist()
    log["candidates"] = len(cand)
    log["unique_hosts"] = len(ids4)

    # 1. DR4 -> DR3 (probable_match only; same-id fallback)
    try:
        m_raw = by_ids("gaiadr4.dr3_neighbourhood", ids4, cols="*", id_col="source_id", batch=400)
    except Exception as e:
        log["errors"]["host_map"] = repr(e)[:300]
        m_raw = None
    m, n_rej = best_map(m_raw, "source_id")
    m = m.rename(columns={"source_id": "dr4_source_id"})[["dr4_source_id", "dr3_source_id"]].copy()
    missing = sorted(set(ids4) - set(m.dr4_source_id.astype("int64")))
    m["map_route"] = "neighbourhood"
    fb = pd.DataFrame({"dr4_source_id": missing, "dr3_source_id": missing, "map_route": "same_id_fallback"})
    m = pd.concat([m, fb], ignore_index=True)
    m["dr4_source_id"] = m.dr4_source_id.astype("int64")
    m["dr3_source_id"] = m.dr3_source_id.astype("int64")
    m.to_csv(f"{OUT}/host_dr4_dr3_map.csv", index=False)
    log["hosts_mapped_neighbourhood"] = int((m.map_route == "neighbourhood").sum())
    log["hosts_same_id_fallback"] = len(missing)
    log["hosts_with_only_non_matching_rows"] = int(n_rej)
    _write_log(log)

    # 2. which hosts exist in DR3 with a usable parallax
    dr3 = m.dr3_source_id.unique().tolist()
    parts, herr = [], []
    for k in range(0, len(dr3), BATCH_HOSTS):
        try:
            parts.append(tap(host_query(dr3[k:k + BATCH_HOSTS])))
        except Exception as e:
            herr.append({"batch_start": k, "error": repr(e)[:300]})
    if herr:
        log["errors"]["host_check"] = herr
        search = dr3                      # cannot tell; let the server-side cut decide
    else:
        hp = pd.concat(parts, ignore_index=True) if parts else pd.DataFrame(columns=["source_id", "parallax"])
        hp.columns = [c.lower() for c in hp.columns]
        present = set(hp.source_id.astype("int64"))
        okp = set(hp.loc[pd.to_numeric(hp.parallax, errors="coerce") > 0, "source_id"].astype("int64"))
        not_in = sorted(set(dr3) - present)
        no_plx = sorted(present - okp)
        pd.DataFrame({"dr3_source_id": not_in}).to_csv(f"{OUT}/hosts_not_in_dr3.csv", index=False)
        pd.DataFrame({"dr3_source_id": no_plx}).to_csv(f"{OUT}/hosts_no_dr3_parallax.csv", index=False)
        log["hosts_not_in_dr3"] = len(not_in)
        log["hosts_no_dr3_parallax"] = len(no_plx)
        search = sorted(okp)
    log["hosts_searched"] = len(search)
    _write_log(log)

    # 3. neighbours in DR3 (positional self-join on the server, async, 250 hosts per job)
    parts, errs = [], []
    for k in range(0, len(search), BATCH_NEIGHBOURS):
        try:
            parts.append(tap(neighbour_query(search[k:k + BATCH_NEIGHBOURS]), use_async=True))
        except Exception as e:  # keep going; report every failed batch
            errs.append({"batch_start": k, "n_hosts": len(search[k:k + BATCH_NEIGHBOURS]), "error": repr(e)[:300]})
        time.sleep(2)
        if k % (BATCH_NEIGHBOURS * 8) == 0:
            log["neighbour_batches_done"] = k // BATCH_NEIGHBOURS + 1
            _write_log(log)
    log["neighbour_batch_errors"] = errs
    nb = pd.concat(parts, ignore_index=True) if parts else pd.DataFrame()
    nb.columns = [c.lower() for c in nb.columns]
    nb.to_csv(f"{OUT}/neighbours_dr3.csv.gz", index=False)
    log["neighbour_rows"] = len(nb)
    _write_log(log)
    if not len(nb):
        return

    # 4. co-moving test; unmeasured close neighbours kept separately
    unmeasured = nb[nb.n_parallax.isna()]
    unmeasured.to_csv(f"{OUT}/unmeasured_neighbours.csv", index=False)
    log["unmeasured_close_neighbours"] = len(unmeasured)
    nb = nb[nb.n_parallax.notna()].copy()
    keys = ("parallax", "parallax_error", "pmra", "pmra_error", "pmdec", "pmdec_error")
    h = {k: nb[f"h_{k}"] for k in keys}
    n = {k: nb[f"n_{k}"] for k in keys}
    nb["comoving"] = comoving(h, n, nb["sep_arcsec"])
    nb["sep_au"] = nb["sep_arcsec"] * 1000.0 / nb["h_parallax"]
    nb["possible_duplicate"] = nb["sep_arcsec"] < 0.5
    cm = nb[nb.comoving].copy()
    cm = cm.merge(m[["dr4_source_id", "dr3_source_id", "map_route"]], left_on="h_source_id",
                  right_on="dr3_source_id", how="left")
    cm.to_csv(f"{OUT}/comoving_pairs.csv", index=False)
    log["comoving_pairs"] = len(cm)
    log["hosts_with_comoving_partner"] = int(cm.h_source_id.nunique())
    log["possible_duplicates"] = int(cm.possible_duplicate.sum())
    _write_log(log)
    if not len(cm):
        return

    # 5. companions' DR4 ids (probable_match only; same-id fallback), then DR4 rows
    comp3 = cm.n_source_id.astype("int64").unique().tolist()
    try:
        cm4_raw = by_ids("gaiadr4.dr3_neighbourhood", comp3, cols="*", id_col="dr3_source_id", batch=400)
    except Exception as e:
        log["errors"]["companion_map"] = repr(e)[:300]
        cm4_raw = None
    cm4, n_rej_c = best_map(cm4_raw, "dr3_source_id")
    if len(cm4):
        cm4 = cm4[["source_id", "dr3_source_id"]].copy()
    else:
        cm4 = pd.DataFrame(columns=["source_id", "dr3_source_id"])
    cm4["map_route"] = "neighbourhood"
    miss_c = sorted(set(comp3) - set(cm4.dr3_source_id.astype("int64")))
    cm4 = pd.concat([cm4, pd.DataFrame({"source_id": miss_c, "dr3_source_id": miss_c,
                                        "map_route": "same_id_fallback"})], ignore_index=True)
    cm4.to_csv(f"{OUT}/companion_dr3_dr4_map.csv", index=False)
    log["companions_same_id_fallback"] = len(miss_c)
    log["companions_with_only_non_matching_rows"] = int(n_rej_c)
    all4 = sorted(set(cm.dr4_source_id.dropna().astype("int64")) | set(cm4.source_id.dropna().astype("int64")))
    log["dr4_ids_for_nss"] = len(all4)
    _write_log(log)
    for table, cols in (("nss_acceleration_astro", "*"), ("nss_two_body_orbit", ORBIT_COLS),
                        ("gaia_source", SOURCE_COLS)):
        try:
            d = by_ids(f"gaiadr4.{table}", all4, cols=cols, batch=400)
            d.to_csv(f"{OUT}/dr4_{table}.csv", index=False)
            log[f"dr4_{table}"] = len(d)
        except Exception as e:
            log["errors"][f"dr4_{table}"] = repr(e)[:300]
        time.sleep(2)
        _write_log(log)


if __name__ == "__main__":
    main()
