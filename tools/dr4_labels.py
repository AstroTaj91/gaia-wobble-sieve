"""Pull Gaia DR4 binary/companion labels for a list of DR3 source_ids, politely: one uploaded ID table,
one async TAP job per DR4 table, run one after another (anonymous users have a 50-job queue).

usage: python tools/dr4_labels.py IDS_CSV ID_COLUMN OUT_PREFIX
writes OUT_PREFIX_map.csv (DR3 -> DR4 via gaiadr4.dr3_neighbourhood), OUT_PREFIX_<table>.csv and OUT_PREFIX_summary.json
"""
import json, os, sys, time, traceback
import numpy as np, pandas as pd
from astropy.table import Table

src, col, pre = sys.argv[1], sys.argv[2], sys.argv[3]
only = set(sys.argv[4].split(",")) if len(sys.argv) > 4 and sys.argv[4] else set()  # optional: rerun only these tables
os.makedirs(os.path.dirname(pre) or ".", exist_ok=True)
from astroquery.gaia import Gaia
Gaia.ROW_LIMIT = -1


def job(q, up, name, tries=6):
    for i in range(tries):
        try:
            j = Gaia.launch_job_async(q, upload_resource=up, upload_table_name=name, verbose=False)
            return j.get_results().to_pandas()
        except Exception as e:
            m = repr(e)
            if any(k in m for k in ("503", "429", "502", "Service Unavailable", "timed out", "Timeout")):
                print(f"  busy ({m[:80]}), waiting {90*(i+1)} s", flush=True); time.sleep(90 * (i + 1)); continue
            raise
    raise RuntimeError("gave up: archive still busy")


def in_lists(t, cols, ids, batch=250):
    """Fallback when the archive's upload join breaks (seen on DR4 release day): plain IN lists, one at a time."""
    parts = []
    for k in range(0, len(ids), batch):
        idl = ",".join(str(i) for i in ids[k:k + batch])
        q = f"SELECT {cols} FROM gaiadr4.{t} AS g WHERE g.source_id IN ({idl})"
        for i in range(6):
            try:
                parts.append(Gaia.launch_job(q, verbose=False).get_results().to_pandas()); break
            except Exception as e:
                if i == 5: raise
                print("  retry", repr(e)[:80], flush=True); time.sleep(60 * (i + 1))
        time.sleep(3)
    return pd.concat(parts, ignore_index=True) if parts else pd.DataFrame()


def upload(ids, path, colname):
    t = Table({colname: np.array(sorted(set(int(i) for i in ids)), dtype=np.int64)})
    t.write(path, format="votable", overwrite=True)
    return path


prev = json.load(open(f"{pre}_summary.json")) if os.path.exists(f"{pre}_summary.json") else {}
out = {**prev, "utc_start": time.strftime("%Y-%m-%d %H:%M", time.gmtime()), "input": src}
try:
    ids3 = pd.read_csv(src, usecols=[col], dtype={col: str})[col].dropna().astype("int64")
    out["n_dr3_ids"] = int(ids3.nunique())
    up3 = upload(ids3, f"{pre}_up3.xml", "dr3_id")
    mp = job("SELECT n.* FROM gaiadr4.dr3_neighbourhood AS n JOIN tap_upload.ids3 AS u ON n.dr3_source_id = u.dr3_id",
             up3, "ids3")
    mp.to_csv(f"{pre}_map.csv", index=False)
    out["map_rows"] = len(mp)
    # best DR4 counterpart per DR3 id: probable_match first, then smallest angular distance
    mp["pm"] = mp["probable_match"].astype(str).str.lower().isin(["true", "1"])
    best = mp.sort_values(["dr3_source_id", "pm", "angular_distance"], ascending=[True, False, True]).drop_duplicates("dr3_source_id")
    # DR3 ids with no dr3_neighbourhood row: keep them if DR4 has a source with the same id (seen for 4/2178 WDs)
    miss = sorted(set(ids3.astype("int64")) - set(best.dr3_source_id.astype("int64")))
    if miss:
        same = in_lists("gaia_source", "g.source_id", miss)
        if len(same):
            add = pd.DataFrame({"dr3_source_id": same.source_id.astype("int64"), "source_id": same.source_id.astype("int64"),
                                "angular_distance": 0.0, "pm": True, "probable_match": "same_id_no_neighbourhood_row"})
            best = pd.concat([best, add], ignore_index=True)
        out["dr3_ids_same_id_fallback"] = int(len(same))
    best.to_csv(f"{pre}_map_best.csv", index=False)
    out["dr3_ids_with_dr4_counterpart"] = int(best.dr3_source_id.nunique())
    out["dr3_ids_with_probable_match"] = int(best.pm.sum())
    out["dr3_id_unchanged"] = int((best.dr3_source_id == best.source_id).sum())
    up4 = upload(best.source_id, f"{pre}_up4.xml", "dr4_id")
    tables = {
        "gaia_source": "g.source_id, g.ruwe, g.rv_nb_transits, g.rv_renormalised_gof, g.rv_assumed_sb2, g.phot_g_mean_mag",
        "nss_two_body_orbit": "g.source_id, g.solution_type, g.subtype, g.period, g.period_error, g.eccentricity, g.significance, g.mass_function, g.flags",
        # (nss_two_body_orbit: g.* breaks astropy on a char 50x field)
        "nss_acceleration_astro": "g.*", "nss_non_linear_spectro": "g.*",
        "rvs_two_body_orbit": "g.*", "rv_combined_orbital_solutions": "g.*", "vari_eclipsing_binary": "g.*",
        "nss_multiplicity": "g.*", "gaia_exoplanet_candidates": "g.*",
    }
    for t, cols in tables.items():
        try:
            if only and t not in only: continue
            try:
                d = job(f"SELECT {cols} FROM gaiadr4.{t} AS g JOIN tap_upload.ids4 AS u ON g.source_id = u.dr4_id", up4, "ids4")
            except Exception as e1:
                print(t, "upload join failed, falling back to ID lists:", repr(e1)[:120], flush=True)
                d = in_lists(t, cols, best.source_id.astype("int64").tolist())
            d.to_csv(f"{pre}_{t}.csv", index=False)
            out.pop(f"{t}_error", None)
            out[f"{t}_rows"] = len(d); out[f"{t}_sources"] = int(d.source_id.nunique()) if len(d) else 0
            if "solution_type" in d.columns and len(d):
                out[f"{t}_solution_types"] = d.solution_type.astype(str).value_counts().to_dict()
            print(t, len(d), flush=True)
        except Exception as e:
            out[f"{t}_error"] = repr(e)[:300]; print(t, "ERROR", repr(e)[:200], flush=True)
        time.sleep(5)
except Exception:
    out["fatal"] = traceback.format_exc()[-1500:]
out["utc_end"] = time.strftime("%Y-%m-%d %H:%M", time.gmtime())
json.dump(out, open(f"{pre}_summary.json", "w"), indent=1, default=str)
print(json.dumps(out, indent=1, default=str))
