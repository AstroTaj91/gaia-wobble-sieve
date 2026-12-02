"""Mission 5, release day, step 1 (kill risk first): are any of our 50 pc white dwarfs already in
DPAC's DR4 Exoplanet Candidate Catalogue, or given a DR4 binary orbit? Table lookups only (works
while the epoch-astrometry download service is overloaded). Writes data/dr4_* and results/dr4_wd_check.json."""
import json, os, sys, time, traceback
import pandas as pd
sys.path.insert(0, os.path.dirname(__file__))
from dr4lookup import tap, schema, by_ids, dr3_to_dr4

os.makedirs("data", exist_ok=True); os.makedirs("results", exist_ok=True)
out = {"utc": time.strftime("%Y-%m-%d %H:%M", time.gmtime())}
TABLES = ["gaiadr4.gaia_exoplanet_candidates", "gaiadr4.dr3_neighbourhood", "gaiadr4.nss_two_body_orbit",
          "gaiadr4.nss_acceleration_astro", "gaiadr4.nss_multiplicity", "gaiadr4.gaia_source",
          "gaiadr4.vari_rad_vel_statistics", "gaiadr4.rvs_two_body_orbit", "gaiadr4.rv_combined_orbital_solutions",
          "gaiadr4.vari_eclipsing_binary", "gaiadr4.nss_non_linear_spectro"]
try:
    sch = schema(TABLES); sch.to_csv("data/dr4_schema.csv", index=False)
    out["schema_rows"] = len(sch)
    print("schema:", sch.groupby("table_name").size().to_dict(), flush=True)

    # 1. DPAC's exoplanet candidate catalogue, whole table (expected to be small)
    exo = tap("SELECT * FROM gaiadr4.gaia_exoplanet_candidates", use_async=True)
    exo.to_csv("data/dr4_exoplanet_candidates.csv.gz", index=False)
    out["exoplanet_candidates_rows"] = len(exo)
    print("exoplanet candidates:", len(exo), list(exo.columns)[:30], flush=True)

    # 2. our white dwarfs and twins -> DR4 source_ids
    wd = pd.read_csv("data/targets_wd50.csv")
    tw = pd.read_csv("data/twins_wd50.csv")
    id3 = sorted(set(wd.source_id.astype("int64")) | set(tw.filter(like="source_id").stack().astype("int64")))
    mp = dr3_to_dr4(id3, sch); mp.to_csv("data/dr4_id_map.csv", index=False)
    out["dr3_ids"] = len(id3); out["mapped_rows"] = len(mp)
    wd_ids4 = mp[mp.dr3_source_id.isin(wd.source_id.astype("int64"))].dr4_source_id.astype("int64").unique().tolist()
    out["wd_mapped"] = len(wd_ids4)

    # 3. kill-risk cross-match: by DR4 id and by position (2")
    exo_ids = set(pd.to_numeric(exo.get("source_id", pd.Series(dtype=float)), errors="coerce").dropna().astype("int64"))
    hit_id = sorted(set(wd_ids4) & exo_ids)
    out["wd_in_exoplanet_catalogue_by_id"] = hit_id
    if {"ra", "dec"} <= set(exo.columns) and len(exo):
        from astropy.coordinates import SkyCoord; import astropy.units as u
        a = SkyCoord(wd.ra.values * u.deg, wd.dec.values * u.deg); b = SkyCoord(exo.ra.values * u.deg, exo.dec.values * u.deg)
        i, s, _ = a.match_to_catalog_sky(b)
        near = s.arcsec < 2.0
        out["wd_in_exoplanet_catalogue_by_position"] = wd.source_id[near].astype("int64").tolist()

    # 4. DPAC binary solutions for our white dwarfs (independent check and second kill risk)
    for t in ["gaiadr4.nss_two_body_orbit", "gaiadr4.nss_acceleration_astro", "gaiadr4.nss_multiplicity"]:
        try:
            d = by_ids(t, wd_ids4)
            d.to_csv(f"data/dr4_wd_{t.split('.')[1]}.csv", index=False)
            out[f"wd_{t.split('.')[1]}_rows"] = len(d)
        except Exception as e:
            out[f"wd_{t.split('.')[1]}_error"] = repr(e)[:300]
except Exception:
    out["fatal"] = traceback.format_exc()[-1200:]
json.dump(out, open("results/dr4_wd_check.json", "w"), indent=1, default=str)
print(json.dumps(out, indent=1, default=str))
