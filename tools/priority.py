"""Priority look (4 Dec 2026): the 7 white dwarfs DPAC lists as DR4 exoplanet/brown-dwarf candidates, the 4 missing
from gaiadr4.dr3_neighbourhood (one overlaps), and Stein 2051 A as the twin-test partner for Stein 2051 B.
Fetches their DR4 epoch astrometry, runs the same sieve and killers, and pulls DPAC's own NSS solutions to compare.
Writes data/priority/*.parquet|csv and results/priority.csv. T1 only: no claims."""
import os, sys, time, json
import numpy as np, pandas as pd
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from sieve import core, twin
from astroquery.gaia import Gaia
Gaia.ROW_LIMIT = -1

IDS = {470826482637310848: "Stein 2051 B (GJ 169.1 B)", 2552928187080872832: "van Maanen 2",
       3195919254111315712: "40 Eri B", 4698424845771339520: "WD 0141-675 (DR3 'planet', retracted)",
       1711005951573009792: "", 2349916559152267008: "", 643183348419998336: "", 5867776696271127424: "",
       3022956969731332096: "", 3554395813252626048: "", 470826482637310080: "Stein 2051 A (twin partner)"}
TWIN = {470826482637310848: 470826482637310080}
DCHI2_MIN, M_WD = 50.0, 0.6
D = "data/priority"; os.makedirs(D, exist_ok=True)
log = {"utc": time.strftime("%Y-%m-%d %H:%M", time.gmtime())}

ep = f"{D}/epoch.parquet"
if not os.path.exists(ep):
    frames, ids = [], list(IDS)
    for k in range(0, len(ids), 3):
        chunk = ids[k:k + 3]
        for i in range(5):
            try:
                res = Gaia.load_data(ids=chunk, data_release="Gaia DR4", retrieval_type="EPOCH_ASTROMETRY",
                                     format="votable", data_structure="DATAMODEL_GAIA")
                for key, val in res.items():
                    for v in (val if isinstance(val, list) else [val]):
                        frames.append(v.to_table().to_pandas())
                break
            except Exception as e:
                print("retry", chunk, repr(e)[:100], flush=True); time.sleep(30 * (i + 1))
        time.sleep(2)
    df = pd.concat(frames, ignore_index=True)
    for c in df.columns:
        if df[c].dtype == object:
            df[c] = df[c].apply(lambda x: np.asarray(x.data if hasattr(x, "data") else x).tolist() if hasattr(x, "__len__") and not isinstance(x, str) else x)
    df.to_parquet(ep)
df = pd.read_parquet(ep)
log["sources_with_epoch_data"] = int(df.source_id.nunique())

out, Ts = [], {}
for s in IDS:
    row = {"source_id": s, "name": IDS[s]}
    try:
        T = core.transits(df, s); row["n_transits"] = len(T)
        if len(T) >= 20:
            R = core.analyse(T, n=2500); R.pop("periodogram", None); row.update(R); Ts[s] = T
            if R.get("parallax", 0) > 0:
                row["m2_mjup_if_wd"] = core.companion_mass_msun(R["a0_mas"], R["parallax"], R["P_d"], M_WD) / 9.546e-4
    except Exception as e:
        row["error"] = repr(e)[:200]
    out.append(row)
res = pd.DataFrame(out)
res["twin_shared_fraction"] = np.nan
for a, b in TWIN.items():
    if a in Ts and b in Ts:
        r = res[res.source_id == a].iloc[0].to_dict()
        tt = twin.twin_test(Ts[a], Ts[b], r)
        res.loc[res.source_id == a, "twin_shared_fraction"] = tt.get("shared_fraction", np.nan)
        log["twin_test_stein2051"] = {k: (float(v) if isinstance(v, (int, float, np.floating)) else str(v)) for k, v in tt.items()}


def verdict(r):
    if not np.isfinite(r.get("dchi2", np.nan)): return "no fit"
    if r.dchi2 < DCHI2_MIN: return "no signal"
    f = []
    if r.get("alias"): f.append("scanning-law alias")
    if r.dchi2_scan_harmonics > 0.5 * r.dchi2: f.append("scan angle alone explains it")
    if r.dchi2_second_peak > 0.9 * r.dchi2 and r.P_d < 1500: f.append("period ambiguous")
    h1, h2 = r.a0_half1, r.a0_half2
    if min(h1, h2) > 0 and max(h1, h2) / min(h1, h2) > 3: f.append("halves disagree")
    if np.isfinite(r.twin_shared_fraction) and r.twin_shared_fraction > 0.5: f.append("partner shows same signal")
    if np.isfinite(r.twin_shared_fraction) and r.twin_shared_fraction < -0.15 and r.get("dchi2_jerk", 0) > 0.5 * r.dchi2: f.append("partner moves the opposite way (pair's own orbit)")
    if r.get("dchi2_jerk", 0) >= 0.9 * r.dchi2: f.append("acceleration explains it")
    return "passes killers (T1)" if not f else "flagged: " + "; ".join(f)


res["verdict"] = res.apply(verdict, axis=1)
res.to_csv("results/priority.csv", index=False)

# DPAC's own solutions for the same stars (independent comparison)
idl = ",".join(str(i) for i in IDS)
for t, cols in [("nss_two_body_orbit", "source_id, solution_type, period, period_error, eccentricity, significance, mass_function"),
                ("nss_acceleration_astro", "source_id, solution_type, significance"),
                ("gaia_exoplanet_candidates", "*")]:
    try:
        d = Gaia.launch_job(f"SELECT {cols} FROM gaiadr4.{t} WHERE source_id IN ({idl})").get_results().to_pandas()
        d.to_csv(f"{D}/dpac_{t}.csv", index=False); log[f"dpac_{t}_rows"] = len(d)
    except Exception as e:
        log[f"dpac_{t}_error"] = repr(e)[:200]
json.dump(log, open(f"{D}/log.json", "w"), indent=1, default=str)
show = [c for c in ["name", "source_id", "n_transits", "uwe", "P_d", "a0_mas", "dchi2", "m2_mjup_if_wd", "twin_shared_fraction", "verdict"] if c in res]
print(res[show].to_string()); print(json.dumps(log, indent=1, default=str))
