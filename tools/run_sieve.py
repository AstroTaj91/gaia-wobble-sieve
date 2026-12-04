"""Run the Wobble Sieve over whatever epoch astrometry has been fetched.

- data/prerelease_epoch_astrometry.parquet -> results/prerelease_check.csv (method proof: Gaia-4b,
  HD 114762 b and Gaia BH3 must be flagged; the 3 quasars must not).
- data/dr4_epoch/*.parquet (white dwarfs within 50 pc and their wide-binary twins) ->
  results/candidates.csv, ranked, with every false-alarm test shown.
"""
import glob, os, sys, json
import numpy as np, pandas as pd
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from sieve import core, twin

DCHI2_MIN = 50.0   # raw threshold (kept for reference)
DCHI2_SCALED_MIN = 35.0  # added 4 Dec 2026: dchi2 / uwe^2. Real DR4 per-transit errors are 2-5x too small for many
                         # targets; noise-only simulations at each star's own scatter peak at ~21-28 (40 trials, 4 stars).
M_WD = 0.6         # default white-dwarf mass (solar masses) when the catalogue gives none


def run_file(df, ids=None):
    sid = "source_id" if "source_id" in df.columns else "sourceId"
    out, keep = [], {}
    for s in (ids if ids is not None else df[sid].unique()):
        try:
            T = core.transits(df, s)
            if len(T) < 20:
                continue
            R = core.analyse(T, n=2000)
            R.pop("periodogram")
            R["source_id"] = int(s)
            R["dchi2_scaled"] = R["dchi2"] / max(R["uwe"], 1.0) ** 2   # conservative: a real orbit also inflates uwe
            if R["parallax"] > 0:
                R["m2_msun_if_wd"] = core.companion_mass_msun(R["a0_mas"], R["parallax"], R["P_d"], M_WD)
                R["m2_mjup_if_wd"] = R["m2_msun_if_wd"] / 9.546e-4
            out.append(R); keep[int(s)] = T
        except Exception as e:
            print("fail", s, repr(e))
    return pd.DataFrame(out), keep


def verdict(r):
    if r.dchi2 < DCHI2_MIN:
        return "no signal"
    if r.get("dchi2_scaled", r.dchi2) < DCHI2_SCALED_MIN:
        return "no signal once errors are scaled to the star's real scatter"
    flags = []
    if r.alias: flags.append("period at a Gaia scanning-law alias")
    if r.dchi2_scan_harmonics > 0.5 * r.dchi2: flags.append("explained by scan angle alone")
    if r.dchi2_second_peak > 0.9 * r.dchi2 and r.P_d < 1500: flags.append("period ambiguous")
    h1, h2 = r.a0_half1, r.a0_half2
    if min(h1, h2) > 0 and max(h1, h2) / min(h1, h2) > 3: flags.append("orbit size differs between the two halves of the data")
    if isinstance(r.get("twin_shared_fraction"), float) and np.isfinite(r.twin_shared_fraction) and r.twin_shared_fraction > 0.5:
        flags.append("partner star shows the same signal")
    if np.isfinite(r.get("twin_shared_fraction", np.nan)) and r.twin_shared_fraction < -0.15 and r.get("dchi2_jerk", 0) > 0.5 * r.dchi2:
        flags.append("partner moves the opposite way (the pair's own orbit)")
    if r.get("dchi2_jerk", 0) >= 0.9 * r.dchi2:
        flags.append("a simple acceleration explains it (long-period companion, not a resolved orbit)")
    return "CANDIDATE" if not flags else "flagged: " + "; ".join(flags)


if os.path.exists("data/prerelease_epoch_astrometry.parquet"):
    df = pd.read_parquet("data/prerelease_epoch_astrometry.parquet")
    res, _ = run_file(df)
    res["verdict"] = res.apply(verdict, axis=1)
    res.to_csv("results/prerelease_check.csv", index=False)
    print(res[["source_id", "uwe", "P_d", "a0_mas", "dchi2", "verdict"]].to_string())

files = sorted(glob.glob("data/dr4_epoch/*.parquet"))
if files:
    df = pd.concat([pd.read_parquet(f) for f in files], ignore_index=True)
    res, Ts = run_file(df)
    tw = "data/twins_wd50.csv"
    if os.path.exists(tw) and len(res):
        t = pd.read_csv(tw)
        cols = [c for c in t.columns if c.lower() in ("source_id1", "source_id2", "edr31", "edr32", "gaiaedr31", "gaiaedr32")]
        pairs = {}
        for _, row in t.iterrows():
            a, b = int(row[cols[0]]), int(row[cols[1]])
            pairs.setdefault(a, b); pairs.setdefault(b, a)
        sf = []
        for _, r in res.iterrows():
            p = pairs.get(r.source_id)
            if p in Ts and r.dchi2 >= DCHI2_MIN:
                sf.append(twin.twin_test(Ts[r.source_id], Ts[p], r.to_dict()).get("shared_fraction", np.nan))
            else:
                sf.append(np.nan)
        res["twin_shared_fraction"] = sf
    res["verdict"] = res.apply(verdict, axis=1)
    res.sort_values("dchi2", ascending=False).to_csv("results/candidates.csv", index=False)
    print(res.verdict.value_counts())
