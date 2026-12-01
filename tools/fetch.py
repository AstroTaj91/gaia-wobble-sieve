"""Fetch inputs for the Gaia DR4 white-dwarf wobble sieve. Runs on GitHub Actions (open internet).

1. The Gaia DR4 pre-release epoch astrometry sample (12 sources, used to prove the method).
2. The target list: white dwarfs within 50 pc (Gentile Fusillo et al. 2021, VizieR J/MNRAS/508/3877)
   with their Gaia DR3 quality columns, plus wide-binary partners (El-Badry et al. 2021,
   VizieR J/MNRAS/506/2269) to use as "twin" reference stars.
3. From 2 Dec 2026: DR4 epoch astrometry for every target and twin, in batches, once the archive serves it.
Every step is skipped if its output already exists, so the job can run repeatedly.
"""
import io, os, sys, json, time, zipfile, urllib.request, traceback
import numpy as np, pandas as pd

D = "data"; os.makedirs(D, exist_ok=True)
log = []
def note(*a):
    s = " ".join(str(x) for x in a); print(s, flush=True); log.append(s)


def vizier_tap(table, wheres):
    """Query VizieR through its TAP service, trying each WHERE clause until one works."""
    from astroquery.utils.tap.core import TapPlus
    tap = TapPlus(url="https://tapvizier.cds.unistra.fr/TAPVizieR/tap")
    last = None
    for w in wheres:
        try:
            j = tap.launch_job_async(f'SELECT * FROM "{table}" WHERE {w}')
            return j.get_results().to_pandas()
        except Exception as e:
            last = e; note("VizieR TAP try failed:", table, w, repr(e)[:200])
    try:
        cols = tap.launch_job(f'SELECT TOP 1 * FROM "{table}"').get_results().colnames
        note("columns of", table, ":", cols)
    except Exception as e:
        note("could not list columns", repr(e)[:200])
    raise last

# 1. pre-release sample ------------------------------------------------------------------------
pre = f"{D}/prerelease_epoch_astrometry.parquet"
if not os.path.exists(pre):
    try:
        url = "https://anonftp.cosmos.esa.int/pub/GAIA_PUBLIC_DATA/Gaia_DR4/dr4-prerelease/gaia-dr4-prerelease-epoch-astrometry_2026-06-26.zip"
        z = zipfile.ZipFile(io.BytesIO(urllib.request.urlopen(url, timeout=300).read()))
        from astropy.table import Table
        for n in z.namelist():
            if n.endswith(".xml"):
                t = Table.read(io.BytesIO(z.read(n)), format="votable").to_pandas()
                for c in t.columns:
                    if t[c].dtype == object and hasattr(t[c].iloc[0], "data"):
                        t[c] = t[c].apply(lambda x: np.asarray(x.data if hasattr(x, "data") else x))
                t.to_parquet(pre); note("pre-release:", n, t.shape, list(t.columns))
    except Exception as e:
        note("pre-release FAILED", repr(e)); traceback.print_exc()

# 2. targets -----------------------------------------------------------------------------------
tg = f"{D}/targets_wd50.csv"
if not os.path.exists(tg):
    try:
        wd = vizier_tap("J/MNRAS/508/3877/maincat", ['"Plx" > 20', 'Plx > 20', 'parallax > 20'])
        note("WD catalogue columns:", list(wd.columns)[:60])
        pcol = [c for c in wd.columns if c.lower() in ("pwd", "p_wd")]
        if pcol: wd = wd[wd[pcol[0]] > 0.75]
        wd.to_csv(tg, index=False); note("WD targets within 50 pc:", len(wd))
    except Exception as e:
        note("targets FAILED", repr(e)); traceback.print_exc()

tw = f"{D}/twins_wd50.csv"
if os.path.exists(tg) and not os.path.exists(tw):
    try:
        wd = pd.read_csv(tg)
        idc = [c for c in wd.columns if "source" in c.lower() or c.lower().startswith("gaiaedr3") or c == "EDR3"][0]
        ids = set(wd[idc].astype("int64"))
        wb = vizier_tap("J/MNRAS/506/2269/table", ['"Plx1" > 20 OR "Plx2" > 20', 'parallax1 > 20 OR parallax2 > 20', '"plx1" > 20 OR "plx2" > 20'])
        note("wide binary columns:", list(wb.columns)[:60])
        a = [c for c in wb.columns if c.lower() in ("source_id1", "edr31", "gaiaedr31")][0]
        b = [c for c in wb.columns if c.lower() in ("source_id2", "edr32", "gaiaedr32")][0]
        m = wb[wb[a].astype("int64").isin(ids) | wb[b].astype("int64").isin(ids)]
        m.to_csv(tw, index=False); note("WDs with a wide-binary twin:", len(m))
    except Exception as e:
        note("twins FAILED", repr(e)); traceback.print_exc()

q3 = f"{D}/targets_dr3_quality.csv"
if os.path.exists(tg) and not os.path.exists(q3):
    try:
        from astroquery.gaia import Gaia
        from astropy.table import Table
        wd = pd.read_csv(tg)
        idc = [c for c in wd.columns if "source" in c.lower() or c.lower().startswith("gaiaedr3") or c == "EDR3"][0]
        ids = list(wd[idc].astype("int64"))
        if os.path.exists(tw):
            t = pd.read_csv(tw)
            for c in t.columns:
                if c.lower() in ("source_id1", "source_id2", "edr31", "edr32", "gaiaedr31", "gaiaedr32"):
                    ids += list(t[c].astype("int64"))
        up = Table({"source_id": np.unique(ids)})
        j = Gaia.launch_job_async("""select g.source_id, g.ra, g.dec, g.parallax, g.parallax_error, g.pmra, g.pmdec,
            g.phot_g_mean_mag, g.bp_rp, g.ruwe, g.astrometric_excess_noise, g.astrometric_excess_noise_sig,
            g.ipd_frac_multi_peak, g.ipd_gof_harmonic_amplitude, g.visibility_periods_used, g.astrometric_n_good_obs_al,
            g.non_single_star
            from gaiadr3.gaia_source g join tap_upload.t u on g.source_id = u.source_id""",
            upload_resource=up, upload_table_name="t")
        r = j.get_results().to_pandas(); r.to_csv(q3, index=False); note("DR3 quality rows:", len(r))
    except Exception as e:
        note("DR3 quality FAILED", repr(e)); traceback.print_exc()

# 3. DR4 epoch astrometry (only works from release day) -------------------------------------
REL = os.environ.get("DR4_RELEASE", "Gaia DR4")
ea_dir = f"{D}/dr4_epoch"; os.makedirs(ea_dir, exist_ok=True)
if os.path.exists(q3):
    from astroquery.gaia import Gaia
    ids = list(pd.read_csv(q3).source_id.astype("int64"))
    done = set()
    for f in os.listdir(ea_dir):
        if f.endswith(".ids"): done |= set(int(x) for x in open(f"{ea_dir}/{f}").read().split())
    todo = [i for i in ids if i not in done]
    note("DR4 epoch astrometry: have", len(done), "to do", len(todo))
    B = 200; t0 = time.time()
    for k in range(0, len(todo), B):
        if time.time() - t0 > 4 * 3600: break
        chunk = todo[k:k + B]
        try:
            res = Gaia.load_data(ids=chunk, data_release=REL, retrieval_type="EPOCH_ASTROMETRY",
                                 format="votable", data_structure="INDIVIDUAL")
        except Exception as e:
            note("DR4 not available yet or failed:", repr(e)[:300]); break
        frames = []
        for key, val in res.items():
            for v in val:
                t = v.to_table().to_pandas() if hasattr(v, "to_table") else v.to_pandas()
                frames.append(t)
        if frames:
            df = pd.concat(frames, ignore_index=True)
            for c in df.columns:
                if df[c].dtype == object:
                    df[c] = df[c].apply(lambda x: np.asarray(x.data if hasattr(x, "data") else x).tolist() if hasattr(x, "__len__") and not isinstance(x, str) else x)
            name = f"{ea_dir}/batch_{int(time.time())}_{k}"
            df.to_parquet(name + ".parquet")
            open(name + ".ids", "w").write("\n".join(str(i) for i in chunk))
            note("saved", name, df.shape)
        else:
            note("no data returned for batch", k); break

open("results/fetch_log.txt", "a").write(time.strftime("%Y-%m-%d %H:%M UTC ") + "\n".join(log) + "\n\n")
