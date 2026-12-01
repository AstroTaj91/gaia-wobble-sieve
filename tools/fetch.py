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

# 2. targets: built straight from the Gaia DR3 archive (VizieR timed out from GitHub's runners) -----
# White dwarfs within 50 pc: parallax > 20 mas measured to 10%, and absolute G magnitude below the line
# M_G = 10 + 2.6 (BP-RP), which separates the white-dwarf sequence from main-sequence stars.
# Wide-binary twins: any star within 60 arcsec whose parallax and proper motion match the white dwarf's.
tg = f"{D}/targets_wd50.csv"; tw = f"{D}/twins_wd50.csv"; q3 = f"{D}/targets_dr3_quality.csv"
COLS = """source_id, ra, dec, parallax, parallax_error, pmra, pmdec, phot_g_mean_mag, bp_rp, ruwe,
    astrometric_excess_noise, astrometric_excess_noise_sig, ipd_frac_multi_peak, ipd_gof_harmonic_amplitude,
    visibility_periods_used, astrometric_n_good_obs_al, non_single_star"""
if not os.path.exists(tg):
    try:
        from astroquery.gaia import Gaia
        Gaia.ROW_LIMIT = -1
        j = Gaia.launch_job_async(f"""select {COLS} from gaiadr3.gaia_source
            where parallax > 20 and parallax_over_error > 10 and bp_rp is not null
            and phot_g_mean_mag + 5*log10(parallax/100) > 10 + 2.6*bp_rp""")
        wd = j.get_results().to_pandas(); wd.to_csv(tg, index=False); wd.to_csv(q3, index=False)
        note("WD targets within 50 pc (DR3 colour-magnitude cut):", len(wd))
    except Exception as e:
        note("targets FAILED", repr(e)[:300]); traceback.print_exc()

if os.path.exists(tg) and not os.path.exists(tw):
    try:
        from astroquery.gaia import Gaia
        from astropy.table import Table
        Gaia.ROW_LIMIT = -1
        wd = pd.read_csv(tg)
        up = Table.from_pandas(wd[["source_id", "ra", "dec", "parallax", "parallax_error", "pmra", "pmdec"]])
        j = Gaia.launch_job_async(f"""select u.source_id as source_id1, g.source_id as source_id2,
            DISTANCE(POINT(u.ra, u.dec), POINT(g.ra, g.dec))*3600 as sep_arcsec,
            g.parallax as parallax2, g.phot_g_mean_mag as g2, g.bp_rp as bp_rp2, g.ruwe as ruwe2
            from tap_upload.wd as u join gaiadr3.gaia_source as g
            on 1 = CONTAINS(POINT(g.ra, g.dec), CIRCLE(u.ra, u.dec, 60.0/3600))
            where g.source_id != u.source_id
            and ABS(g.parallax - u.parallax) < 3*SQRT(g.parallax_error*g.parallax_error + u.parallax_error*u.parallax_error) + 0.5
            and SQRT(POWER(g.pmra - u.pmra, 2) + POWER(g.pmdec - u.pmdec, 2)) < 0.1*SQRT(u.pmra*u.pmra + u.pmdec*u.pmdec) + 3""",
            upload_resource=up, upload_table_name="wd")
        t = j.get_results().to_pandas(); t.to_csv(tw, index=False)
        note("WDs with a co-moving partner within 60 arcsec:", t.source_id1.nunique(), "pairs:", len(t))
        # partners join the epoch-astrometry download list
        extra = t[["source_id2"]].rename(columns={"source_id2": "source_id"})
        pd.concat([pd.read_csv(q3), extra], ignore_index=True).drop_duplicates("source_id").to_csv(q3, index=False)
    except Exception as e:
        note("twins FAILED", repr(e)[:300]); traceback.print_exc()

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
