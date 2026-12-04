"""Fetch inputs for the Gaia DR4 white-dwarf wobble sieve. Runs on GitHub Actions (open internet).

1. The Gaia DR4 pre-release epoch astrometry sample (12 sources, used to prove the method).
2. The target list: white dwarfs within 50 pc (Gentile Fusillo et al. 2021, VizieR J/MNRAS/508/3877)
   with their Gaia DR3 quality columns, plus wide-binary partners (El-Badry et al. 2021,
   VizieR J/MNRAS/506/2269) to use as "twin" reference stars.
3. From 2 Dec 2026: DR4 epoch astrometry for every target and twin, in batches, once the archive serves it.
Every step is skipped if its output already exists, so the job can run repeatedly.
"""
import io, os, sys, json, time, zipfile, urllib.request, traceback, subprocess
import numpy as np, pandas as pd

D = "data"; os.makedirs(D, exist_ok=True)
log = []
def checkpoint(msg):
    """Commit and push downloaded epoch data mid-run (GitHub Actions only), so a timeout can't lose it."""
    if not os.environ.get("GITHUB_ACTIONS"):
        return
    cmds = [["git", "add", "data/dr4_epoch", "results/fetch_log.txt"],
            ["git", "-c", "user.name=wobble-sieve-bot", "-c", "user.email=actions@users.noreply.github.com", "commit", "-q", "-m", msg],
            ["git", "pull", "-q", "--rebase", "--autostash", "-X", "ours", "origin", "main"], ["git", "push", "-q", "origin", "HEAD:main"]]
    for c in cmds:
        subprocess.run(c, capture_output=True)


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
# ESA's archive is down for maintenance before DR4, so fall back to partner data centres with full DR3 copies.
SERVICES = [("https://gea.esac.esa.int/tap-server/tap", "gaiadr3.gaia_source"),
            ("https://gaia.aip.de/tap", "gaiadr3.gaia_source")]


def dr3_query(where, cols):
    import pyvo
    last = None
    for url, table in SERVICES:
        try:
            svc = pyvo.dal.TAPService(url)
            r = svc.run_async(f"select {cols} from {table} where {where}", maxrec=5_000_000).to_table().to_pandas()
            note("DR3 query OK via", url, len(r), "rows")
            return r
        except Exception as e:
            last = e; note("DR3 query failed via", url, repr(e)[:200])
    raise last


if not os.path.exists(tg):
    try:
        # photometric quality cuts only (no RUWE or excess-noise cut, which would throw out real binaries)
        wd = dr3_query("parallax > 20 and parallax_over_error > 10 and bp_rp is not null "
                       "and phot_bp_mean_flux_over_error > 10 and phot_rp_mean_flux_over_error > 10 "
                       "and phot_bp_rp_excess_factor < 1.3 + 0.06*bp_rp*bp_rp "
                       "and visibility_periods_used > 8 "
                       "and phot_g_mean_mag + 5*log10(parallax/100) > 10 + 2.6*bp_rp", COLS)
        wd.to_csv(tg, index=False); wd.to_csv(q3, index=False)
        note("WD targets within 50 pc (DR3 colour-magnitude cut):", len(wd))
    except Exception as e:
        note("targets FAILED", repr(e)[:300]); traceback.print_exc()

if os.path.exists(tg) and not os.path.exists(tw):
    try:
        from scipy.spatial import cKDTree
        wd = pd.read_csv(tg)
        nb = dr3_query("parallax > 15", "source_id, ra, dec, parallax, parallax_error, pmra, pmdec, phot_g_mean_mag, bp_rp, ruwe")
        def xyz(df):
            ra, de = np.radians(df.ra.values), np.radians(df.dec.values)
            return np.column_stack([np.cos(de) * np.cos(ra), np.cos(de) * np.sin(ra), np.sin(de)])
        tree = cKDTree(xyz(nb))
        rad = 2 * np.sin(np.radians(60 / 3600) / 2)
        rows = []
        for i, hits in enumerate(tree.query_ball_point(xyz(wd), rad)):
            u = wd.iloc[i]
            for h in hits:
                g = nb.iloc[h]
                if g.source_id == u.source_id: continue
                dplx = abs(g.parallax - u.parallax); tol = 3 * np.hypot(g.parallax_error, u.parallax_error) + 0.5
                dpm = np.hypot(g.pmra - u.pmra, g.pmdec - u.pmdec); pmtol = 0.1 * np.hypot(u.pmra, u.pmdec) + 3
                if dplx < tol and dpm < pmtol:
                    sep = np.degrees(np.arccos(np.clip(xyz(u.to_frame().T) @ xyz(g.to_frame().T).T, -1, 1)))[0, 0] * 3600
                    rows.append(dict(source_id1=int(u.source_id), source_id2=int(g.source_id), sep_arcsec=sep,
                                     parallax2=g.parallax, g2=g.phot_g_mean_mag, bp_rp2=g.bp_rp, ruwe2=g.ruwe))
        t = pd.DataFrame(rows, columns=["source_id1", "source_id2", "sep_arcsec", "parallax2", "g2", "bp_rp2", "ruwe2"])
        t.to_csv(tw, index=False)
        note("WDs with a co-moving partner within 60 arcsec:", t.source_id1.nunique(), "pairs:", len(t))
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
    B = 10; t0 = time.time(); fails = 0; nsaved = 0; last_ckpt = time.time()
    k = 0
    while k < len(todo):
        if time.time() - t0 > 3 * 3600 or fails >= 8:
            note("stopping: time cap or", fails, "failures in a row"); break
        chunk = todo[k:k + B]
        try:
            res = Gaia.load_data(ids=chunk, data_release=REL, retrieval_type="EPOCH_ASTROMETRY",
                                 format="votable", data_structure="DATAMODEL_GAIA")  # DR4: INDIVIDUAL retired
        except Exception as e:
            fails += 1
            note("batch", k, "failed:", repr(e)[:120], "- waiting", 30 * fails, "s")
            time.sleep(30 * fails)
            if fails % 3 == 0 and B > 2:
                B = max(2, B // 2); note("batch size now", B)
            continue
        fails = 0
        frames = []
        for key, val in res.items():
            for v in (val if isinstance(val, list) else [val]):
                t = v.to_table().to_pandas() if hasattr(v, "to_table") else v.to_pandas()
                frames.append(t)
        if frames:
            df = pd.concat(frames, ignore_index=True)
            for c in df.columns:
                if df[c].dtype == object:
                    df[c] = df[c].apply(lambda x: np.asarray(x.data if hasattr(x, "data") else x).tolist() if hasattr(x, "__len__") and not isinstance(x, str) else x)
            name = f"{ea_dir}/batch_{int(time.time())}_{k}"
            df.to_parquet(name + ".parquet")
            nsaved += len(chunk)
        else:
            name = f"{ea_dir}/empty_{int(time.time())}_{k}"
        open(name + ".ids", "w").write("\n".join(str(i) for i in chunk))
        k += len(chunk)
        if time.time() - last_ckpt > 25 * 60:
            checkpoint(f"epoch checkpoint: {k} of {len(todo)} requested this run"); last_ckpt = time.time()
        time.sleep(2)
    note("epoch astrometry saved for", nsaved, "of", len(todo), "requested this run")

open("results/fetch_log.txt", "a").write(time.strftime("%Y-%m-%d %H:%M UTC ") + "\n".join(log) + "\n\n")
