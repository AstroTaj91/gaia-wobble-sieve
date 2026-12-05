"""Independent audit tests for tools/dr4_pairs.py, tools/dr4lookup.py and .github/workflows/pairs.yml.

Offline only. Three harnesses:
  * direct calls to comoving() against El-Badry, Rix & Heintz 2021 (MNRAS 506, 2269), Section 2, eqs. 2-6;
  * the real ADQL text from neighbour_query() executed in SQLite, with POINT/CIRCLE/CONTAINS/DISTANCE
    supplied as Python functions (same geometry, same NULL semantics as the server's WHERE clause);
  * main() run end to end in a temp folder with a fake dr4lookup module (SQLite stands in for
    gaiadr3.gaia_source; small DataFrames stand in for gaiadr4.dr3_neighbourhood and the DR4 tables).
Tests named test_defect_* are expected to FAIL on the code as audited; each one is a claimed defect.
"""
import json
import math
import os
import re
import sqlite3
import subprocess
import sys
import types

import numpy as np
import pandas as pd
import pytest
import yaml

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, os.path.join(ROOT, "tools"))
import dr4_pairs  # noqa: E402
from dr4_pairs import comoving, neighbour_query  # noqa: E402

COLS3 = ["source_id", "ra", "dec", "parallax", "parallax_error", "pmra", "pmra_error", "pmdec", "pmdec_error",
         "phot_g_mean_mag", "bp_rp", "ruwe", "radial_velocity", "radial_velocity_error"]


# ----------------------------------------------------------------------------------------------- helpers
def _pair(h, n):
    keys = ("parallax", "parallax_error", "pmra", "pmra_error", "pmdec", "pmdec_error")
    return ({k: np.array([h[i]], float) for i, k in enumerate(keys)},
            {k: np.array([n[i]], float) for i, k in enumerate(keys)})


def star(sid, ra, dec, plx, eplx=0.02, pmra=50.0, pmdec=-20.0, epm=0.05, g=10.0):
    return dict(source_id=sid, ra=ra, dec=dec, parallax=plx, parallax_error=eplx, pmra=pmra, pmra_error=epm,
                pmdec=pmdec, pmdec_error=epm, phot_g_mean_mag=g, bp_rp=1.0, ruwe=1.0,
                radial_velocity=None, radial_velocity_error=None)


def _sep_deg(ra1, dec1, ra2, dec2):
    r1, d1, r2, d2 = map(math.radians, (ra1, dec1, ra2, dec2))
    a = math.sin((d2 - d1) / 2) ** 2 + math.cos(d1) * math.cos(d2) * math.sin((r2 - r1) / 2) ** 2
    return math.degrees(2 * math.asin(min(1.0, math.sqrt(a))))


def adql_sqlite(rows):
    """SQLite database with a gaiadr3.gaia_source table and ADQL geometry functions."""
    con = sqlite3.connect(":memory:")
    con.execute("ATTACH DATABASE ':memory:' AS gaiadr3")
    con.execute("CREATE TABLE gaiadr3.gaia_source (" + ", ".join(
        f"{c} {'INTEGER' if c == 'source_id' else 'REAL'}" for c in COLS3) + ")")
    con.executemany(f"INSERT INTO gaiadr3.gaia_source VALUES ({','.join('?' * len(COLS3))})",
                    [tuple(r[c] for c in COLS3) for r in rows])

    def point(a, b):
        return None if a is None or b is None else f"{a!r},{b!r}"

    def circle(a, b, r):
        return None if None in (a, b, r) else f"{a!r},{b!r},{r!r}"

    def contains(p, c):
        if p is None or c is None:
            return None
        ra, dec = map(float, p.split(","))
        cra, cdec, r = map(float, c.split(","))
        return int(_sep_deg(ra, dec, cra, cdec) <= r)

    def distance(p1, p2):
        if p1 is None or p2 is None:
            return None
        return _sep_deg(*map(float, p1.split(",")), *map(float, p2.split(",")))

    con.create_function("POINT", 2, point)
    con.create_function("CIRCLE", 3, circle)
    # ADQL also allows a leading coordinate-system argument, POINT('ICRS', ra, dec) and
    # CIRCLE('ICRS', ra, dec, r) (added by the fixer, 5 Dec: the harness lacked these standard forms)
    con.create_function("POINT", 3, lambda s, a, b: point(a, b))
    con.create_function("CIRCLE", 4, lambda s, a, b, r: circle(a, b, r))
    con.create_function("CONTAINS", 2, contains)
    con.create_function("DISTANCE", 2, distance)
    return con


def _bad_votable(path):
    """A VOTable with the char field that DR4 nss_two_body_orbit.original_solution_types carries."""
    with open(path, "w") as f:
        f.write('<?xml version="1.0"?><VOTABLE version="1.4" xmlns="http://www.ivoa.net/xml/VOTable/v1.3">'
                '<RESOURCE type="results"><TABLE><FIELD name="source_id" datatype="long"/>'
                '<FIELD name="original_solution_types" datatype="char" arraysize="50x"/>'
                '<DATA><TABLEDATA><TR><TD>1</TD><TD>Orbital</TD></TR></TABLEDATA></DATA>'
                '</TABLE></RESOURCE></VOTABLE>')
    return path


class FakeArchive:
    """Stands in for dr4lookup (tap, by_ids)."""

    def __init__(self, tmp, dr3_rows, nbhd_rows, fail=None):
        self.con = adql_sqlite(dr3_rows)
        self.nbhd = pd.DataFrame(nbhd_rows, columns=["source_id", "dr3_source_id", "angular_distance",
                                                     "magnitude_difference", "proper_motion_propagation",
                                                     "probable_match"])
        self.fail = fail or {}
        self.calls, self.searched_dr3, self.dr4_requests = [], set(), {}
        self.votable = _bad_votable(os.path.join(tmp, "bad.xml"))

    def tap(self, q, tries=6, wait=60, use_async=False):
        self.calls.append(("tap", use_async))
        if self.fail.get("neighbours"):
            raise RuntimeError("gave up after 6 tries: 503")
        m = re.search(r"c\.source_id IN \(([0-9,]+)\)", q)
        self.searched_dr3 |= {int(x) for x in m.group(1).split(",")}
        return pd.read_sql(q, self.con)

    def by_ids(self, table, ids, cols="*", id_col="source_id", batch=400):
        ids = [int(i) for i in ids]
        self.calls.append(("by_ids", table, id_col))
        if table == "gaiadr4.dr3_neighbourhood":
            if self.fail.get("companion_map") and id_col == "dr3_source_id":
                raise RuntimeError("gave up after 6 tries: 503")
            return self.nbhd[self.nbhd[id_col].isin(ids)].reset_index(drop=True)
        self.dr4_requests[table] = (cols, ids)
        if table == "gaiadr4.nss_two_body_orbit" and (cols.strip() == "*" or "original_solution_types" in cols):
            from astropy.io.votable import parse  # the real reader the archive client uses
            parse(self.votable).get_first_table().to_table()
        return pd.DataFrame({"source_id": pd.Series(ids, dtype="int64")})


def run_main(tmp_path, monkeypatch, cand_ids, dr3_rows, nbhd_rows, fail=None, cand_file=None, pre=None):
    (tmp_path / "data" / "pairs").mkdir(parents=True)
    if cand_file:
        os.symlink(cand_file, tmp_path / "data" / "dr4_exoplanet_candidates.csv.gz")
    else:
        pd.DataFrame({"source_id": cand_ids}).to_csv(tmp_path / "data" / "dr4_exoplanet_candidates.csv.gz",
                                                     index=False)
    for name, text in (pre or {}).items():
        (tmp_path / "data" / "pairs" / name).write_text(text)
    fake = FakeArchive(str(tmp_path), dr3_rows, nbhd_rows, fail)
    mod = types.ModuleType("dr4lookup")
    mod.tap, mod.by_ids = fake.tap, fake.by_ids
    monkeypatch.setitem(sys.modules, "dr4lookup", mod)
    monkeypatch.setattr(dr4_pairs.time, "sleep", lambda s: None)
    monkeypatch.chdir(tmp_path)
    err = None
    try:
        dr4_pairs.main()
    except Exception as e:  # noqa: BLE001
        err = e
    logp = tmp_path / "data" / "pairs" / "log.json"
    log = json.load(open(logp)) if logp.exists() else None
    return log, tmp_path / "data" / "pairs", fake, err


ARCSEC = 1 / 3600.0
HOST = star(1001, 150.0, 20.0, 10.0)
COMP = star(1002, 150.0, 20.0 + 5 * ARCSEC, 10.01, pmra=50.3, pmdec=-20.2, g=14.0)
FIELD = star(1003, 150.0, 20.0 + 10 * ARCSEC, 9.0, g=15.0)       # parallax 50 sigma off
FAR = star(1004, 150.0, 20.0 + 40 * ARCSEC, 10.0, g=15.0)        # outside 3,000 au (30 arcsec)
BACKGROUND = star(1005, 150.0, 20.0 - 8 * ARCSEC, 4.0, g=16.0)   # parallax < half the host's
NB_HAPPY = [(1001, 1001, 0.5, 0.0, True, True), (1002, 1002, 0.5, 0.0, True, True)]


# ------------------------------------------------------------- scientific criteria vs El-Badry et al. 2021
def test_formula_units_and_mass_assumption():
    """0.44 mas/yr coefficient = circular orbit, total mass 5 Msun (eq. 6/7): derive it from G, 1 au, 1 yr."""
    v_kms = 29.7847 * math.sqrt(5.0 / 1000.0)  # orbital speed at 1,000 au for 5 Msun
    mu = v_kms / 4.740470 * 1.0                # at parallax 1 mas, theta = 1 arcsec -> s = 1,000 au
    assert abs(mu - dr4_pairs.dmu_orbit(1.0, 1.0)) / mu < 0.01


def test_parallax_tolerance_stays_3_sigma_beyond_4_arcsec():
    h, n = _pair((10.0, 0.1, 50, 0.05, -20, 0.05), (10.5, 0.05, 50, 0.05, -20, 0.05))  # 4.5 sigma apart
    assert not comoving(h, n, np.array([10.0]))[0]


def test_defect_parallax_tolerance_is_6_sigma_below_4_arcsec():
    """El-Badry et al. 2021 eq. 2: b = 6 for theta < 4 arcsec (parallax errors underestimated at close
    separation). The code uses b = 3 everywhere, so close, real pairs (the dynamically relevant ones) drop."""
    h, n = _pair((10.0, 0.1, 50, 0.05, -20, 0.05), (10.5, 0.05, 50, 0.05, -20, 0.05))  # 4.5 sigma apart
    assert comoving(h, n, np.array([2.0]))[0]


def test_defect_pm_uncertainty_is_projected_on_the_pm_difference():
    """El-Badry et al. 2021 eq. 5: sigma_dmu = sqrt((s_a1^2+s_a2^2) dmu_a^2 + (s_d1^2+s_d2^2) dmu_d^2) / dmu.
    The code adds all four variances, so a large Dec error inflates the tolerance on a pure-RA difference."""
    h, n = _pair((1.0, 0.01, 50.0, 0.05, -20.0, 5.0), (1.0, 0.01, 60.0, 0.05, -20.0, 5.0))
    # dmu = 10 mas/yr along RA; eq. 5 sigma = 0.071 -> limit 0.25 + 0.14 = 0.40 mas/yr -> not co-moving
    assert not comoving(h, n, np.array([3.0]))[0]


def test_defect_low_precision_neighbour_rejected_like_elbadry():
    """El-Badry et al. 2021 Sec. 2: both stars need parallax_over_error > 5 (and parallax_error < 2 mas).
    With no such cut a poorly measured field star passes on its large error bars alone."""
    h, n = _pair((2.0, 0.02, 10.0, 0.05, -5.0, 0.05), (1.2, 0.5, 10.5, 0.6, -5.5, 0.6))  # neighbour poe = 2.4
    assert not comoving(h, n, np.array([5.0]))[0]


# ------------------------------------------------------------------- the ADQL text, executed in SQLite
def test_query_geometry_units_and_server_cuts():
    con = adql_sqlite([HOST, COMP, FIELD, FAR, BACKGROUND])
    r = pd.read_sql(neighbour_query([1001]), con)
    assert sorted(r.n_source_id) == [1002, 1003]          # FAR outside 30", BACKGROUND cut, self excluded
    assert abs(r.set_index("n_source_id").sep_arcsec[1002] - 5.0) < 1e-6
    assert set(r.columns) >= {f"h_{c}" for c in COLS3} | {f"n_{c}" for c in COLS3} | {"sep_arcsec"}


def test_defect_two_parameter_neighbour_is_not_silently_lost():
    """A DR3 neighbour 1.5" from the host with a 2-parameter solution (NULL parallax, common next to bright
    stars) is the most likely culprit for an acceleration, but `n.parallax > 0.5 * c.parallax` is NULL for it,
    so the query drops it and no output records that it exists."""
    close2p = star(1006, 150.0, 20.0 + 1.5 * ARCSEC, None, eplx=None, pmra=None, pmdec=None, epm=None, g=13.0)
    con = adql_sqlite([HOST, close2p])
    r = pd.read_sql(neighbour_query([1001]), con)
    assert 1006 in set(r.n_source_id)


# ------------------------------------------------------------------------ main(), end to end, offline
def test_main_happy_path(tmp_path, monkeypatch):
    log, out, fake, err = run_main(tmp_path, monkeypatch, [1001], [HOST, COMP, FIELD, FAR, BACKGROUND], NB_HAPPY)
    assert err is None and log["comoving_pairs"] == 1 and log["neighbour_rows"] == 2
    cm = pd.read_csv(out / "comoving_pairs.csv")
    assert cm.n_source_id.tolist() == [1002] and cm.dr4_source_id.tolist() == [1001]
    assert abs(cm.sep_au[0] - 500.0) < 0.1


def test_defect_nss_two_body_orbit_request_is_readable(tmp_path, monkeypatch):
    """SELECT * on gaiadr4.nss_two_body_orbit returns original_solution_types (char, arraysize '50x'), which
    astropy's VOTable reader rejects (E01; see data/vetting/log.json and commit 744983c). The orbit table, the
    one the science needs most, comes back as an error every run."""
    log, out, fake, err = run_main(tmp_path, monkeypatch, [1001], [HOST, COMP], NB_HAPPY)
    assert "dr4_nss_two_body_orbit_error" not in log, log.get("dr4_nss_two_body_orbit_error")
    assert (out / "dr4_nss_two_body_orbit.csv").exists()


def test_defect_host_without_probable_match_is_not_mapped_to_another_star(tmp_path, monkeypatch):
    """dr3_neighbourhood also lists unrelated DR3 stars up to ~2" away with probable_match = False (161 of
    2,315 rows in data/dr4/wd50_map.csv). Sorting puts True first, but if a DR4 host has no True row the
    code still takes the nearest False row and pairs a different star's astrometry with the host."""
    other = star(2002, 200.0, 10.0, 8.0)
    other_comp = star(2003, 200.0, 10.0 + 6 * ARCSEC, 8.0, pmra=50.2)
    nb = [(2001, 2002, 1500.0, 2.5, True, False)]
    log, out, fake, err = run_main(tmp_path, monkeypatch, [2001], [other, other_comp], nb)
    assert err is None
    assert 2002 not in fake.searched_dr3


def test_defect_host_missing_from_neighbourhood_falls_back_to_same_id(tmp_path, monkeypatch):
    """Some sources keep their DR3 id in DR4 but have no dr3_neighbourhood row (4 of 2,178 WDs; handled in
    tools/dr4_labels.py, commit e47b320). Here they vanish from the sample without a trace."""
    h = star(3001, 120.0, -30.0, 12.0)
    c = star(3002, 120.0, -30.0 + 4 * ARCSEC, 12.0, pmra=50.1)
    log, out, fake, err = run_main(tmp_path, monkeypatch, [3001], [h, c], [])
    assert err is None
    assert 3001 in fake.searched_dr3


def test_defect_companion_without_probable_match_gets_no_dr4_id(tmp_path, monkeypatch):
    h = star(4001, 80.0, 5.0, 20.0)
    c = star(4002, 80.0, 5.0 + 3 * ARCSEC, 20.0, pmra=50.5, g=15.0)
    nb = [(4001, 4001, 0.4, 0.0, True, True), (4999, 4002, 1800.0, 4.0, True, False)]
    log, out, fake, err = run_main(tmp_path, monkeypatch, [4001], [h, c], nb)
    assert err is None and log["comoving_pairs"] == 1
    assert 4999 not in fake.dr4_requests["gaiadr4.nss_acceleration_astro"][1]


def test_defect_two_parameter_host_is_accounted_for(tmp_path, monkeypatch):
    """A host whose DR3 counterpart has no parallax is dropped server-side (c.parallax > 0). The log cannot
    tell it apart from a host that was searched and has no neighbours."""
    h2p = star(5001, 60.0, 40.0, None, eplx=None, pmra=None, pmdec=None, epm=None)
    log, out, fake, err = run_main(tmp_path, monkeypatch, [5001, 1001], [h2p, HOST, COMP],
                                   NB_HAPPY + [(5001, 5001, 0.3, 0.0, True, True)])
    assert err is None
    hits = {k: v for k, v in log.items() if re.search(r"parallax|not_searched|skipped|no_dr3", k)
            and isinstance(v, int)}
    assert 1 in hits.values(), f"no log entry counts the 1 host without a DR3 parallax: {sorted(log)}"


def test_defect_log_written_when_companion_mapping_fails(tmp_path, monkeypatch):
    """Step 4's companion DR3->DR4 lookup is outside any try block: one archive failure there kills the run
    after the expensive neighbour search, and log.json (counts, errors) is never written."""
    log, out, fake, err = run_main(tmp_path, monkeypatch, [1001], [HOST, COMP], NB_HAPPY,
                                   fail={"companion_map": True})
    assert log is not None, f"main raised {err!r} and wrote no log.json"


def test_defect_stale_outputs_from_previous_run_not_left_behind(tmp_path, monkeypatch):
    """Outputs are overwritten only when a step succeeds. A rerun whose neighbour batches all fail keeps the
    previous run's comoving_pairs.csv and dr4_* files next to the new log.json, and the workflow commits both."""
    stale = {"comoving_pairs.csv": "STALE FROM PREVIOUS RUN\n", "dr4_nss_acceleration_astro.csv": "STALE\n"}
    log, out, fake, err = run_main(tmp_path, monkeypatch, [1001], [HOST, COMP], NB_HAPPY,
                                   fail={"neighbours": True}, pre=stale)
    assert err is None and log["neighbour_batch_errors"]
    left = [n for n, t in stale.items() if (out / n).exists() and (out / n).read_text() == t]
    assert not left, f"stale files kept: {left}"


def test_defect_async_jobs_within_anonymous_limit(tmp_path, monkeypatch):
    """Commit d4290c1 records a 50-job limit for anonymous async jobs on the ESA archive. The neighbour step
    launches one async job per 150 hosts and never deletes them: 64 jobs for the real 9,581 hosts.
    (Server behaviour cannot be checked offline; this pins the job count.)"""
    real = os.path.join(ROOT, "data", "dr4_exoplanet_candidates.csv.gz")
    ids = pd.read_csv(real).source_id.astype("int64").unique()
    nb = [(int(i), int(i), 0.1, 0.0, True, True) for i in ids]
    log, out, fake, err = run_main(tmp_path, monkeypatch, None, [], nb, cand_file=real)
    n_async = sum(1 for c in fake.calls if c[0] == "tap" and c[1])
    assert n_async <= 50, f"{n_async} async jobs"


# ------------------------------------------------------------------------------------------- workflow
def _commit_script():
    wf = yaml.safe_load(open(os.path.join(ROOT, ".github", "workflows", "pairs.yml")))
    step = next(s for s in wf["jobs"]["run"]["steps"] if s.get("name") == "commit")
    return step["run"].replace("sleep 5", "sleep 0")


def _git(cwd, *a):
    return subprocess.run(["git", "-c", "user.name=t", "-c", "user.email=t@t", *a], cwd=cwd, check=True,
                          capture_output=True, text=True).stdout


def test_defect_workflow_rebase_keeps_this_runs_results(tmp_path):
    """`git pull --rebase -X ours`: during a rebase 'ours' is the upstream side, so on a conflict in
    data/pairs the remote's (older run's) files win and this run's results are silently thrown away.
    Happens when a run was queued behind another (checkout is the dispatch-time commit)."""
    remote, seed, a, b = (tmp_path / x for x in ("remote.git", "seed", "a", "b"))
    _git(tmp_path, "init", "-q", "--bare", "-b", "main", str(remote))
    _git(tmp_path, "clone", "-q", str(remote), str(seed))
    (seed / "data" / "pairs").mkdir(parents=True)
    (seed / "data" / "pairs" / "log.json").write_text("seed\n")
    _git(seed, "checkout", "-q", "-b", "main")
    _git(seed, "add", "-A"); _git(seed, "commit", "-qm", "seed"); _git(seed, "push", "-q", "origin", "main")
    _git(tmp_path, "clone", "-q", str(remote), str(a))
    _git(tmp_path, "clone", "-q", str(remote), str(b))          # run B checked out before run A pushed
    (a / "data" / "pairs" / "log.json").write_text("run A (older)\n")
    _git(a, "add", "-A"); _git(a, "commit", "-qm", "A"); _git(a, "push", "-q", "origin", "main")
    (b / "data" / "pairs" / "log.json").write_text("run B (this run)\n")
    subprocess.run(["bash", "-c", _commit_script()], cwd=b, capture_output=True, text=True)
    final = _git(tmp_path, "--git-dir", str(remote), "show", "main:data/pairs/log.json")
    assert final == "run B (this run)\n", f"remote has {final!r}"


def test_defect_workflow_commit_step_fails_when_push_fails(tmp_path):
    """The retry loop ends on `sleep`, so the step exits 0 even when all three pushes fail."""
    _git(tmp_path, "init", "-q", "-b", "main")
    (tmp_path / "data" / "pairs").mkdir(parents=True)
    (tmp_path / "data" / "pairs" / "log.json").write_text("{}\n")
    r = subprocess.run(["bash", "-c", _commit_script()], cwd=tmp_path, capture_output=True, text=True)
    assert r.returncode != 0, "push failed three times but the step reported success"
