"""Acceptance tests for tools/dr4_pairs.py (offline; no archive access)."""
import os
import sys

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "tools"))
from dr4_pairs import comoving, dmu_orbit, neighbour_query  # noqa: E402


def _row(plx, eplx, pmra, pmdec, epm=0.05):
    return {"parallax": np.array([plx]), "parallax_error": np.array([eplx]),
            "pmra": np.array([pmra]), "pmra_error": np.array([epm]),
            "pmdec": np.array([pmdec]), "pmdec_error": np.array([epm])}


def test_dmu_orbit_formula():
    # El-Badry et al. 2021: 0.44 mas/yr at parallax 1 mas and 1 arcsec; scales as plx^1.5 theta^-0.5
    assert abs(dmu_orbit(1.0, 1.0) - 0.44) < 1e-12
    assert abs(dmu_orbit(4.0, 4.0) - 0.44 * 8 / 2) < 1e-12


def test_bound_pair_like_stein2051_is_comoving():
    # parallax ~181 mas, 10.3 arcsec apart: allowed orbital dmu ~ 0.44*181^1.5/sqrt(10.3) ~ 334 mas/yr
    h = _row(181.27, 0.02, 1334.8, -1947.6)
    n = _row(181.24, 0.03, 1334.8 + 60.0, -1947.6 - 40.0)
    assert comoving(h, n, np.array([10.26]))[0]


def test_unrelated_star_is_not_comoving():
    h = _row(10.0, 0.02, 50.0, -20.0)
    far_parallax = _row(5.0, 0.02, 50.0, -20.0)
    fast = _row(10.0, 0.02, 120.0, 30.0)  # 86 mas/yr off; bound limit at 20" is ~3.1 mas/yr
    assert not comoving(h, far_parallax, np.array([20.0]))[0]
    assert not comoving(h, fast, np.array([20.0]))[0]


def test_missing_values_are_not_comoving():
    h = _row(10.0, 0.02, 50.0, -20.0)
    n = _row(np.nan, 0.02, 50.0, -20.0)
    assert not comoving(h, n, np.array([5.0]))[0]


def test_query_shape():
    q = neighbour_query([1, 2, 3])
    assert "gaiadr3.gaia_source" in q and "CONTAINS" in q and "IN (1,2,3)" in q
    assert "n.source_id <> c.source_id" in q and "3.0 * c.parallax / 3600.0" in q


# --- cone_query (per-host form used since 5 Dec run #2), executed in the auditor's SQLite ADQL harness
def _harness():
    import test_audit_pairs as A
    return A


def test_cone_query_geometry_and_cuts():
    A = _harness()
    import pandas as pd
    from dr4_pairs import cone_query
    con = A.adql_sqlite([A.HOST, A.COMP, A.FIELD, A.FAR, A.BACKGROUND])
    r = pd.read_sql(cone_query(A.HOST), con)
    assert sorted(r.n_source_id) == [1002, 1003]          # FAR outside 30", BACKGROUND cut, self excluded
    assert abs(r.set_index("n_source_id").sep_arcsec[1002] - 5.0) < 1e-6
    assert (r.h_source_id == 1001).all()


def test_cone_query_keeps_close_unmeasured_neighbour_only():
    A = _harness()
    import pandas as pd
    from dr4_pairs import cone_query
    close2p = A.star(1006, 150.0, 20.0 + 1.5 * A.ARCSEC, None, eplx=None, pmra=None, pmdec=None, epm=None)
    far2p = A.star(1007, 150.0, 20.0 + 12 * A.ARCSEC, None, eplx=None, pmra=None, pmdec=None, epm=None)
    con = A.adql_sqlite([A.HOST, close2p, far2p])
    r = pd.read_sql(cone_query(A.HOST), con)
    assert set(r.n_source_id) == {1006}


def test_cone_radius_capped_at_600_arcsec():
    from dr4_pairs import cone_query
    q = cone_query({"source_id": 1, "ra": 10.0, "dec": 5.0, "parallax": 400.0})
    assert "0.16666666666666666" in q          # 600 arcsec in degrees


def test_hosts_beyond_100pc_are_counted_not_searched(tmp_path, monkeypatch):
    A = _harness()
    far = A.star(6001, 30.0, 10.0, 5.0)                 # 200 pc
    log, out, fake, err = A.run_main(tmp_path, monkeypatch, [6001, 1001], [far, A.HOST, A.COMP],
                                     A.NB_HAPPY + [(6001, 6001, 0.2, 0.0, True, True)])
    assert err is None and log["hosts_beyond_100pc"] == 1 and log["hosts_searched"] == 1
