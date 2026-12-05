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
