"""Probe (5 Dec 2026): which form of the DR3 neighbour self-join does ESA's Gaia TAP accept?
dr4-pairs run #1 got HTTP 500 on all 39 neighbour batches. This tries several ADQL forms on two hosts
(Stein 2051 B, whose partner Stein 2051 A must come back, and a second candidate host), sync and async,
and writes data/pairs_probe/probe.json. No science, no claims."""
import json
import os
import sys
import time

sys.path.insert(0, os.path.dirname(__file__))
from dr4_pairs import DR3_COLS, neighbour_query  # noqa: E402

OUT = "data/pairs_probe"
STEIN_B, STEIN_A = 470826482637310848, 470826482637310080
OTHER = 423297927866697088  # first entry of the DR4 candidate catalogue (Gaia-ASOI-00022)
IDS = [STEIN_B, OTHER]


def cols(prefix, alias):
    return ", ".join(f"{alias}.{c} AS {prefix}_{c}" for c in DR3_COLS)


def q(idl, radius_expr, where_extra, point="POINT(c.ra, c.dec)", npoint="POINT(n.ra, n.dec)",
      circle_pre="CIRCLE(c.ra, c.dec, "):
    return (f"SELECT {cols('h', 'c')}, {cols('n', 'n')}, DISTANCE({point}, {npoint}) * 3600 AS sep_arcsec "
            f"FROM gaiadr3.gaia_source AS c JOIN gaiadr3.gaia_source AS n "
            f"ON 1 = CONTAINS({npoint}, {circle_pre}{radius_expr})) "
            f"WHERE c.source_id IN ({idl}) AND c.parallax > 0 AND n.source_id <> c.source_id {where_extra}")


def main():
    from astroquery.gaia import Gaia
    Gaia.ROW_LIMIT = -1
    os.makedirs(OUT, exist_ok=True)
    idl = ",".join(str(i) for i in IDS)
    variants = {
        "v1_current": neighbour_query(IDS),
        "v2_no_or_clause": q(idl, "3.0 * c.parallax / 3600.0", "AND n.parallax > 0.5 * c.parallax"),
        "v3_fixed_radius_local_cut": q(idl, "0.17", ""),
        "v4_icrs_per_row": q(idl, "3.0 * c.parallax / 3600.0", "AND n.parallax > 0.5 * c.parallax",
                             point="POINT('ICRS', c.ra, c.dec)", npoint="POINT('ICRS', n.ra, n.dec)",
                             circle_pre="CIRCLE('ICRS', c.ra, c.dec, "),
        "v5_icrs_fixed": q(idl, "0.17", "",
                           point="POINT('ICRS', c.ra, c.dec)", npoint="POINT('ICRS', n.ra, n.dec)",
                           circle_pre="CIRCLE('ICRS', c.ra, c.dec, "),
        "v6_where_contains": (f"SELECT {cols('h', 'c')}, {cols('n', 'n')}, "
                              f"DISTANCE(POINT(c.ra, c.dec), POINT(n.ra, n.dec)) * 3600 AS sep_arcsec "
                              f"FROM gaiadr3.gaia_source AS c, gaiadr3.gaia_source AS n "
                              f"WHERE c.source_id IN ({idl}) AND c.parallax > 0 AND n.source_id <> c.source_id "
                              f"AND 1 = CONTAINS(POINT(n.ra, n.dec), CIRCLE(c.ra, c.dec, 3.0 * c.parallax / 3600.0)) "
                              f"AND n.parallax > 0.5 * c.parallax"),
    }
    res = {"utc": time.strftime("%Y-%m-%d %H:%M", time.gmtime())}
    for name, query in variants.items():
        for mode in ("sync", "async"):
            key = f"{name}_{mode}"
            t0 = time.time()
            try:
                job = Gaia.launch_job_async(query) if mode == "async" else Gaia.launch_job(query)
                d = job.get_results().to_pandas()
                d.columns = [c.lower() for c in d.columns]
                ids = set(d.get("n_source_id", []).astype("int64")) if len(d) else set()
                res[key] = {"ok": True, "rows": len(d), "stein_a_found": STEIN_A in ids,
                            "seconds": round(time.time() - t0, 1)}
                if len(d):
                    d.to_csv(f"{OUT}/{key}.csv", index=False)
            except Exception as e:
                res[key] = {"ok": False, "error": repr(e)[:400], "seconds": round(time.time() - t0, 1)}
            time.sleep(3)
    res["queries"] = variants
    json.dump(res, open(f"{OUT}/probe.json", "w"), indent=1)
    print(json.dumps({k: v for k, v in res.items() if k != "queries"}, indent=1))


if __name__ == "__main__":
    main()
