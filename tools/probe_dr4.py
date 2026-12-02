"""Release-day probe: is ESA's Gaia archive serving DR4, what are the table names, and which
DataLink options work? Writes results/dr4_probe.json. Light on the archive: a handful of small calls."""
import json, time, traceback

out = {"utc": time.strftime("%Y-%m-%d %H:%M:%S", time.gmtime())}
try:
    import astroquery
    out["astroquery_version"] = astroquery.__version__
    from astroquery.gaia import Gaia
    out["valid_retrieval_types"] = list(getattr(Gaia, "VALID_DATALINK_RETRIEVAL_TYPES", []))
    out["valid_data_structures"] = list(getattr(Gaia, "VALID_DATALINK_DATA_STRUCTURES", []))
    try:
        names = [t.get_qualified_name() for t in Gaia.load_tables(only_names=True)]
        out["dr4_tables"] = sorted(n for n in names if "dr4" in n.lower())
        out["n_tables_total"] = len(names)
    except Exception as e:
        out["load_tables_error"] = repr(e)[:500]
    # one tiny TAP query against DR4 to see if the main table answers
    for tbl in ["gaiadr4.gaia_source", "gaiadr4.gaia_source_lite"]:
        try:
            r = Gaia.launch_job(f"SELECT TOP 3 source_id, ra, dec, parallax FROM {tbl}").get_results()
            out.setdefault("tap_ok", {})[tbl] = [int(x) for x in r["source_id"]]
        except Exception as e:
            out.setdefault("tap_error", {})[tbl] = repr(e)[:300]
    # DataLink: one known white dwarf from our target list, every documented data structure
    import pandas as pd
    sid = int(pd.read_csv("data/targets_dr3_quality.csv").source_id.iloc[0])
    out["test_source_id"] = sid
    for ds in (out["valid_data_structures"] or ["INDIVIDUAL", "COMBINED", "RAW"]):
        try:
            res = Gaia.load_data(ids=[sid], data_release="Gaia DR4", retrieval_type="EPOCH_ASTROMETRY",
                                 format="votable", data_structure=ds)
            out.setdefault("datalink", {})[ds] = {k: len(v) for k, v in res.items()}
        except Exception as e:
            out.setdefault("datalink", {})[ds] = "ERROR " + repr(e)[:300]
except Exception:
    out["fatal"] = traceback.format_exc()[-800:]
json.dump(out, open("results/dr4_probe.json", "w"), indent=1)
print(json.dumps(out, indent=1))
