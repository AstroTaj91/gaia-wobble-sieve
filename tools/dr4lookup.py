"""Small, polite helpers for Gaia DR4 table lookups through ESA's TAP service (release week: expect 503s).
Shared by Mission 5 (white dwarfs) and Mission 10 (young stars)."""
import time
import pandas as pd


def _gaia():
    from astroquery.gaia import Gaia
    Gaia.ROW_LIMIT = -1
    return Gaia


def tap(q, tries=6, wait=60, use_async=False):
    """Run an ADQL query; on 503/overload wait and retry (60 s, 120 s, ...)."""
    G = _gaia()
    last = None
    for i in range(tries):
        try:
            job = G.launch_job_async(q) if use_async else G.launch_job(q)
            return job.get_results().to_pandas()
        except Exception as e:
            last = e
            msg = repr(e)
            if "503" in msg or "Service Unavailable" in msg or "timed out" in msg.lower() or "502" in msg:
                time.sleep(wait * (i + 1))
                continue
            raise
    raise RuntimeError(f"gave up after {tries} tries: {repr(last)[:300]}")


def schema(tables):
    names = ",".join(f"'{t}'" for t in tables)
    return tap(f"SELECT table_name, column_name, datatype, unit, description FROM tap_schema.columns "
               f"WHERE table_name IN ({names})")


def by_ids(table, ids, cols="*", id_col="source_id", batch=400):
    parts = []
    ids = [int(i) for i in ids]
    for k in range(0, len(ids), batch):
        idl = ",".join(str(i) for i in ids[k:k + batch])
        parts.append(tap(f"SELECT {cols} FROM {table} WHERE {id_col} IN ({idl})"))
    return pd.concat(parts, ignore_index=True) if parts else pd.DataFrame()


def dr3_to_dr4(dr3_ids, sch):
    """Map DR3 source_ids to DR4 using gaiadr4.dr3_neighbourhood (column names read from the schema)."""
    cols = sch[sch.table_name == "gaiadr4.dr3_neighbourhood"].column_name.str.lower().tolist()
    c3 = next((c for c in cols if c in ("dr3_source_id",)), None) or next((c for c in cols if "dr3" in c and "source_id" in c), None)
    c4 = next((c for c in cols if c in ("dr4_source_id", "source_id")), None)
    if not c3 or not c4:
        raise RuntimeError(f"unexpected dr3_neighbourhood columns: {cols}")
    m = by_ids("gaiadr4.dr3_neighbourhood", dr3_ids, cols="*", id_col=c3)
    return m.rename(columns={c3: "dr3_source_id", c4: "dr4_source_id"})
