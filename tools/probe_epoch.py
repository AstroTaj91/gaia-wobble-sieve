"""Find the working DR4 epoch-astrometry download recipe on 3 white dwarfs; write results/dr4_epoch_probe.json."""
import json, time, traceback
import pandas as pd
from astroquery.gaia import Gaia
ids = list(pd.read_csv("data/targets_wd50.csv", dtype={"source_id": str}).source_id.astype("int64")[:3])
out = {"utc": time.strftime("%Y-%m-%d %H:%M", time.gmtime()), "ids": ids, "tries": {}}
for ds in ["DATAMODEL_STANDARD", "DATAMODEL_GAIA"]:
    for fmt in ["votable", "ecsv", "csv", "fits"]:
        key = f"{ds}/{fmt}"
        try:
            res = Gaia.load_data(ids=ids, data_release="Gaia DR4", retrieval_type="EPOCH_ASTROMETRY",
                                 format=fmt, data_structure=ds, verbose=False)
            info = {"keys": list(res.keys())[:5]}
            for k, v in list(res.items())[:1]:
                v0 = v[0] if isinstance(v, list) else v
                t = v0.to_table() if hasattr(v0, "to_table") else v0
                df = t.to_pandas() if hasattr(t, "to_pandas") else pd.DataFrame(t)
                info.update(type=str(type(v0)), n_items=len(v) if isinstance(v, list) else 1,
                            shape=list(df.shape), columns=list(df.columns)[:60],
                            head=df.head(2).astype(str).to_dict("records"))
            out["tries"][key] = info
            print("OK", key, info.get("shape"), flush=True)
        except Exception as e:
            out["tries"][key] = "ERROR " + repr(e)[:500]; print("ERR", key, repr(e)[:200], flush=True)
        time.sleep(5)
json.dump(out, open("results/dr4_epoch_probe.json", "w"), indent=1, default=str)
