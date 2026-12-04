"""Vetting extras (4 Dec 2026): independent numbers to test our readings of Stein 2051 B and van Maanen 2.
- DR4 positions and radial velocities of Stein 2051 A and B (does B's orbital acceleration point at A? does the
  shared acceleration term match the measured radial velocity via perspective acceleration?)
- any resolved-pair orbit DPAC gives for the pair
- DPAC's supplementary (alternative) solutions for van Maanen 2 and Stein 2051 B
Writes data/vetting/*.csv and data/vetting/log.json."""
import json, os, time
import pandas as pd
from astroquery.gaia import Gaia
Gaia.ROW_LIMIT = -1
D = "data/vetting"; os.makedirs(D, exist_ok=True)
IDS = {470826482637310848: "Stein 2051 B", 470826482637310080: "Stein 2051 A", 2552928187080872832: "van Maanen 2"}
idl = ",".join(str(i) for i in IDS)
log = {"utc": time.strftime("%Y-%m-%d %H:%M", time.gmtime())}
Q = {
    "gaia_source": f"SELECT source_id, ra, dec, parallax, pmra, pmdec, radial_velocity, radial_velocity_error, rv_nb_transits, phot_g_mean_mag, ruwe FROM gaiadr4.gaia_source WHERE source_id IN ({idl})",
    "resolved_pair_orbit": f"SELECT * FROM gaiadr4.resolved_pair_orbit WHERE source_id IN ({idl})",
    "nss_two_body_orbit_supp": f"SELECT * FROM gaiadr4.nss_two_body_orbit_supp WHERE source_id IN ({idl})",
    "nss_acceleration_astro_supp": f"SELECT * FROM gaiadr4.nss_acceleration_astro_supp WHERE source_id IN ({idl})",
    "nss_acceleration_astro": f"SELECT * FROM gaiadr4.nss_acceleration_astro WHERE source_id IN ({idl})",
    "schema": "SELECT table_name, column_name, description FROM tap_schema.columns WHERE table_name IN ('gaiadr4.resolved_pair_orbit','gaiadr4.nss_two_body_orbit_supp','gaiadr4.nss_acceleration_astro_supp','gaiadr4.nss_acceleration_astro')",
}
for name, q in Q.items():
    for fmt in ("votable", "csv"):
        try:
            d = Gaia.launch_job(q, output_format=fmt).get_results().to_pandas()
            d.to_csv(f"{D}/{name}.csv", index=False); log[name] = len(d); break
        except Exception as e:
            log[f"{name}_error_{fmt}"] = repr(e)[:300]
    time.sleep(3)
json.dump(log, open(f"{D}/log.json", "w"), indent=1)
print(json.dumps(log, indent=1))
for f in ("gaia_source", "nss_acceleration_astro"):
    p = f"{D}/{f}.csv"
    if os.path.exists(p): print(open(p).read())
