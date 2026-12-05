"""Stein 2051 A + B: joint analysis of Gaia DR4 epoch astrometry (written 5 Dec 2026).

Question: is DPAC's DR4 planet candidate on the white dwarf Stein 2051 B (Gaia-ASOI-01310,
an OrbitalPoorlyConstrained solution, P ~ 2011 d) explained by B's slow orbit around its
M-dwarf partner Stein 2051 A?

Steps (every number in the note comes from the JSON this script writes):
 1. Per star: single-star (5p), acceleration (7p) and acceleration+jerk (9p) fits to the
    along-scan transits, plus the sieve's Keplerian periodogram (20-4000 d).
 2. Errors scaled so the reduced chi2 of the jerk model is 1 (DR4 per-transit errors are too small).
 3. Perspective acceleration removed: dmu/dt = -2 mu v_r / d (same for both stars, RV of A from DR4).
 4. Two-body test: orbital accelerations must be antiparallel, along the line joining the stars,
    with |a_A| / |a_B| = M_B / M_A. Fitted with emcee.
 5. Comparisons: DPAC's JerkColour solution for A; Sahu et al. 2017 (lensing mass of B);
    Giovinazzi et al. 2026 (arXiv:2611.41878) orbit and mass ratio.

Usage: python tools/stein2051_joint.py  ->  results/stein2051_joint.json
"""
import json, sys, os
import numpy as np, pandas as pd
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from sieve.core import transits, design5, wls, analyse  # noqa: E402

A_ID, B_ID = 470826482637310080, 470826482637310848
RV_A, RV_A_ERR = 27.857088, 0.12854257           # DR4 gaia_source radial_velocity (km/s), Stein 2051 A
AU_KMS = 4.740470446                                # km/s per au/yr
rng = np.random.default_rng(2051)
out = {}

E = pd.read_parquet("data/priority/epoch.parquet")


def fits(T):
    s, c, t = np.sin(T.th.values), np.cos(T.th.values), T.t.values
    X5 = design5(T)
    X7 = np.column_stack([X5, s * t**2 / 2, c * t**2 / 2])
    X9 = np.column_stack([X7, s * t**3 / 6, c * t**3 / 6])
    sig0 = T.e.values
    _, _, c5 = wls(X5, T.w.values, sig0)
    _, _, c7 = wls(X7, T.w.values, sig0)
    _, _, c9 = wls(X9, T.w.values, sig0)
    scale = np.sqrt(c9 / (len(T) - 9))              # error scale factor (jerk model reduced chi2 -> 1)
    sig = sig0 * scale
    res = {"n_transits": len(T), "baseline_yr": float(t.max() - t.min()), "error_scale": float(scale),
           "chi2_5p": c5, "chi2_7p": c7, "chi2_9p": c9}
    for name, X in (("accel", X7), ("jerk", X9)):
        W = X / sig[:, None]
        cov = np.linalg.inv(W.T @ W)
        x = cov @ (W.T @ (T.w.values / sig))
        res[name] = {"params": x.tolist(), "g": x[5:7].tolist(), "g_cov": cov[5:7, 5:7].tolist(),
                     "g_err": np.sqrt(np.diag(cov)[5:7]).tolist(), "parallax": float(x[2]),
                     "pm": x[3:5].tolist()}
    return res, sig


per = {}
for name, sid in (("A", A_ID), ("B", B_ID)):
    T = transits(E, sid)
    r, sig = fits(T)
    # Keplerian periodogram with the same (scaled) errors, for the "how much does acceleration explain" test
    K = analyse(T, jitter=0.0)
    scale = r["error_scale"]
    r["keplerian_raw"] = {k: float(K[k]) for k in ("P_d", "e", "a0_mas", "dchi2", "dchi2_accel", "dchi2_jerk")}
    r["keplerian_scaled"] = {"dchi2": K["dchi2"] / scale**2, "dchi2_accel": K["dchi2_accel"] / scale**2,
                             "dchi2_jerk": K["dchi2_jerk"] / scale**2}
    r["fraction_explained_by_accel"] = K["dchi2_accel"] / K["dchi2"]
    r["fraction_explained_by_jerk"] = K["dchi2_jerk"] / K["dchi2"]
    per[name] = r
out["per_star"] = per

# ---- geometry from DR4 positions (gaia_source) ----
gs = pd.read_csv("data/vetting/gaia_source.csv").set_index("source_id")
raA, deA = gs.loc[A_ID, ["ra", "dec"]]
raB, deB = gs.loc[B_ID, ["ra", "dec"]]
dx = (raB - raA) * np.cos(np.radians((deA + deB) / 2)) * 3.6e6   # mas, east
dy = (deB - deA) * 3.6e6                                         # mas, north
sep_mas = float(np.hypot(dx, dy)); pa_AB = float(np.degrees(np.arctan2(dx, dy)) % 360)
plx = per["A"]["jerk"]["parallax"]
out["geometry"] = {"sep_arcsec": sep_mas / 1e3, "pa_A_to_B_deg": pa_AB, "parallax_A_mas": plx,
                   "parallax_B_mas": per["B"]["jerk"]["parallax"], "proj_sep_au": sep_mas / plx}


def perspective(pm, vr, plx_mas):
    """Perspective (secular) acceleration in mas/yr^2: -2 mu v_r / d, vector along mu."""
    return -2.0 * np.asarray(pm) * vr * (plx_mas / 1e3) / (AU_KMS * 206264.806)


for model in ("accel", "jerk"):
    pA = perspective(per["A"][model]["pm"], RV_A, plx)
    pB = perspective(per["B"][model]["pm"], RV_A, plx)
    gA = np.array(per["A"][model]["g"]); gB = np.array(per["B"][model]["g"])
    oA, oB = gA - pA, gB - pB
    out[f"orbital_accel_{model}"] = {
        "perspective_A": pA.tolist(), "perspective_B": pB.tolist(),
        "A": oA.tolist(), "B": oB.tolist(), "A_err": per["A"][model]["g_err"], "B_err": per["B"][model]["g_err"],
        "A_mag": float(np.hypot(*oA)), "B_mag": float(np.hypot(*oB)),
        "pa_A_deg": float(np.degrees(np.arctan2(oA[0], oA[1])) % 360),
        "pa_B_deg": float(np.degrees(np.arctan2(oB[0], oB[1])) % 360),
        "naive_ratio_mag": float(np.hypot(*oA) / np.hypot(*oB))}

# ---- DPAC comparison (nss_acceleration_astro JerkColour for A; DPAC removed perspective using RV) ----
d = pd.read_csv("data/vetting/nss_acceleration_astro.csv").iloc[0]
out["dpac_A"] = {"solution_type": d.solution_type, "significance": float(d.significance),
                 "accel": [float(d.acceleration_ra), float(d.acceleration_dec)],
                 "accel_err": [float(d.acceleration_ra_error), float(d.acceleration_dec_error)],
                 "rv_used_in_astrometry": float(d.rv_used_in_astrometry)}

# ---- joint two-body fit with emcee (jerk model = like DPAC's JerkColour; accel model as a check) ----
import emcee
np.random.seed(2051)  # emcee draws from numpy's global generator; fixed so re-runs match the published numbers


def run_mcmc(model):
    gA = np.array(per["A"][model]["g"]); CA = np.array(per["A"][model]["g_cov"])
    gB = np.array(per["B"][model]["g"]); CB = np.array(per["B"][model]["g_cov"])
    pmA = np.array(per["A"][model]["pm"]); pmB = np.array(per["B"][model]["pm"])
    iA, iB = np.linalg.inv(CA), np.linalg.inv(CB)

    def lnp(th):
        ax, ay, lq, vA, dvB = th
        if not (-3 < lq < 3):
            return -np.inf
        vB = vA + dvB
        mA = np.array([ax, ay]) + perspective(pmA, vA, plx)
        mB = -np.array([ax, ay]) / np.exp(lq) + perspective(pmB, vB, plx)
        rA, rB = gA - mA, gB - mB
        return (-0.5 * (rA @ iA @ rA + rB @ iB @ rB)
                - 0.5 * ((vA - RV_A) / RV_A_ERR) ** 2 - 0.5 * (dvB / 3.0) ** 2)  # B's RV = A's +- 3 km/s

    p0 = np.array([*(gA - perspective(pmA, RV_A, plx)), np.log(3.0), RV_A, 0.0])
    nw = 32
    w0 = p0 + 1e-3 * rng.standard_normal((nw, 5)) * np.array([0.01, 0.01, 1, 0.1, 1])
    S = emcee.EnsembleSampler(nw, 5, lnp)
    S.run_mcmc(w0, 6000, progress=False)
    ch = S.get_chain(discard=2000, thin=5, flat=True)
    q = np.exp(ch[:, 2])                       # q = M_B / M_A = |a_A| / |a_B|
    best = ch[np.argmax(S.get_log_prob(discard=2000, thin=5, flat=True))]
    chi2_min = -2 * lnp(best)
    paA = np.degrees(np.arctan2(ch[:, 0], ch[:, 1])) % 360
    pct = lambda x: [float(v) for v in np.percentile(x, [16, 50, 84])]
    MB_sahu = rng.normal(0.675, 0.051, len(q))     # Sahu et al. 2017 lensing mass of B
    MA_g26 = rng.normal(0.252, 0.013, len(q))      # mass-luminosity estimate of A quoted by Giovinazzi et al. 2026
    res = {"q_MB_over_MA": pct(q), "a_A_orbital_mas_yr2": [pct(ch[:, 0]), pct(ch[:, 1])],
           "pa_aA_deg": pct(paA), "chi2_min_incl_priors": float(chi2_min), "dof_data": 1,
           "acceptance": float(np.mean(S.acceptance_fraction)),
           "M_A_given_Sahu_MB": pct(MB_sahu / q), "M_B_given_MA_0p252": pct(MA_g26 * q),
           "frac_q_below_2p37": float(np.mean(q < 2.37))}
    return res


for model in ("jerk", "accel"):
    out[f"mcmc_{model}"] = run_mcmc(model)

# ---- independent check: Giovinazzi et al. 2026 (arXiv:2611.41878, Table 2) orbit predicts the 2017.5 accelerations ----
# Relative orbit of B about A. Their phase is set by the mean longitude at 2010.0, lambda = M + omega
# (checked: with the medians this reproduces the observed DR4 separation, 10.38" at PA 57.7 deg, to <0.01").
# Their T0 posterior (+-360 yr) is not used. Posteriors are sampled as independent (asymmetric) Gaussians,
# which ignores correlations, so the spread is approximate.
def kepler(M, e):
    Ek = np.array(M, float)
    for _ in range(60):
        Ek = Ek - (Ek - e * np.sin(Ek) - M) / (1 - e * np.cos(Ek))
    return Ek


def agauss(med, lo, hi, n):
    z = rng.standard_normal(n)
    return med + np.where(z < 0, z * lo, z * hi)


def g26_predict(a, e, inc, Om, om, lam, MA, MB, t=2017.5):
    P = np.sqrt(a**3 / (MA + MB))
    M = np.radians(lam - om) + 2 * np.pi * (t - 2010.0) / P
    Ek = kepler(np.mod(M, 2 * np.pi), e)
    nu = 2 * np.arctan2(np.sqrt(1 + e) * np.sin(Ek / 2), np.sqrt(1 - e) * np.cos(Ek / 2))
    r = a * (1 - e * np.cos(Ek)); u = np.radians(om) + nu; O, I = np.radians(Om), np.radians(inc)
    v = np.array([r * (np.sin(O) * np.cos(u) + np.cos(O) * np.sin(u) * np.cos(I)),   # east (au)
                  r * (np.cos(O) * np.cos(u) - np.sin(O) * np.sin(u) * np.cos(I)),   # north (au)
                  r * np.sin(u) * np.sin(I)])                                         # line of sight (au)
    k = 4 * np.pi**2 / r**3
    aA = k * MB * v; aB = -k * MA * v                                                 # au/yr^2
    return dict(sep_arcsec=np.hypot(v[0], v[1]) * plx / 1e3, pa_deg=np.degrees(np.arctan2(v[0], v[1])) % 360,
                r_au=r, z_au=v[2], P_yr=P,
                aA_east=aA[0] * plx, aA_north=aA[1] * plx, aB_east=aB[0] * plx, aB_north=aB[1] * plx,
                aA_sky=np.hypot(aA[0], aA[1]) * plx, aB_sky=np.hypot(aB[0], aB[1]) * plx,
                aA_los_m_s_yr=aA[2] * AU_KMS * 1e3)


med = g26_predict(182.0, 0.333, 106.03, 204.96, 101.1, 105.8, 0.257, 0.605)
n = 2_000_000
mc = g26_predict(agauss(182, 11, 13, n), np.clip(agauss(0.333, 0.066, 0.057, n), 0, 0.95), agauss(106.03, 1.17, 0.86, n),
                 agauss(204.96, 0.89, 0.92, n), agauss(101.1, 9.5, 8.3, n), agauss(105.8, 4.3, 4.5, n),
                 agauss(0.257, 0.013, 0.012, n), agauss(0.605, 0.061, 0.105, n))
# Their fit includes the Gaia relative astrometry, so keep only draws that reproduce the observed DR4
# separation (within 0.1" and 0.5 deg): a crude way to restore the correlations the marginals lose.
geo = out["geometry"]
keep = (np.abs(mc["sep_arcsec"] - geo["sep_arcsec"]) < 0.1) & (np.abs(mc["pa_deg"] - geo["pa_A_to_B_deg"]) < 0.5)
mc = {k: v[keep] for k, v in mc.items()}
pct = lambda x: [float(v) for v in np.percentile(x, [16, 50, 84])]
ob = out["orbital_accel_jerk"]
out["giovinazzi2026_prediction"] = {
    "medians": {k: float(v) for k, v in med.items()},
    "mc_16_50_84": {k: pct(v) for k, v in mc.items()},
    "observed_jerk_model": {"aA_sky": ob["A_mag"], "aB_sky": ob["B_mag"], "aA": ob["A"], "aB": ob["B"]},
    "n_kept": int(keep.sum()), "n_drawn": int(n),
    "note": "published marginals sampled as independent Gaussians, then kept only if they reproduce the DR4 separation"}
out["giovinazzi2026_q_MWD_over_MA"] = [2.09, 2.37, 2.78]

os.makedirs("results", exist_ok=True)
json.dump(out, open("results/stein2051_joint.json", "w"), indent=1, default=float)
print(json.dumps(out, indent=1, default=float))
