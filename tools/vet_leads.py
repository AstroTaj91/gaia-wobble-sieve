"""Deep vetting of T1 leads (5 Dec 2026): period uniqueness, grid posterior with inflated errors, injection-recovery,
scan-direction and time-half splits. Writes results/leads_vetting.json."""
import sys, os, glob, json, numpy as np, pandas as pd
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from sieve import core
LEADS = [859567752163281792, 1575357587146077056]
ALIASES = [62.97, 182.6, 365.25, 54.0]
df = pd.concat([pd.read_parquet(f) for f in glob.glob("data/dr4_epoch/*.parquet")], ignore_index=True)
w = pd.read_csv("data/targets_wd50.csv"); w = w.set_index("source_id")
rng = np.random.default_rng(5)
out = {}


def fit_fixed(T, sig, P_d, e, tp):
    X = np.column_stack([core.design5(T), core.orbit_cols(T, P_d / 365.25, e, tp)])
    x, r, chi = core.wls(X, T.w.values, sig)
    return x, chi


for s in LEADS:
    T = core.transits(df, s); R = core.analyse(T, n=3000)
    res = {"n_transits": len(T), "P_d": R["P_d"], "a0_mas": R["a0_mas"], "dchi2": R["dchi2"], "uwe_5p": R["uwe"]}
    # 1) top-5 distinct peaks
    P, chi = R["periodogram"]; d = chi[0] if False else None
    best = R["chi2_5p"] - chi
    order = np.argsort(best)[::-1]; peaks = []
    for i in order:
        if all(abs(np.log(P[i] / p)) > 0.03 for p, _ in peaks):
            peaks.append((float(P[i]), float(best[i])))
        if len(peaks) == 5: break
    res["top_peaks"] = peaks
    P0 = R["P_d"]
    combos = {}
    for a in ALIASES:
        for k in (1, -1):
            f = 1 / P0 + k / a
            if f > 0: combos[f"1/P {'+' if k>0 else '-'} 1/{a}"] = 1 / f
    res["alias_combinations_d"] = {k: round(v, 2) for k, v in combos.items()}
    res["near_alias"] = [k for k, v in combos.items() if any(abs(v - a) / a < 0.03 for a in ALIASES)] + \
                        [a for a in ALIASES if abs(P0 - a) / a < 0.03]
    # 2) grid posterior around the peak with errors inflated by the post-orbit scatter
    sig0 = T.e.values
    best_fit = None; bestchi = np.inf
    Pg = P0 * np.linspace(0.97, 1.03, 121); eg = np.linspace(0, 0.8, 9); tpg = np.linspace(0, 1, 24, endpoint=False)
    for Pd in Pg[::8]:
        for e in eg:
            for ph in tpg:
                x, c = fit_fixed(T, sig0, Pd, e, ph * Pd / 365.25)
                if c < bestchi: bestchi, best_fit = c, (Pd, e, ph)
    uwe_orb = np.sqrt(bestchi / (len(T) - 12)); sig = sig0 * max(uwe_orb, 1)
    res["uwe_after_orbit"] = uwe_orb
    grid = []
    for Pd in Pg:
        for e in eg:
            for ph in tpg:
                x, c = fit_fixed(T, sig, Pd, e, ph * Pd / 365.25)
                grid.append((Pd, e, core.thiele_innes_to_a0(*x[5:9]), c))
    g = np.array(grid); wt = np.exp(-(g[:, 3] - g[:, 3].min()) / 2); wt /= wt.sum()
    def q(col):
        o = np.argsort(g[:, col]); cw = np.cumsum(wt[o]); v = g[o, col]
        return [float(v[np.searchsorted(cw, p)]) for p in (0.16, 0.5, 0.84)]
    res["posterior"] = {"P_d": q(0), "e": q(1), "a0_mas": q(2)}
    _, c5 = core.wls(core.design5(T), T.w.values, sig)[1:], core.wls(core.design5(T), T.w.values, sig)[2]
    res["dchi2_inflated_errors"] = float(c5 - g[:, 3].min())
    # 4) splits at the best orbit (P, e, tp fixed): scan direction and time halves
    Pd, e, ph = best_fit; tp = ph * Pd / 365.25
    th = np.mod(T.th.values, 2 * np.pi)
    splits = {"scan_dir_A": th < np.pi, "scan_dir_B": th >= np.pi,
              "time_half_1": T.t.values < np.median(T.t.values), "time_half_2": T.t.values >= np.median(T.t.values)}
    sp = {}
    for k, m in splits.items():
        Ts = T[m].reset_index(drop=True)
        if len(Ts) < 25: sp[k] = None; continue
        x, c = fit_fixed(Ts, sig[m], Pd, e, tp)
        _, _, cc5 = core.wls(core.design5(Ts), Ts.w.values, sig[m])
        sp[k] = {"n": int(m.sum()), "a0_mas": float(core.thiele_innes_to_a0(*x[5:9])), "dchi2": float(cc5 - c), "BGAF": [float(v) for v in x[5:9]]}
    res["splits"] = sp
    # 3) injection-recovery of the best orbit into 50 noise realisations at this cadence
    x, _ = fit_fixed(T, sig, Pd, e, tp)
    model_orbit = core.orbit_cols(T, Pd / 365.25, e, tp) @ x[5:9]; base = core.design5(T) @ x[:5]
    rec = []
    for k in range(50):
        Tn = T.copy(); Tn["w"] = base + model_orbit + rng.normal(0, sig)
        Rn = core.analyse(Tn, n=2000)
        rec.append((Rn["P_d"], Rn["dchi2"] / max(Rn["uwe"], 1) ** 2))
    rec = np.array(rec)
    res["injection"] = {"recovered_same_P_frac": float(np.mean(np.abs(rec[:, 0] - Pd) / Pd < 0.05)),
                        "median_scaled_dchi2": float(np.median(rec[:, 1])), "detected_frac_scaled35": float(np.mean(rec[:, 1] >= 35))}
    res["host"] = {k: float(w.loc[s, k]) for k in ["ra", "dec", "parallax", "phot_g_mean_mag", "bp_rp", "ruwe"]}
    out[str(s)] = res
    print(s, json.dumps(res, indent=1, default=float)[:3000], flush=True)
json.dump(out, open("results/leads_vetting.json", "w"), indent=1, default=float)
