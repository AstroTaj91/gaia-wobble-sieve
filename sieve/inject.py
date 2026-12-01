"""Injection-recovery on real Gaia DR4-style cadence (ESA gaiasupdate test sources): how big a planet
around a 0.6 solar-mass white dwarf the sieve can find, and how often pure noise fools it."""
import sys, json, numpy as np, pandas as pd
from . import core
G = 4 * np.pi ** 2  # au^3 / (Msun yr^2)
MJ = 9.546e-4


def photocentre_offsets(T, m_host, m_comp, a_au, plx, e, inc, Om, om, tp):
    P = np.sqrt(a_au ** 3 / (m_host + m_comp))
    a1_mas = a_au * m_comp / (m_host + m_comp) * plx
    A = a1_mas * (np.cos(om) * np.cos(Om) - np.sin(om) * np.sin(Om) * np.cos(inc))
    B = a1_mas * (np.cos(om) * np.sin(Om) + np.sin(om) * np.cos(Om) * np.cos(inc))
    F = -a1_mas * (np.sin(om) * np.cos(Om) + np.cos(om) * np.sin(Om) * np.cos(inc))
    Gc = -a1_mas * (np.sin(om) * np.sin(Om) - np.cos(om) * np.cos(Om) * np.cos(inc))
    cols = core.orbit_cols(T, P, e, tp)
    return cols @ np.array([B, Gc, A, F]), P * 365.25, a1_mas


def mock(T0, plx, pm=(100.0, -100.0), noise_scale=1.0, rng=None):
    T = T0.copy()
    x = np.array([0.0, 0.0, plx, pm[0], pm[1]])
    T["w"] = core.design5(T) @ x + rng.normal(0, T.e.values * noise_scale)
    return T


def run(template, plx=25.0, m_host=0.6, trials=4, null_trials=40, n=1200, seed=1):
    rng = np.random.default_rng(seed)
    _, r, chi = core.wls(core.design5(template), template.w.values, template.e.values)
    scale = np.sqrt(chi / (len(template) - 5))  # match the real source's scatter
    nulls = []
    for k in range(null_trials):
        T = mock(template, plx, noise_scale=scale, rng=rng)
        T["e"] = T.e * scale
        nulls.append(core.analyse(T, n=n)["dchi2"])
    thr = float(np.quantile(nulls, 0.99) * 1.25)
    out = []
    for mj in (0.5, 1, 2, 5, 13, 30):
        for a in (0.3, 0.7, 1.5, 3.0, 5.0):
            hit = 0; perr = []
            for k in range(trials):
                T = mock(template, plx, noise_scale=scale, rng=rng); T["e"] = T.e * scale
                e = rng.uniform(0, 0.5); inc = np.arccos(rng.uniform(-1, 1)); Om, om = rng.uniform(0, 2 * np.pi, 2)
                Pd = np.sqrt(a ** 3 / (m_host + mj * MJ)) * 365.25
                sig, P_true, a1 = photocentre_offsets(T, m_host, mj * MJ, a, plx, e, inc, Om, om, rng.uniform(0, Pd / 365.25))
                T["w"] = T.w + sig
                R = core.analyse(T, n=n)
                ok = R["dchi2"] > thr
                good_p = abs(R["P_d"] / P_true - 1) < 0.1 if P_true < 2000 else R["P_d"] > 1000
                hit += ok and good_p
                if ok: perr.append(R["P_d"] / P_true)
            out.append(dict(mass_mj=mj, a_au=a, P_d=round(Pd), a1_mas=round(a * mj * MJ / (m_host + mj * MJ) * plx, 3),
                            recovered=hit / trials))
            print(out[-1], flush=True)
    return dict(threshold_dchi2=thr, null_dchi2=sorted(map(float, nulls)), noise_scale=float(scale), grid=out)


if __name__ == "__main__":
    src, plx, tag = int(sys.argv[1]), float(sys.argv[2]), sys.argv[3]
    D = "/home/claude/gaia/ext/gaia-supdate/tests/test_data/heaviside_weighting/"
    df = pd.read_parquet(D + "epoch_astrometry.parquet")
    T = core.transits(df, src)
    res = run(T, plx=plx)
    json.dump(res, open(f"results/injection_{tag}.json", "w"), indent=1)
