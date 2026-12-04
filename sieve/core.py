"""Wobble Sieve core: fit Gaia DR4 epoch astrometry (along-scan, one row per field-of-view transit
holding per-CCD arrays) with a single-star model, then search for an orbit with a linear
Thiele-Innes periodogram, and run false-alarm tests.

Conventions follow ESA's gaiasupdate (Sahlmann, ESA 2026): along-scan offset
w = da* sin(theta) + dd cos(theta) + parallax * PF + mua* t sin(theta) + mud t cos(theta),
t in Julian years from J2017.5 (TCB), theta = scan position angle.
"""
import numpy as np, pandas as pd

TCB0_JYEAR = 2010.0 + (0.0 - 0.0)  # replaced below with exact value
try:
    from astropy.time import Time
    TCB0_JYEAR = Time('2010-01-01T00:00:00', format='isot', scale='tcb').jyear
except Exception:
    TCB0_JYEAR = 2009.9993155373032
REF = 2017.5
NS_YR = 1e-9 / (365.25 * 86400)

ALIASES_D = {"Gaia spin-axis precession": 62.97, "half year": 182.63, "one year": 365.25,
             "~54-day feature seen in DR4 pre-release data (arXiv:2611.08282)": 54.0}


def _col(df, *names):
    for n in names:
        if n in df.columns:
            return n
    raise KeyError(names)


def transits(df: pd.DataFrame, source) -> pd.DataFrame:
    """One row per FoV transit: inverse-variance mean of the CCD measurements used by AGIS."""
    sid = _col(df, "sourceId", "source_id")
    d = df[df[sid] == source]
    c = {k: _col(d, *v) for k, v in dict(
        t=("obsTimeTcb", "obs_time_tcb"), bc=("obsTimeBaryCorr", "obs_time_bary_corr"),
        w=("centroidPosAl", "centroid_pos_al"), e=("centroidPosErrorAl", "centroid_pos_error_al"),
        th=("scanPosAngle", "scan_pos_angle"), pf=("parallaxFactorAl", "parallax_factor_al"),
        ok=("usedByAgisAl", "used_by_agis_al")).items()}
    rows = []
    for _, r in d.iterrows():
        w = np.asarray(r[c["w"]], float); e = np.asarray(r[c["e"]], float)
        th = np.atleast_1d(np.asarray(r[c["th"]], float)); t = np.asarray(r[c["t"]], float)
        ok = np.asarray(r[c["ok"]], bool) & np.isfinite(w) & np.isfinite(e) & (e > 0)
        if ok.sum() == 0:
            continue
        iw = 1 / e[ok] ** 2
        th_ = th[ok] if th.size == w.size else np.full(ok.sum(), th[0])
        rows.append(dict(
            t=TCB0_JYEAR + (np.average(t[ok], weights=iw) + float(r[c["bc"]])) * NS_YR - REF,
            w=np.average(w[ok], weights=iw), e=1 / np.sqrt(iw.sum()),
            th=np.radians(np.average(th_, weights=iw)), pf=float(r[c["pf"]]), n=int(ok.sum()),
            ccd_scatter=float(np.std(w[ok])) if ok.sum() > 2 else np.nan))
    return pd.DataFrame(rows).sort_values("t").reset_index(drop=True)


def design5(T):
    s, c = np.sin(T.th), np.cos(T.th)
    return np.column_stack([s, c, T.pf, s * T.t, c * T.t])


def wls(A, y, sig):
    Aw, yw = A / sig[:, None], y / sig
    x, *_ = np.linalg.lstsq(Aw, yw, rcond=None)
    r = y - A @ x
    return x, r, float(((r / sig) ** 2).sum())


def ecc_anomaly(M, e):
    E = M.copy()
    for _ in range(40):
        E = E - (E - e * np.sin(E) - M) / (1 - e * np.cos(E))
    return E


def orbit_cols(T, P_yr, e, tp):
    M = 2 * np.pi * (T.t - tp) / P_yr
    E = ecc_anomaly(np.mod(M, 2 * np.pi), e)
    X, Y = np.cos(E) - e, np.sqrt(1 - e * e) * np.sin(E)
    s, c = np.sin(T.th), np.cos(T.th)
    return np.column_stack([X * s, Y * s, X * c, Y * c])  # coefficients of B, G, A, F


def thiele_innes_to_a0(B, G, A, F):
    u = (A * A + B * B + F * F + G * G) / 2
    v = A * G - B * F
    return np.sqrt(u + np.sqrt(max(u * u - v * v, 0)))  # semi-major axis of photocentre orbit, mas


def periodogram(T, sig, pmin_d=20, pmax_d=4000, n=2500, eccs=(0.0, 0.3, 0.6), nphase=10, chunk=400):
    """Best chi2 over (P, e, T_periastron) with the orbit's 4 Thiele-Innes constants and the 5 single-star
    parameters fitted linearly at each grid point (batched weighted normal equations)."""
    A5 = design5(T) / sig[:, None]
    y = T.w.values / sig
    yy = y @ y
    Ps = np.exp(np.linspace(np.log(pmin_d), np.log(pmax_d), n)) / 365.25
    best = np.full(n, np.inf); arg = [None] * n
    s, c = np.sin(T.th.values), np.cos(T.th.values)
    t = T.t.values
    for e in eccs:
        phases = [0.0] if e == 0 else np.linspace(0, 1, nphase, endpoint=False)
        for ph in phases:
            for i0 in range(0, n, chunk):
                P = Ps[i0:i0 + chunk][:, None]
                M = np.mod(2 * np.pi * (t[None, :] / P - ph), 2 * np.pi)
                E = ecc_anomaly(M, e)
                X, Y = np.cos(E) - e, np.sqrt(1 - e * e) * np.sin(E)
                Ao = np.stack([X * s, Y * s, X * c, Y * c], -1) / sig[None, :, None]
                A = np.concatenate([np.broadcast_to(A5, Ao.shape[:2] + (5,)), Ao], -1)
                N = np.einsum("kni,knj->kij", A, A)
                b = np.einsum("kni,n->ki", A, y)
                try:
                    x = np.linalg.solve(N, b[..., None])[..., 0]
                except np.linalg.LinAlgError:
                    x = np.stack([np.linalg.lstsq(N[k], b[k], rcond=None)[0] for k in range(len(N))])
                chi = yy - np.einsum("ki,ki->k", x, b)
                for j in np.where(chi < best[i0:i0 + chunk])[0]:
                    best[i0 + j] = chi[j]; arg[i0 + j] = (e, ph * Ps[i0 + j], x[j])
    return Ps * 365.25, best, arg


def periodogram_short(T, sig, pmin_d=1.5, pmax_d=20.0, oversample=5):
    """Short-period search (added 4 Dec 2026): circular orbits only, grid uniform in frequency
    (spacing 1/(oversample*baseline)), so 1.5-20 d is covered without gaps. Same linear model as periodogram()."""
    t = T.t.values
    base = (t.max() - t.min()) * 365.25
    f = np.arange(1 / pmax_d, 1 / pmin_d, 1 / (oversample * base))
    Ps = (1 / f)[::-1]
    A5 = design5(T) / sig[:, None]
    y = T.w.values / sig
    yy = y @ y
    s, c = np.sin(T.th.values), np.cos(T.th.values)
    best = np.full(len(Ps), np.inf); arg = [None] * len(Ps)
    for i0 in range(0, len(Ps), 400):
        P = (Ps[i0:i0 + 400] / 365.25)[:, None]
        M = np.mod(2 * np.pi * t[None, :] / P, 2 * np.pi)
        X, Y = np.cos(M), np.sin(M)
        Ao = np.stack([X * s, Y * s, X * c, Y * c], -1) / sig[None, :, None]
        A = np.concatenate([np.broadcast_to(A5, Ao.shape[:2] + (5,)), Ao], -1)
        N = np.einsum("kni,knj->kij", A, A); b = np.einsum("kni,n->ki", A, y)
        x = np.linalg.solve(N, b[..., None])[..., 0]
        chi = yy - np.einsum("ki,ki->k", x, b)
        best[i0:i0 + 400] = chi
        for j in range(len(chi)):
            arg[i0 + j] = (0.0, 0.0, x[j])
    return Ps, best, arg


def poly_motion_chi2(T, sig):
    """Competing non-orbital explanations (added 4 Dec 2026): constant acceleration and acceleration + jerk.
    Returns chi2 for 5-parameter, acceleration (7) and jerk (9) models plus the fitted acceleration (mas/yr^2)."""
    s, c, t = np.sin(T.th.values), np.cos(T.th.values), T.t.values
    X5 = design5(T)
    Xa = np.column_stack([X5, s * t ** 2 / 2, c * t ** 2 / 2])
    Xj = np.column_stack([Xa, s * t ** 3 / 6, c * t ** 3 / 6])
    _, _, c5 = wls(X5, T.w.values, sig)
    xa, _, ca = wls(Xa, T.w.values, sig)
    _, _, cj = wls(Xj, T.w.values, sig)
    return c5, ca, cj, xa[5:7]


def scan_harmonic_chi2(T, sig, r5):
    """How much of the single-star residual is explained by a function of scan angle alone
    (signature of a marginally resolved pair or a scan-angle systematic, not of orbital motion)."""
    th = T.th.values
    H = np.column_stack([np.cos(k * th) for k in (1, 2, 3)] + [np.sin(k * th) for k in (1, 2, 3)])
    _, _, chi = wls(H, r5, sig)
    return chi


def analyse(T, jitter=0.0, pmin_d=20, pmax_d=4000, n=2500, short_pmin_d=None):
    sig = np.sqrt(T.e.values ** 2 + jitter ** 2)
    x5, r5, chi5 = wls(design5(T), T.w.values, sig)
    dof5 = len(T) - 5
    uwe = np.sqrt(chi5 / dof5)
    P, chi, arg = periodogram(T, sig, pmin_d, pmax_d, n)
    if short_pmin_d:  # optional short-period extension (circular), merged into one periodogram
        Ps, chis, args = periodogram_short(T, sig, short_pmin_d, pmin_d)
        P = np.concatenate([Ps, P]); chi = np.concatenate([chis, chi]); arg = list(args) + list(arg)
    k = int(np.argmin(chi)); e, tp, x = arg[k]
    a0 = thiele_innes_to_a0(x[5], x[6], x[7], x[8])
    dchi = chi5 - chi[k]
    # robustness: 2nd-best independent peak (outside +-20% of best period)
    far = np.abs(np.log(P / P[k])) > np.log(1.2)
    dchi2nd = chi5 - chi[far].min() if far.any() else 0.0
    alias = [name for name, p in ALIASES_D.items() if abs(P[k] / p - 1) < 0.03 or abs(P[k] / (p / 2) - 1) < 0.03]
    harm = chi5 - scan_harmonic_chi2(T, sig, r5)
    # split test: fit the best orbit (P, e, tp fixed) to each half of the time series
    half = []
    tmed = np.median(T.t)
    for m in (T.t < tmed, T.t >= tmed):
        Th = T[m.values]
        Ao = np.column_stack([design5(Th), orbit_cols(Th, P[k] / 365.25, e, tp)])
        xh, _, _ = wls(Ao, Th.w.values, sig[m.values])
        half.append(thiele_innes_to_a0(*xh[5:9]))
    _, chia, chij, g = poly_motion_chi2(T, sig)
    return dict(n_transits=len(T), parallax=x5[2], pmra=x5[3], pmdec=x5[4], uwe=uwe, chi2_5p=chi5,
                dchi2_accel=chi5 - chia, dchi2_jerk=chi5 - chij, accel_ra=g[0], accel_dec=g[1],
                baseline_d=(T.t.max() - T.t.min()) * 365.25,
                P_d=P[k], e=e, a0_mas=a0, dchi2=dchi, dchi2_second_peak=dchi2nd, alias=";".join(alias),
                dchi2_scan_harmonics=harm, a0_half1=half[0], a0_half2=half[1],
                periodogram=(P, chi5 - chi))


def companion_mass_msun(a0_mas, parallax_mas, P_d, m_host_msun, iters=30):
    """Dark-companion mass from the photocentre orbit (companion assumed to give no light)."""
    a_au = a0_mas / parallax_mas
    P_yr = P_d / 365.25
    m2 = 0.001
    for _ in range(iters):  # a1 = a_tot * m2/(m1+m2), a_tot^3 = (m1+m2) P^2
        atot = ((m_host_msun + m2) * P_yr ** 2) ** (1 / 3)
        m2 = a_au / atot * (m_host_msun + m2)
    return m2
