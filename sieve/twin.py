"""Twin test: a white dwarf in a wide binary shares Gaia scans with its partner star, which sits a few
arcseconds to arcminutes away and is observed within seconds in the same field-of-view transit.
Attitude and calibration errors at that moment hit both stars nearly equally. A real orbit moves
only the white dwarf; a systematic moves both. We match transits in time and ask whether the
partner's single-star residuals follow the white dwarf's best orbit."""
import numpy as np
from . import core


def match(Ta, Tb, tol_days=0.01):
    """Pairs of transits of A and B taken within tol_days (same FoV crossing)."""
    ib = np.searchsorted(Tb.t.values, Ta.t.values)
    pairs = []
    for ia, j in enumerate(ib):
        for k in (j - 1, j):
            if 0 <= k < len(Tb) and abs(Tb.t.values[k] - Ta.t.values[ia]) * 365.25 < tol_days:
                pairs.append((ia, k)); break
    return np.array(pairs, int).reshape(-1, 2)


def twin_test(Ta, Tb, res_a):
    """res_a: output of core.analyse for the white dwarf. Returns the fraction of A's orbit signal that
    B's residuals reproduce (near 0 = A alone moves = good; near 1 = shared systematic = kill)."""
    pr = match(Ta, Tb)
    if len(pr) < 15:
        return dict(n_shared=len(pr), shared_fraction=np.nan, corr=np.nan)
    A = Ta.iloc[pr[:, 0]].reset_index(drop=True); B = Tb.iloc[pr[:, 1]].reset_index(drop=True)
    _, ra, _ = core.wls(core.design5(Ta), Ta.w.values, Ta.e.values)
    _, rb, _ = core.wls(core.design5(Tb), Tb.w.values, Tb.e.values)
    ra, rb = ra[pr[:, 0]], rb[pr[:, 1]]
    # orbit template from A's best solution, evaluated at A's shared transits
    P, e = res_a["P_d"] / 365.25, res_a["e"]
    best = None
    for tp in np.linspace(0, P, 24, endpoint=False):
        Ao = np.column_stack([core.design5(A), core.orbit_cols(A, P, e, tp)])
        x, _, chi = core.wls(Ao, A.w.values, A.e.values)
        if best is None or chi < best[0]:
            best = (chi, tp, x)
    tmpl = core.orbit_cols(A, P, e, best[1]) @ best[2][5:9]
    # least-squares amplitude of the same template in B's residuals (same scan angles, same times)
    w = 1 / B.e.values ** 2
    kb = np.sum(w * tmpl * rb) / np.sum(w * tmpl * tmpl)
    kerr = 1 / np.sqrt(np.sum(w * tmpl * tmpl))
    return dict(n_shared=len(pr), shared_fraction=float(kb), shared_fraction_err=float(kerr),
                corr=float(np.corrcoef(ra, rb)[0, 1]))
