"""Release timing (Section 4.1.3): was the ball released at its best moment, or after a better one had passed?

For each FILTERED decision that played a pocket pass, a carry or a ball in behind, its history is the earlier decisions of
the same possession within `release_window_s`. The option is released at its peak when its clean-break chance (Q_break of
that option) at the decision is at least as high as at any decision of the history, and after its peak otherwise. Clean
breaks per 100 are compared between the two, with whole-match intervals.
"""
import numpy as np
import pandas as pd

from lowblock.analysis import bootstrap as B
from lowblock.config import ANALYSIS, OPTIONS
from lowblock.prices import q

POSSESSION = ["season", "sb_match_id", "period", "team_id", "possession"]
RELEASED = tuple(OPTIONS.index(o) for o in ("pocket", "carry", "in behind"))


def peaks(X):
    """Per decision (X's order): the number of history decisions, the highest earlier clean-break chance of the option played,
    and its chance at the decision itself."""
    o = X.sort_values(POSSESSION + ["t_dec", "attempt_id"]).index.to_numpy()
    s = X.loc[o]
    n = len(s)
    t, k = s.t_dec.to_numpy(float), s.k.to_numpy(int)
    poss = s[POSSESSION].astype(str).agg("|".join, axis=1).to_numpy()
    pb = q(s, "pb")
    own = pb[np.arange(n), k]
    best, count = np.full(n, -np.inf), np.zeros(n, int)
    idx = np.arange(n)
    lag = 1
    while True:                                        # step back one decision at a time while any history is still in reach
        p = np.clip(idx - lag, 0, n - 1)
        reach = (idx - lag >= 0) & (poss[p] == poss) & (t - t[p] <= ANALYSIS.release_window_s)
        if not reach.any():
            break
        v = pb[p, k]
        ok = reach & (t[p] < t) & np.isfinite(v)
        best, count = np.where(ok, np.maximum(best, v), best), count + ok
        lag += 1
    back = np.empty(n, int)
    back[o] = np.arange(n)
    return count[back], np.where(count > 0, best, np.nan)[back], own[back]


def by_option(X, mc, W, sample):
    """Clean breaks per 100 when the option was released at its peak and after it, their difference, per option played (and
    the three together), on the sample's FILTERED decisions that played one of them."""
    count, best, own = peaks(X)
    k, brk = X.k.to_numpy(int), X.brk.to_numpy(float)
    played = X.filtered.to_numpy(bool) & np.isin(k, RELEASED) & np.asarray(sample, bool)
    hist = played & (count >= 1)
    at, after = hist & (own >= best), hist & (own < best)
    rows = []
    for name, m in [(OPTIONS[a], k == a) for a in RELEASED] + [("the three together", np.isin(k, RELEASED))]:
        pa, ba = B.mean(mc, W, brk, m & at)
        pf, bf = B.mean(mc, W, brk, m & after)
        rows.append({"option": name, "played": int((m & played).sum()), "with a history": int((m & hist).sum()), "released at the peak": int((m & at).sum()),
                     "released after the peak": int((m & after).sum()), "clean breaks per 100: at the peak": pa, "at the peak 95%": B.interval(ba),
                     "clean breaks per 100: after the peak": pf, "after the peak 95%": B.interval(bf), "difference (at minus after)": pa - pf, "difference 95%": B.interval(ba - bf)})
    return pd.DataFrame(rows)
