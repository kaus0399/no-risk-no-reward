"""Section 4.1.4: forcing the play against keeping the ball, by situation.

Rows are compact, FILTERED decisions whose block state at the strike can be read (seam gap, line spacing and shift lag all
exist). They fall into six groups: the tercile of V, the moment's clean-break chance, times the state of the block.
- V's tercile cuts for a season come from the other four seasons' rows.
- The block is set when none of seam gap, line spacing and shift lag is above its cut, and pulled out otherwise. Each cut is
  the `patience.block_cut_percentile` percentile of the measure over the other four seasons' compact decisions that have it.
FORCE plays an option that forces (pocket, carry, in behind, low or lofted cross), KEEP one that keeps the ball (recycle,
switch, round the outside, lay-off). The outcome is the realised possession net xG: our xG from the decision to the end of
the possession (+1 s), minus the opponent's xG in the 20 s after it ends. Per group: FORCE minus KEEP per 100 decisions,
with whole-match intervals, and a like-for-like version that compares the two at the same clean-break chance.
"""
import numpy as np
import pandas as pd

from lowblock.analysis import bootstrap as B
from lowblock.config import ANALYSIS, DEFAULT, FORCE, KEEP

MEASURES = ("seam0", "spacing0", "lag0")          # seam gap, line spacing, shift lag at the strike (m)
V_GROUPS = ("clean break unlikely", "clean break middling", "clean break likely")
BLOCKS = ("set block", "pulled-out block")


def group_name(g):
    return f"{V_GROUPS[g // 2]}, {BLOCKS[g % 2]}"


def block_state(X, sample, cfg=DEFAULT):
    """state [n]: -1 not readable, 0 set, 1 pulled out; and the cut of each measure for each held-out season."""
    sea = X.season.astype(str).to_numpy()
    cuts = np.full((len(X), len(MEASURES)), np.nan)
    rows = []
    for s in cfg.seasons.all:
        r = {"held-out season": s}
        for j, c in enumerate(MEASURES):
            v = X[c].to_numpy(float)
            r[c] = float(np.percentile(v[sample & (sea != s) & np.isfinite(v)], cfg.patience.block_cut_percentile))
            cuts[sea == s, j] = r[c]
        rows.append(r)
    M = X[list(MEASURES)].to_numpy(float)
    readable = np.isfinite(M).all(1)
    with np.errstate(invalid="ignore"):
        pulled = (M > cuts).any(1)
    return np.where(readable, pulled.astype(int), -1), pd.DataFrame(rows)


def groups(X, v, cfg=DEFAULT):
    """group [n] in 0..5 (2 x V tercile + block state; -1 = not in the rows), and the cuts per held-out season."""
    sample = X.compact.to_numpy(bool)
    state, cuts = block_state(X, sample, cfg)
    rows = sample & X.filtered.to_numpy(bool) & (state >= 0)
    sea = X.season.astype(str).to_numpy()
    vt = np.full(len(X), -1)
    vc = []
    for s in cfg.seasons.all:
        c1, c2 = np.percentile(v[rows & (sea != s)], ANALYSIS.v_terciles)
        te = rows & (sea == s)
        vt[te] = (v[te] > c1).astype(int) + (v[te] > c2).astype(int)
        vc.append({"held-out season": s, "V tercile cut 1 per 100": 100 * c1, "V tercile cut 2 per 100": 100 * c2})
    return np.where(rows, 2 * vt + state, -1), cuts.merge(pd.DataFrame(vc), on="held-out season")


def reading(lo, hi):
    return "force" if lo > 0 else ("keep" if hi < 0 else "no difference")


def force_v_keep(mc, W, y, mf, mk):
    """Mean of y x 100 on FORCE rows and on KEEP rows, their difference, and whole-match intervals of all three."""
    pf, bf = B.mean(mc, W, y, mf)
    pk, bk = B.mean(mc, W, y, mk)
    return {"force": pf, "force_ci": B.interval(bf), "keep": pk, "keep_ci": B.interval(bk), "diff": pf - pk, "diff_ci": B.interval(bf - bk)}


def like_for_like(mc, W, y, v, mf, mk, bins=None):
    """FORCE minus KEEP at the same clean-break chance: cut v into equal-count bins over the group's rows and take the sum over
    bins of w_b (mean FORCE_b - mean KEEP_b), w_b = the bin's share of the FORCE rows. A bin without both sides is dropped and
    the weights renormalised. Returns the difference x 100, its interval (weights recomputed in each resample) and the share of
    FORCE rows in dropped bins."""
    bins = bins or DEFAULT.patience.balance_bins
    m = mf | mk
    edges = np.quantile(v[m], np.linspace(0, 1, bins + 1)[1:-1])
    b = np.searchsorted(edges, v, side="right")
    nm = W.shape[1]
    A = np.zeros((4, nm, bins))                       # per match and bin: FORCE sum, FORCE rows, KEEP sum, KEEP rows
    for i in range(bins):
        for j, mm in enumerate((mf & (b == i), mk & (b == i))):
            A[2 * j, :, i] = np.bincount(mc[mm], y[mm], nm)
            A[2 * j + 1, :, i] = np.bincount(mc[mm], None, nm)

    def estimate(fy, fn, ky, kn):
        ok = (fn > 0) & (kn > 0)
        w = np.where(ok, fn, 0.0)
        w = w / w.sum(-1, keepdims=True)
        d = np.where(ok, fy / np.where(fn > 0, fn, 1) - ky / np.where(kn > 0, kn, 1), 0.0)
        return 100 * (w * d).sum(-1), 1 - np.where(ok, fn, 0).sum(-1) / fn.sum(-1)
    point, dropped = estimate(*(A[i].sum(0) for i in range(4)))
    resamples, _ = estimate(*(W @ A[i] for i in range(4)))
    return float(point), B.interval(resamples), float(dropped)


def forcing_by_group(X, v, y, mc, W, cfg=DEFAULT):
    """The Section 4.1.4 table: one row per group. X needs season, filtered, compact, the three block measures and k (the option
    played); v is V's clean-break chance, y the outcome; mc, W the whole-match resamples of X's rows."""
    group, cuts = groups(X, v, cfg)
    k = X.k.to_numpy(int)
    force, keep = np.isin(k, FORCE), np.isin(k, KEEP)
    out = []
    for g in range(2 * len(V_GROUPS)):
        mf, mk = (group == g) & force, (group == g) & keep
        r = force_v_keep(mc, W, y, mf, mk)
        lp, lci, drop = like_for_like(mc, W, y, v, mf, mk, cfg.patience.balance_bins)
        out.append({"group": group_name(g), "FORCE rows": int(mf.sum()), "KEEP rows": int(mk.sum()), "FORCE matches": int(np.unique(mc[mf]).size),
                    "KEEP matches": int(np.unique(mc[mk]).size), "mean V per 100: FORCE": float(100 * v[mf].mean()), "mean V per 100: KEEP": float(100 * v[mk].mean()),
                    "per 100: FORCE": r["force"], "FORCE 95%": r["force_ci"], "per 100: KEEP": r["keep"], "KEEP 95%": r["keep_ci"],
                    "FORCE minus KEEP": r["diff"], "95%": r["diff_ci"], "reading": reading(*r["diff_ci"]),
                    "like for like: FORCE minus KEEP": lp, "like for like: 95%": lci, "like for like: reading": reading(*lci), "like for like: FORCE rows in dropped bins %": 100 * drop})
    return pd.DataFrame(out), cuts
