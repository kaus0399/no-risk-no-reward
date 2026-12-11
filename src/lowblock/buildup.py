"""Build-up curves (Appendix C): what the model reads in the seconds before each option is played.

For every played FILTERED decision, the control frames of the same attack in the window_s before its strike are aligned at
the decision and binned by bin_s: the moment's chance of losing the ball within 5 s (V_lose) and of a clean break within 5 s
(V_break, left out on frames where a break was already on). An instance's value in a bin is the mean over its frames there; a
curve point is the mean over the instances of one option, with an interval that resamples whole matches within season.
"""
import numpy as np
import pandas as pd

from lowblock.analysis import bootstrap as B
from lowblock.config import BUILDUP, OPTIONS

KEY = ["group", "attempt_id"]
ATTACK = ["season", "sb_match_id", "period", "team_id", "possession"]
EPS = 1e-9                                                 # keeps a frame exactly on a bin edge in the later bin


def bins(cfg=BUILDUP):
    """All bins (the first may be partial) and the full ones; bin b covers [b x bin_s, (b + 1) x bin_s) before the decision."""
    return range(-int(np.ceil(cfg.window_s / cfg.bin_s)), 0), range(-int(cfg.window_s // cfg.bin_s), 0)


def instances(F, C, cfg=BUILDUP):
    """F: the played FILTERED decisions (group, attempt_id, the attack's keys, t_dec, k); C: control frames (the attack's keys,
    tau, already, p_turn, p_break). One row per decision and bin with a control frame: vl, vb (the bin's means)."""
    M = F[KEY + ATTACK + ["t_dec", "k"]].merge(C[ATTACK + ["tau", "already", "p_turn", "p_break"]], on=ATTACK, how="inner")
    M["r"] = M.tau - M.t_dec
    M = M[(M.r >= -cfg.window_s) & (M.r < 0)].copy()
    M["bin"] = np.floor(M.r / cfg.bin_s + EPS).astype(int)
    M["vb"] = np.where(M.already.astype(bool), np.nan, M.p_break)
    return M.groupby(KEY + ["sb_match_id", "season", "k", "bin"]).agg(vl=("p_turn", "mean"), vb=("vb", "mean")).reset_index()


def _point(mc, W, v, m, nd=2):
    if not m.any():
        return np.nan, [np.nan, np.nan]
    pt, bs = B.mean(mc, W, v, m)
    lo, hi = B.interval(bs)
    return round(float(pt), nd), [round(lo, nd), round(hi, nd)]


def curves(I, F, cfg=BUILDUP):
    """Per option and bin: instances, V_lose and V_break per 100 with their 95% intervals (F's matches resampled)."""
    um = np.unique(F.sb_match_id.to_numpy())
    _, W = B.match_weights(F.sb_match_id, F.season)
    mc = np.searchsorted(um, I.sb_match_id.to_numpy())
    every, full = bins(cfg)
    vl, vb, k, b_ = I.vl.to_numpy(float), I.vb.to_numpy(float), I.k.to_numpy(), I.bin.to_numpy()
    rows = []
    for j, o in enumerate(OPTIONS):
        for b in every:
            m = (k == j) & (b_ == b)
            mb = m & np.isfinite(vb)
            a, c = _point(mc, W, vl, m), _point(mc, W, vb, mb)
            rows.append({"option": o, "bin start s": round(cfg.bin_s * b, 1), "full bin": b in full, "instances": int(m.sum()), "instances (break defined)": int(mb.sum()),
                         "V_lose per 100": a[0], "lose_lo": a[1][0], "lose_hi": a[1][1], "V_break per 100": c[0], "brk_lo": c[1][0], "brk_hi": c[1][1]})
    return pd.DataFrame(rows)
