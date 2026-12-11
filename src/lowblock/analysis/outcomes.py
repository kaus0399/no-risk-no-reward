"""What a clean break is worth (Section 3.1): attack xG and goals per 100 FILTERED decisions followed by a clean break within
5 s, against those not followed by one, with whole-match intervals.

A decision's attack xG is its label (one minus the product of one minus each shot's xG over the rest of the possession);
its goals come from the same shots: our shots from the decision to the possession's end plus `possession_tail_s`.
"""
import numpy as np

from lowblock.analysis import bootstrap as B
from lowblock.config import ANALYSIS, DEFAULT

PERIOD = ["season", "sb_match_id", "period", "team_id"]


def goals_after(X, shots, cfg=DEFAULT):
    """Per decision (X's order): 1 if one of our shots from the decision to the possession's end (+ the tail) was a goal, and
    the attack xG those shots give (to check against the label)."""
    J = X[PERIOD + ["t_dec", "t_end"]].reset_index(drop=True).reset_index().merge(shots[PERIOD + ["tt", "xg", "goal"]], on=PERIOD, how="inner")
    J = J[(J.tt >= J.t_dec) & (J.tt <= J.t_end + cfg.outcomes.possession_tail_s)]
    agg = J.groupby("index").agg(keep=("xg", lambda v: float(np.prod(1 - v.to_numpy(float)))), goal=("goal", "max"))
    axg, goal = np.zeros(len(X)), np.zeros(len(X))
    axg[agg.index.to_numpy()], goal[agg.index.to_numpy()] = 1 - agg.keep.to_numpy(), agg.goal.to_numpy(float)
    return goal, axg


def clean_break_worth(X, shots, mc, W, cfg=DEFAULT):
    """Attack xG and goals per 100 FILTERED decisions with and without a clean break, the difference, and the share of
    decisions whose joined shots give back the attack xG label."""
    goal, axg = goals_after(X, shots, cfg)
    f, brk, xg = X.filtered.to_numpy(bool), X.brk.to_numpy(float), X.xg.to_numpy(float)
    out = {"decisions whose shots give back the attack xG label %": float(100 * np.mean(np.abs(axg - xg) <= ANALYSIS.label_check_tol))}
    bs = {}
    for name, m in (("followed by a clean break", f & (brk == 1)), ("not followed by one", f & (brk == 0))):
        px, bx = B.rate(mc, W, np.where(m, xg, 0.0), m.astype(float))
        pg, bg = B.rate(mc, W, np.where(m, goal, 0.0), m.astype(float))
        out[name] = {"decisions": int(m.sum()), "attack xG per 100": float(px), "attack xG 95%": B.interval(bx), "goals per 100": float(pg), "goals 95%": B.interval(bg),
                     "with a shot later in the attack %": float(100 * X.shot.to_numpy(float)[m].mean())}
        bs[name] = (bx, bg)
    (ax, ag), (nx, ng) = bs["followed by a clean break"], bs["not followed by one"]
    a, n = out["followed by a clean break"], out["not followed by one"]
    out["difference"] = {"attack xG per 100": a["attack xG per 100"] - n["attack xG per 100"], "attack xG 95%": B.interval(ax - nx),
                         "goals per 100": a["goals per 100"] - n["goals per 100"], "goals 95%": B.interval(ag - ng)}
    return out
