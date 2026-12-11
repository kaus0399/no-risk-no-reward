"""How good the values are (Section 3.4, Table 1, Appendix E).

V is the option-blind value of the moment (lose the ball p_turn, clean break p_break, shot p_shot); Q is the value of each
option (pt_a, pb_a, ps_a). Every value is out of fold: a season is scored by models that never saw it. Losing the ball and
the shot are scored on every decision, the clean break on FILTERED decisions only. Also here: the receiver head's accuracy,
how far V sits from the played option's Q, whether V lies inside the options' Q range, and the played option's rating
against what happened.
"""
import numpy as np
import pandas as pd
from scipy.stats import spearmanr
from sklearn.metrics import roc_auc_score

from lowblock.analysis import bootstrap as B
from lowblock.config import ANALYSIS, DEFAULT, OPTIONS
from lowblock.prices import q

# (name, observed outcome, V column, Q head, scored on FILTERED decisions only)
OUTCOMES = (("lost ball", "turnover", "p_turn", "pt", False), ("clean break", "brk", "p_break", "pb", True), ("shot", "shot", "p_shot", "ps", False))
LAYOFF = OPTIONS.index("lay-off")
SUFFIX = {"lost ball": "turn", "clean break": "break", "shot": "shot"}      # a baseline's column for each outcome


def ece(y, p, bins=ANALYSIS.ece_bins):
    """Expected calibration error over equal-count bins of the prediction: the summed |predicted - observed| of the bins over n."""
    y, p = np.asarray(y, float), np.asarray(p, float)
    edges = np.quantile(p, np.linspace(0, 1, bins + 1))
    b = np.clip(np.searchsorted(edges, p, side="right") - 1, 0, bins - 1)
    return float(np.abs(np.bincount(b, p, bins) - np.bincount(b, y, bins)).sum() / len(p))


def table1(X, baselines=None, cfg=DEFAULT):
    """Table 1: AUC and ECE of V for each outcome, per held-out season and pooled, and beside them those of each baseline in
    `baselines` (label -> column prefix: its values are in <prefix>_turn, <prefix>_break and <prefix>_shot)."""
    f, sea = X.filtered.to_numpy(bool), X.season.astype(str).to_numpy()
    rows = []
    for s in tuple(cfg.seasons.all) + ("pooled",):
        m = np.ones(len(X), bool) if s == "pooled" else sea == s
        for name, ycol, vcol, _, filtered_only in OUTCOMES:
            mm = m & f if filtered_only else m
            y = X[ycol].to_numpy(float)[mm]
            r = {"season": s, "outcome": name, "decisions": int(mm.sum())}
            for label, col in [("V", vcol)] + [(b, f"{prefix}_{SUFFIX[name]}") for b, prefix in (baselines or {}).items()]:
                p = X[col].to_numpy(float)[mm]
                r |= {f"{label}: AUC": float(roc_auc_score(y, p)), f"{label}: ECE": ece(y, p)}
            rows.append(r)
    return pd.DataFrame(rows)


def v_against_played(X, mc, W):
    """V against the Q of the option actually played (lost ball: every decision; clean break: FILTERED): their Spearman
    correlation and the mean absolute gap |V - Q| in points, with its whole-match interval."""
    k, f = X.k.to_numpy(int), X.filtered.to_numpy(bool)
    ar = np.arange(len(X))
    out = {}
    for name, _, vcol, head, filtered_only in OUTCOMES[:2]:
        v, qp = X[vcol].to_numpy(float), q(X, head)[ar, k]
        m = np.isfinite(v) & np.isfinite(qp) & (f if filtered_only else True)
        gap, bs = B.mean(mc, W, np.abs(v - qp), m)
        out[name] = {"Spearman": float(spearmanr(v[m], qp[m])[0]), "mean absolute gap, points": float(gap), "mean absolute gap 95%": B.interval(bs)}
    return out


def played_reliability(X, option, mc, W):
    """The rating of an option against what happened when it was played (Appendix E): the FILTERED decisions that played it,
    in equal groups by its rated clean-break chance (Q_break); per group the mean rating and the observed clean breaks per
    100, with whole-match intervals; and the mean absolute gap over the groups, with its interval."""
    played = X.filtered.to_numpy(bool) & (X.k.to_numpy(int) == option)
    pb, brk = q(X, "pb")[:, option], X.brk.to_numpy(float)
    g = ANALYSIS.reliability_groups
    edges = np.percentile(pb[played], np.linspace(0, 100, g + 1)[1:-1])
    b = np.digitize(pb, edges, right=True)
    rows, gaps = [], []
    for i in range(g):
        m = played & (b == i)
        rated, rbs = B.mean(mc, W, pb, m)
        seen, sbs = B.mean(mc, W, brk, m)
        rows.append({"group": i + 1, "from (above), per 100": 100 * edges[i - 1] if i else None, "to (at most), per 100": 100 * edges[i] if i < g - 1 else None,
                     "played": int(m.sum()), "rated per 100": float(rated), "rated 95%": B.interval(rbs), "observed per 100": float(seen), "observed 95%": B.interval(sbs),
                     "observed minus rated, points": float(seen - rated)})
        gaps.append(np.abs(sbs - rbs))
    R = pd.DataFrame(rows)
    return R, {"played": int(played.sum()), "mean absolute gap, points": float(R["observed minus rated, points"].abs().mean()), "95%": B.interval(np.mean(gaps, axis=0))}


def receiver_accuracy(scores):
    """Top-1 and top-3 accuracy of the receiver head over completed passes to a candidate (a_row): the share where the actual
    receiver is the head's first choice (a_top1) or among its first three (a_top3)."""
    r = scores[scores.a_row.astype(bool)]
    return {"passes": int(len(r)), "top-1": float(r.a_top1.mean()), "top-3": float(r.a_top3.mean())}


def open_options(zone, priced, layoff_ok):
    """[n, 9] the options open at each decision: priced in its zone, and the lay-off only when its precondition holds."""
    o = np.asarray(priced)[np.asarray(zone, int)].copy()
    o[:, LAYOFF] &= np.asarray(layoff_ok, bool)
    return o


def layoff_history(attempts):
    """The lay-off history of each attempt (group, attempt_id, prev_between, since_rec) with both ids present: a reception
    counts only when the decision-maker's provider id is known (the recipient of the pass he received then carries the same
    id), so a missing id (NaN or -1) never matches a missing id. attempts: group, attempt_id, player_id, prev_between, since_rec."""
    known = pd.to_numeric(attempts.player_id, errors="coerce").fillna(-1).to_numpy(float) >= 0
    pb = pd.Series(attempts.prev_between).astype("boolean").fillna(False).to_numpy(bool)
    return pd.DataFrame({"group": attempts.group.to_numpy(), "attempt_id": attempts.attempt_id.to_numpy(), "prev_between": pb & known,
                         "since_rec": np.where(known, attempts.since_rec.to_numpy(float), np.nan)})


def layoff_ok(prev_between, since_rec):
    """Lay-off open: the decision-maker's latest reception in the possession was a pass received between the lines
    (prev_between) at most `layoff_window_s` before his decision (since_rec, s)."""
    pb = pd.Series(prev_between).astype("boolean").fillna(False).to_numpy(bool)
    return pb & (np.asarray(since_rec, float) <= ANALYSIS.layoff_window_s)


def v_outside_q(X, open_):
    """Per outcome: % of decisions whose V lies outside the [min, max] of the nine options' Q, and outside that of the open ones.
    V weighs the options, so it should sit inside the span of what they offer."""
    f = X.filtered.to_numpy(bool)
    tol = ANALYSIS.outside_tol
    out = {}
    for name, _, vcol, head, filtered_only in OUTCOMES:
        base = f if filtered_only else np.ones(len(X), bool)
        Q, v = q(X, head)[base], X[vcol].to_numpy(float)[base]
        Qo = np.where(np.asarray(open_)[base], Q, np.nan)
        out[name] = {"outside all nine %": float(100 * ((v < Q.min(1) - tol) | (v > Q.max(1) + tol)).mean()),
                     "outside the open options %": float(100 * ((v < np.nanmin(Qo, 1) - tol) | (v > np.nanmax(Qo, 1) + tol)).mean())}
    return out
