"""Table 1's baselines: gradient boosting that never sees the graph.

- ball-only: where the ball is at the strike (depth, lateral, |lateral|, zone) and the time since the block set;
- context: the same, plus the score difference, the minute and both teams' strength;
- hand-built: tracking features read at the decision frame (the row `frame_shift` of the decision's saved window): the ball's
  place and speed, the passer's speed, defenders near the ball, players goal-side of it, the deepest outfield defender and
  attackers beyond him, players in the box, free attackers ahead, the back line's speed towards its goal; with the zone, the
  time since the block set, the score, the minute, both teams' strength and the block's seam gap, line spacing and shift lag.
Each is one sklearn HistGradientBoosting classifier per outcome and leave-one-season-out fold: trained on the other four
seasons' training matches, stopped early on their validation matches (lowblock.train.is_validation), with one temperature
fitted on those matches; the held-out season is scored once. Losing the ball and the shot are fitted on every decision of
the set, the clean break on its FILTERED decisions. The models see rows in the order given; another order moves a prediction
by about 1e-13 (float sums). The decisions are given in the windows' order (read_windows gives it).
"""
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.optimize import minimize_scalar
from sklearn.ensemble import HistGradientBoostingClassifier

from lowblock.config import BASELINES, DEFAULT
from lowblock.train import is_validation

KEY = ["group", "attempt_id"]
BALL = ["bd", "by", "absy", "zone", "since_set"]
CONTEXT = BALL + ["score_diff", "minute", "str_att", "str_def"]
TRACKING = ["ball_depth", "ball_lateral", "ball_abs_lateral", "ball_speed", "passer_speed", "nearest_defender_to_ball", "defenders_within_5m", "defenders_within_10m",
            "attackers_goal_side", "defenders_goal_side", "deepest_outfield_defender_depth", "attackers_beyond_deepest_defender", "attackers_in_box",
            "defenders_in_box", "free_attackers_ahead_3m", "max_space_attacker_ahead", "defenders_speed_to_own_goal"]
HAND = TRACKING[:4] + ["zone", "since_set", "score_diff", "minute", "str_att", "str_def", "seam0", "spacing0", "lag0"] + TRACKING[4:]
MODELS = {"ball": BALL, "ctx": CONTEXT, "hand": HAND}          # column prefix of each baseline's values -> its features
OUTCOMES = (("turn", "turnover", False), ("shot", "shot", False), ("break", "brk", True))


def tracking_features(N, gk, onb, cfg=BASELINES):
    """N [m, 23, 6] the tracking at the decision frame (node 0 the ball, 1-11 attacking slots, 12-22 defending slots; position,
    velocity, acceleration), gk [m, 22] goalkeeper flags per slot, onb [m] the passer's slot. One row per decision."""
    m, ar = len(N), np.arange(len(N))
    box_d, box_hw = DEFAULT.outcomes.box_depth_m, DEFAULT.outcomes.box_half_width_m
    pos, vel = N[..., 0:2], N[..., 2:4]
    ball, bv = pos[:, 0], vel[:, 0]
    att, dfn, dvel = pos[:, 1:12], pos[:, 12:23], vel[:, 12:23]
    keeper = gk[:, 11:22].astype(bool)
    with np.errstate(invalid="ignore", all="ignore"):
        d_ball = np.hypot(dfn[..., 0] - ball[:, None, 0], dfn[..., 1] - ball[:, None, 1])
        outfield = np.isfinite(dfn[..., 0]) & ~keeper
        deepest = np.where(outfield, dfn[..., 0], np.inf).min(1)
        deepest = np.where(np.isfinite(deepest), deepest, np.nan)
        passer = np.zeros((m, 11), bool)
        passer[ar, onb] = True
        att_ok = np.isfinite(att[..., 0]) & ~passer
        ahead = att_ok & (att[..., 0] < ball[:, None, 0])
        dd = np.hypot(att[:, :, None, 0] - dfn[:, None, :, 0], att[:, :, None, 1] - dfn[:, None, :, 1])
        marker = np.nanmin(np.where(np.isfinite(dd), dd, np.inf), 2)
        marker = np.where(np.isfinite(marker), marker, np.nan)
        F = {"ball_depth": ball[:, 0], "ball_lateral": ball[:, 1], "ball_abs_lateral": np.abs(ball[:, 1]), "ball_speed": np.hypot(bv[:, 0], bv[:, 1]),
             "passer_speed": np.hypot(vel[ar, 1 + onb, 0], vel[ar, 1 + onb, 1]),
             "nearest_defender_to_ball": np.where(np.isfinite(d_ball).any(1), np.nanmin(np.where(np.isfinite(d_ball), d_ball, np.inf), 1), np.nan),
             "defenders_within_5m": (d_ball <= cfg.near_m).sum(1), "defenders_within_10m": (d_ball <= cfg.wider_m).sum(1),
             "attackers_goal_side": ahead.sum(1), "defenders_goal_side": (np.isfinite(dfn[..., 0]) & (dfn[..., 0] < ball[:, None, 0])).sum(1),
             "deepest_outfield_defender_depth": deepest, "attackers_beyond_deepest_defender": (att_ok & (att[..., 0] < deepest[:, None])).sum(1),
             "attackers_in_box": (att_ok & (att[..., 0] <= box_d) & (np.abs(att[..., 1]) <= box_hw)).sum(1),
             "defenders_in_box": (np.isfinite(dfn[..., 0]) & (dfn[..., 0] <= box_d) & (np.abs(dfn[..., 1]) <= box_hw)).sum(1),
             "free_attackers_ahead_3m": (ahead & (marker > cfg.free_m)).sum(1),
             "max_space_attacker_ahead": np.where(ahead.any(1), np.nanmax(np.where(ahead, marker, -np.inf), 1), 0.0),
             "defenders_speed_to_own_goal": np.nanmean(np.where(outfield, -dvel[..., 0], np.nan), 1)}
    return pd.DataFrame(F)


def read_windows(D, windows_dir, features=True):
    """For each decision of D (group, attempt_id; with frame_shift and onb when `features`): whether its match is a validation
    match, its place in the windows' order (match files sorted by name, rows as saved), and, when `features`, its tracking
    features at the decision frame. In D's order; every decision must have a saved window."""
    key = pd.Series(np.arange(len(D)), index=pd.MultiIndex.from_frame(D[KEY]))
    val, place = np.zeros(len(D), bool), np.full(len(D), -1)
    parts, n = [], 0
    for f in sorted(Path(windows_dir).glob("*.npz")):
        z = np.load(f)
        ix = key.reindex(pd.MultiIndex.from_arrays([np.full(len(z["attempt_id"]), f.name.split("_")[0]), z["attempt_id"]])).to_numpy()
        m = np.isfinite(ix)
        if not m.any():
            continue
        r = ix[m].astype(int)
        val[r], place[r] = is_validation(f.name), n + np.arange(len(r))
        n += len(r)
        if features:
            N = z["N"][np.where(m)[0], D.frame_shift.to_numpy(int)[r]].astype(np.float64)
            parts.append(tracking_features(N, z["gk"][m], D.onb.to_numpy(int)[r]).set_axis(r))
    assert (place >= 0).all(), "a decision has no saved window"
    return val, place, (pd.concat(parts).sort_index().reset_index(drop=True) if features else None)


def _logit(p):
    p = np.clip(p, BASELINES.logit_clip, 1 - BASELINES.logit_clip)
    return np.log(p / (1 - p))


def _sig(z):
    return 1 / (1 + np.exp(-z))


def _log_loss(p, y):
    p = np.clip(p, BASELINES.loss_clip, 1 - BASELINES.loss_clip)
    return -(y * np.log(p) + (1 - y) * np.log(1 - p))


def fit(X, y, tr, va, cfg=BASELINES):
    """One model fitted on the rows tr, stopped early on va, and its temperature fitted on va: (model, temperature)."""
    m = HistGradientBoostingClassifier(learning_rate=cfg.learning_rate, max_iter=cfg.max_trees, early_stopping=True, random_state=cfg.random_state,
                                       categorical_features=[list(X.columns).index("zone")])
    m.fit(X[tr], y[tr], X_val=X[va], y_val=y[va])
    zv = _logit(m.predict_proba(X[va])[:, 1])
    return m, float(np.exp(minimize_scalar(lambda lt: _log_loss(_sig(zv / np.exp(lt)), y[va]).mean(), bounds=cfg.log_temperature, method="bounded").x))


def score(model, t, X):
    """P(y) from a fitted model and its temperature on any rows X (the model's features, in the order it was fitted on)."""
    return _sig(_logit(model.predict_proba(X)[:, 1]) / t)


def boost(X, y, tr, va, te, cfg=BASELINES):
    """One model: fitted on the rows tr, stopped early on va, a temperature fitted on va; returns P(y) on the rows te."""
    m, t = fit(X, y, tr, va, cfg)
    return score(m, t, X[te]), {"trees": int(m.n_iter_), "temperature": t}


def fit_fold(D, name, held, outcomes=("turn", "break")):
    """The fitted models of one baseline for the fold that holds `held` out, {outcome: (model, temperature)}: the same rows,
    order and settings as out_of_fold (D as there), so they score any other rows (frames that are not decisions) as that
    fold's baseline."""
    X = D[MODELS[name]].reset_index(drop=True)
    te = D.season.astype(str).to_numpy() == held
    val, f = D.val.to_numpy(bool), D.filtered.to_numpy(bool)
    tr, va = ~te & ~val, ~te & val
    return {o: fit(X, np.nan_to_num(D[ycol].to_numpy(float)), tr & (f if filtered_only else True), va & (f if filtered_only else True))
            for o, ycol, filtered_only in OUTCOMES if o in outcomes}


def out_of_fold(D, name, cfg=DEFAULT):
    """One baseline (name: 'ball', 'ctx' or 'hand') on the decisions of D, each held-out season scored by the fold that never
    saw it. D: season, val, filtered, turnover, shot, brk and the baseline's features. Returns name_turn, name_shot and
    name_break (NaN off FILTERED) in D's order, and the fit log."""
    X = D[MODELS[name]].reset_index(drop=True)
    season, val, f = D.season.astype(str).to_numpy(), D.val.to_numpy(bool), D.filtered.to_numpy(bool)
    out = pd.DataFrame({f"{name}_{o}": np.full(len(D), np.nan) for o, _, _ in OUTCOMES})
    log = {}
    for s in cfg.seasons.all:
        te = season == s
        tr, va = ~te & ~val, ~te & val
        for o, ycol, filtered_only in OUTCOMES:
            rows = f if filtered_only else np.ones(len(D), bool)
            p, log[f"{s} {o}"] = boost(X, np.nan_to_num(D[ycol].to_numpy(float)), tr & rows, va & rows, te)
            out.loc[te, f"{name}_{o}"] = np.where(rows[te], p, np.nan)
    return out, log
