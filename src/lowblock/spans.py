"""Each attack's span and each window's labels and flags (read by lowblock.embed, the credits' windows and the control frames).

An attack's span is the stretch of its possession the windows score, from where its own frames start to its end; a window's
labels say what followed each of its frames, and its flags which frames may be read and scored.

Attack span (one row per attack with at least one action window; KEY):
  t_first     the anchor clock of the attack's first window (its earliest action)
  nok_first   the frames of that window, the anchor counted, on which the attacking team was last on the ball and the ball
              was live, without a break: the run ends at the first frame off the tape, last touched by the opponent or with
              the ball dead (own_frames; lowblock.tracking.touch, ball_live), so a stoppage ends it in every feed
  t_ctx       t_first - dt (max(nok_first, 1) - 1): the possession's own frames reach back to here
  t_start     max(t_ctx, t_first - SPAN_LOOKBACK_S)
  t_stop      max(t_end, t_first)
  By these definitions: t_ctx reaches back at most the window's length (101 frames, 20 s) before the first action, so for an
  attack whose own frames run longer it is that bound, not the possession's start; it can lie before the block was set (the
  possession usually starts before the set; t_first never does); and an attack whose first window comes after its end has
  its span closed at that window (t_stop = t_first).
Window labels, on frames 0 .. LABEL_FRAMES - 1 of each window (frame j at tau = tau0 - dt j; the flags vctx on all frames),
with lost_att (the attack's next possession is the opponent's) given with the window's attack:
  y_shot      a shot of ours from shot_lead_s before tau to possession_tail_s after the attack's end; axg = 1 - prod(1 - xG)
              of those shots
  y_lost      lost_att, the attack's end within horizon_s of tau and no such shot
  cshot, cxg  a shot of theirs within counter_window_s after the attack's end (one value per window); cxg = 1 - prod(1 - xG)
  vctx        the frame and every frame since it up to the anchor are on the tape, and tau >= t_ctx - time_tol_s
  vsup        vctx and t_start - time_tol_s <= tau <= t_stop + time_tol_s
  vpop        vsup and tau >= t_first - time_tol_s (before the attack's first action a frame cannot be lost by construction)
"""
import numpy as np

from lowblock.config import CONTROL, DEFAULT

KEY = ["season", "sb_match_id", "possession", "period", "team_id"]
LABEL_FRAMES = 51               # frames 0 .. 50 of a window carry labels (10 s), as GRAPH.loss_frames
SPAN_LOOKBACK_S = 10.0          # an attack's span starts at most 10 s before its first action


def own_frames(touch, live):
    """The context run of each window: its frames from the anchor back, the anchor counted, before the first one that is off the
    tape or last touched by the opponent (touch [n, frames]) or has the ball dead (live [n, frames], the feed's flag)."""
    return np.cumprod(np.asarray(touch, bool) & np.asarray(live, bool), 1).sum(1)


def attack_spans(A, cfg=DEFAULT):
    """A: one row per action window with KEY, opp_id, t_end, tau0 (its anchor clock) and nok (own_frames). One row per attack:
    KEY, opp_id, t_end, t_first, nok_first, t_ctx, t_start, t_stop."""
    first = A.sort_values("tau0").groupby(KEY, sort=False).head(1)
    S = first[KEY + ["opp_id", "t_end", "tau0", "nok"]].rename(columns={"tau0": "t_first", "nok": "nok_first"}).reset_index(drop=True)
    S["t_ctx"] = S.t_first - cfg.frames.dt * (S.nok_first.clip(lower=1) - 1)
    S["t_start"] = np.maximum(S.t_ctx, S.t_first - SPAN_LOOKBACK_S)
    S["t_stop"] = np.maximum(S.t_end, S.t_first)
    return S


def tiles(S, cfg=DEFAULT):
    """The graph's training windows of the attacks S (attack_spans' rows): windows anchored at t_stop, t_stop - 10.2 s, ...
    until the span [t_start, t_stop] is covered. Each window's labelled frames (LABEL_FRAMES, 10.2 s) are its own, so every
    frame of every span is labelled by exactly one window. One row per window: S's columns, k (0 = the window at the attack's
    end) and t_dec (its anchor clock). No outcome is used to place a window."""
    step = LABEL_FRAMES * cfg.frames.dt
    span = (S.t_stop - S.t_start).to_numpy(float)
    n = np.maximum(1, np.ceil((span + cfg.frames.dt) / step - 1e-9).astype(int))
    T = S.loc[S.index.repeat(n)].reset_index(drop=True)
    T["k"] = np.concatenate([np.arange(x) for x in n]) if len(n) else np.empty(0, int)
    T["t_dec"] = T.t_stop - step * T.k
    return T


def window_labels(a, tau0, live, shots, cfg=DEFAULT, cc=CONTROL):
    """a: one row per window (season, sb_match_id, period, team_id, opp_id, t_end, and its attack's lost_att, t_ctx, t_start,
    t_stop, t_first); tau0 [n] and live [n, frames] from its window; shots: {(season, match, period, team): (times, xG)}, times
    sorted. Returns y_lost, y_shot, axg [n, LABEL_FRAMES], cshot, cxg [n], vctx [n, frames], vsup, vpop [n, LABEL_FRAMES]."""
    o, n, LF, tol = cfg.outcomes, len(a), LABEL_FRAMES, cc.time_tol_s
    tauF = tau0[:, None] - np.arange(live.shape[1])[None, :] * cfg.frames.dt
    tau = tauF[:, :LF]
    t_end, lost = a.t_end.to_numpy(float), a.lost_att.to_numpy(bool)
    y_shot, keep = np.zeros((n, LF), bool), np.ones((n, LF))
    cshot, ckeep = np.zeros(n, bool), np.ones(n)
    for i, (s, m, per, tm, op) in enumerate(zip(a.season.astype(str), a.sb_match_id, a.period, a.team_id, a.opp_id)):
        tt, xg = shots.get((s, int(m), int(per), int(tm)), (np.empty(0), np.empty(0)))
        u = tt <= t_end[i] + o.possession_tail_s
        if u.any():
            on = tt[u][None, :] >= tau[i][:, None] - cc.shot_lead_s
            y_shot[i] = on.any(1)
            keep[i] = np.where(on, 1 - xg[u][None, :], 1.0).prod(1)
        ct, cx = shots.get((s, int(m), int(per), int(op)), (np.empty(0), np.empty(0)))
        c = (ct > t_end[i]) & (ct <= t_end[i] + o.counter_window_s)
        if c.any():
            cshot[i], ckeep[i] = True, (1 - cx[c]).prod()
    y_lost = lost[:, None] & (t_end[:, None] - tau <= o.horizon_s) & ~y_shot
    vctx = (np.cumprod(live, 1) > 0) & (tauF >= a.t_ctx.to_numpy(float)[:, None] - tol)
    vsup = vctx[:, :LF] & (tau >= a.t_start.to_numpy(float)[:, None] - tol) & (tau <= a.t_stop.to_numpy(float)[:, None] + tol)
    vpop = vsup & (tau >= a.t_first.to_numpy(float)[:, None] - tol)
    return {"y_lost": y_lost, "y_shot": y_shot, "axg": np.clip(1 - keep, 0, 1).astype(np.float32), "cshot": cshot, "cxg": np.clip(1 - ckeep, 0, 1).astype(np.float32),
            "vctx": vctx, "vsup": vsup, "vpop": vpop}


def shot_lookup(S):
    """{(season, match, period, team): (shot times sorted, their xG)} from a shot table (season, sb_match_id, period, team_id,
    tt, xg)."""
    S = S.astype({"season": str})
    return {k: (v.tt.to_numpy(float), v.xg.to_numpy(float)) for k, v in S.sort_values("tt").groupby(["season", "sb_match_id", "period", "team_id"])}


def attach(q, spans):
    """The windows' rows q (KEY ...) with their attack's lost_att, t_ctx, t_start, t_stop, t_first (a left join; every window
    has one)."""
    out = q.merge(spans[KEY + ["lost_att", "t_ctx", "t_start", "t_stop", "t_first"]], on=KEY, how="left", validate="many_to_one")
    assert out.t_start.notna().all(), "a window's attack has no span"
    return out

