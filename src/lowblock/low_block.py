"""The set low block, the attacks against it, the decision readout and the low-block periods (config.low_block): one rule for
every season and one rule for each measure.

Frames are the 5 Hz feed of lowblock.tracking.read_match (with the ball's live flag and the team the tracking provider flags in
possession); read_feed adds the 25 Hz ball (for lowblock.sync) and the match metadata. Events are on the tracking clock
(lowblock.events.on_clock). Places are in the attacking team's frame.

Goalkeepers are read_match's (gk_of), the same flags the graph's windows use, so the package has one goalkeeper rule.

The block's depth (deep3) at a frame: the mean distance from their goal line, along the length, of the three deepest outfield
players of the defending side, every outfield player on the tape counted (a substitute coming on included); a player off the
tape counts as infinitely far, so fewer than three on the tape is never low. The set rule and the decision readout use this one
depth, so the block that sets and the block that is still low at a decision are the same measure. Depths are computed at full
(double) precision: a decision second whose depth lies a few millimetres from the 25 m line is read on its exact value.

The block is SET against attacking team A at a frame when:
  - deep3 is at most deep3_max_m;
  - at least goal_side_min of the defending side's outfield players are strictly closer (straight line) to the centre of their
    goal than the ball is;
  - the ball is live; 11 players of each side are on the tape; the event possession (that of the last event at or before the
    frame) and the tracking provider's possession flag both name A; the frame is not from set_piece_window_s[0] before to
    set_piece_window_s[1] after a corner, a free kick (pass) or a free-kick shot; and no red card (or second yellow) has been
    shown in the match yet.
Per event possession of A (its frames: those whose event possession it is, in the period of its first event):
  - possessions with fewer than hold_frames frames are skipped, and so are possessions whose play pattern is from a corner or a
    free kick restarted at restart_x_min or more along the event grid (x of the possession's first corner, free-kick pass or
    free-kick shot, else of its first located event, in A's direction). Throw-ins are kept;
  - the block sets at the last frame of the first run of hold_frames frames (2.8 s first to last) over which the condition
    holds after breaks of fewer than bridge_frames frames inside the run are bridged (breaks at the edges are not), with its
    first and last frames holding unbridged, inside one stretch of the feed (stretches split where the feed's frame index
    jumps by more than feed_jump_frames). Only the first set per possession counts.
The attack runs from t_set (the set frame's clock) to t_end, the earliest of: the next possession's first event in the period,
the first dead-ball run of at least dead_ball_end_s (its first frame's clock) or the first feed jump of more than
feed_jump_frames (the frame before it + end_pad_s) among the possession's frames from the set on, and the period's last frame.
An attack with t_end <= t_set is dropped. Events up to t_end + event_tolerance_s still belong to it (lowblock.population).

The decision readout: one row per second of an attack, at t = t_set + s (s = 0 .. ceil(t_end - t_set) - 1), read at the frame
nearest t; the row exists when the ball is on the tape at that frame. The block is still low there when deep3 is at most
still_low_m; there is no goal-side re-check (the block only has to stay deep, not keep its shape around the ball).
Low-block periods: an attack's still-low seconds in runs, a single not-low second between two still-low ones of the same
attack bridged; period_start is the first second of the run that holds a second.
"""
import json

import numpy as np
import pandas as pd

from lowblock.config import DEFAULT, EVENTS, TYPING
from lowblock.tracking import attack_sign, frames_at


def read_feed(path):
    """What lowblock.tracking.read_match does not keep: ball25 (the 25 Hz ball rows: period, game_clock, live, x, y, in the
    feed's order, for lowblock.sync), and the match id, the teams (home, away) and the pitch (length, width) from the match
    metadata. Only the ball's rows are read."""
    meta = json.loads((path / "match_metadata.json").read_text())
    ball25 = pd.read_parquet(path / "tracking" / "tracking.parquet", columns=["period", "game_clock", "live", "home_away_ball", "x", "y"],
                             filters=[("home_away_ball", "=", "ball")])
    ball25["period"] = ball25.period.astype(int)
    return {"ball25": ball25[["period", "game_clock", "live", "x", "y"]], "sb_match_id": int(meta["sb_match_id"]),
            "home": int(meta["home_team_sb_id"]), "away": int(meta["away_team_sb_id"]), "length": float(meta["pitch_length"]),
            "width": float(meta["pitch_width"])}


def deep3(M, ks, defending, sg):
    """The block's depth (module notes) at frame rows ks [n]: defending [n] the defending teams, sg [n] the attacking teams'
    signs. Infinity with fewer than three outfield players of the defending side on the tape."""
    out = (M["team_of"][None, :] == np.asarray(defending)[:, None]) & ~M["gk_of"][None, :]
    gD = M["half"] - (M["P"][ks] * np.asarray(sg)[:, None, None])[..., 0]
    return np.sort(np.where(out & ~np.isnan(gD), gD, np.inf), 1)[:, :3].mean(1)


def first_set(cond, cfg=DEFAULT):
    """Index of the frame at which cond (bool, one stretch of 5 Hz frames) has held for hold_frames frames, breaks shorter
    than bridge_frames inside the run bridged; the run's first and last frames must hold. -1 if never."""
    H, n = cfg.low_block.hold_frames, len(cond)
    if n < H or not cond.any():
        return -1
    f = cond.copy()
    d = np.diff(np.r_[0, (~cond).astype(np.int8), 0])
    for s, e in zip(np.where(d == 1)[0], np.where(d == -1)[0]):
        if e - s < cfg.low_block.bridge_frames and s > 0 and e < n:
            f[s:e] = True
    cs = np.r_[0, np.cumsum(f.astype(np.int32))]
    ok = (cs[H:] - cs[:-H] == H) & cond[: n - H + 1] & cond[H - 1:]
    return int(np.argmax(ok)) + H - 1 if ok.any() else -1


def _set_pieces(ev, ev_cfg):
    return ev[(ev.type_name.eq("Pass") & ev.pass_type_name.isin(ev_cfg.set_piece_passes)) |
              (ev.type_name.eq("Shot") & ev.shot_type_name.isin(ev_cfg.set_piece_shots))]


def context(M, ev, cfg=DEFAULT, ev_cfg=EVENTS):
    """Per frame: the event possession's team (evteam, 0 before the period's first event) and number (evno, -1), inside a
    set-piece window (set_piece), after the first red card (red)."""
    per, tclk, n = M["per"], M["tclk"], len(M["fr"])
    evteam, evno = np.zeros(n, np.int64), np.full(n, -1, np.int64)
    sp_mask, red_mask = np.zeros(n, bool), np.zeros(n, bool)
    sp = _set_pieces(ev, ev_cfg)
    reds = ev[ev.foul_committed_card_name.isin(ev_cfg.red_cards) | ev.bad_behaviour_card_name.isin(ev_cfg.red_cards)]
    first_red = (int(reds.period.iloc[0]), float(reds.tt.iloc[0])) if len(reds) else None
    lo, hi = cfg.low_block.set_piece_window_s
    for p, m in M["pidx"].items():
        e = ev[ev.period == p]
        idx = np.searchsorted(e.tt.to_numpy(), tclk[m], side="right") - 1
        evteam[m] = np.where(idx >= 0, e.possession_team_id.to_numpy()[np.clip(idx, 0, None)], 0)
        evno[m] = np.where(idx >= 0, e.possession.to_numpy()[np.clip(idx, 0, None)], -1)
        for tsp in sp[sp.period == p].tt.to_numpy():
            sp_mask[m] |= (tclk[m] >= tsp - lo) & (tclk[m] <= tsp + hi)
        if first_red is not None:
            red_mask[m] = (p > first_red[0]) | ((p == first_red[0]) & (tclk[m] >= first_red[1]))
    return {"evteam": evteam, "evno": evno, "set_piece": sp_mask, "red": red_mask}


def condition(M, feed, ctx, cfg=DEFAULT):
    """{team: the set condition per frame} for each attacking team (the module's rule, before the hold)."""
    P, bxy, per, team_of = M["P"], M["bxy"], M["per"], M["team_of"]
    home, away, half = feed["home"], feed["away"], M["half"]
    goal = np.array([half, 0.0])
    present = ~np.isnan(P[:, :, 0])
    eleven = (present[:, team_of == home].sum(1) == 11) & (present[:, team_of == away].sum(1) == 11)
    every = np.arange(len(per))
    cond = {}
    for A in (home, away):
        B = away if A == home else home
        sg = np.array([attack_sign(M, A, p) for p in per])
        dfo = np.where((team_of == B) & ~M["gk_of"])[0]
        dball = np.linalg.norm(bxy * sg[:, None] - goal, axis=1)
        behind = (np.linalg.norm(P[:, dfo] * sg[:, None, None] - goal, axis=-1) < dball[:, None]).sum(1)
        hard = M["live"] & eleven & (ctx["evteam"] == A) & (M["poss"] == A) & ~ctx["set_piece"] & ~ctx["red"]
        low = deep3(M, every, np.full(len(per), B), sg) <= cfg.low_block.deep3_max_m
        cond[A] = low & (behind >= cfg.low_block.goal_side_min) & hard
    return cond


def attacks(M, feed, ev, cfg=DEFAULT, ev_cfg=EVENTS):
    """One row per attack: team_id, opp_id, period, possession, set_frame (provider frame index), k_set (frame row of M),
    t_set, t_end (tracking clock, s)."""
    lb, fr, per, tclk = cfg.low_block, M["fr"], M["per"], M["tclk"]
    home, away = feed["home"], feed["away"]
    ctx = context(M, ev, cfg, ev_cfg)
    cond = condition(M, feed, ctx, cfg)
    dead_start = np.zeros(len(fr), bool)
    d = np.diff(np.r_[0, (~M["live"]).astype(np.int8), 0])
    for s, e in zip(np.where(d == 1)[0], np.where(d == -1)[0]):
        if e - s >= round(lb.dead_ball_end_s * cfg.frames.hz):
            dead_start[s] = True
    gap_after = np.zeros(len(fr), bool)
    gap_after[:-1] = (np.diff(fr) > lb.feed_jump_frames) & (per[1:] == per[:-1])
    restarts = set(ev_cfg.restart_patterns)
    rows = []
    for n, g in ev[ev.possession_team_id.isin([home, away])].groupby("possession"):
        A, p = int(g.possession_team_id.iloc[0]), int(g.period.iloc[0])
        ix = np.where(ctx["evno"] == n)[0]
        ix = ix[per[ix] == p]
        if len(ix) < lb.hold_frames:
            continue
        spe = _set_pieces(g, ev_cfg)
        r_ = spe.head(1) if len(spe) else g[g.location_x.notna()].head(1)
        restart_x = np.nan
        if len(r_):
            x0 = float(r_.location_x.iloc[0])
            restart_x = x0 if int(r_.team_id.iloc[0]) == A else TYPING.grid[0] - x0
        if str(g.play_pattern_name.iloc[0]) in restarts and restart_x >= lb.restart_x_min:
            continue
        nxt = ev[(ev.period == p) & (ev.possession > n)]
        t_next = float(nxt.tt.iloc[0]) if len(nxt) else np.inf
        t_pend = float(tclk[M["pidx"][p][-1]])
        c, ks = cond[A][ix], -1
        cut = np.where(np.diff(fr[ix]) > lb.feed_jump_frames)[0]
        for a0, a1 in zip(np.r_[0, cut + 1], np.r_[cut + 1, len(ix)]):
            k_ = first_set(c[a0:a1], cfg)
            if k_ >= 0:
                ks = int(a0 + k_)
                break
        if ks < 0:
            continue
        kset = int(ix[ks])
        t_set = float(tclk[kset])
        cand = []
        dd = np.where(dead_start[kset:ix[-1] + 1])[0]
        if len(dd):
            cand.append(float(tclk[kset + dd[0]]))
        gg = np.where(gap_after[kset:ix[-1] + 1])[0]
        if len(gg):
            cand.append(float(tclk[kset + gg[0]]) + lb.end_pad_s)
        t_end = min(t_next, min(cand) if cand else np.inf, t_pend)
        if t_end <= t_set:
            continue
        rows.append({"team_id": A, "opp_id": away if A == home else home, "period": p, "possession": int(n), "set_frame": int(fr[kset]),
                     "k_set": kset, "t_set": t_set, "t_end": t_end})
    cols = ["team_id", "opp_id", "period", "possession", "set_frame", "k_set", "t_set", "t_end"]
    return pd.DataFrame(rows, columns=cols)


def seconds(M, att):
    """One row per decision second of every attack: possession, period, team_id, opp_id, k (seconds since the set), t
    (t_set + k), row (the frame of M nearest t) and ball (the ball is on the tape there: the readout row exists)."""
    parts = []
    for a in att.itertuples():
        k = np.arange(int(np.ceil(a.t_end - a.t_set)))
        t = a.t_set + k
        ks = frames_at(M, a.period, t)
        parts.append(pd.DataFrame({"possession": a.possession, "period": a.period, "team_id": a.team_id, "opp_id": a.opp_id, "k": k, "t": t,
                                   "row": ks, "ball": ~np.isnan(M["bxy"][ks, 0])}))
    cols = ["possession", "period", "team_id", "opp_id", "k", "t", "row", "ball"]
    return pd.concat(parts, ignore_index=True) if parts else pd.DataFrame(columns=cols)


def readout(M, att, cfg=DEFAULT):
    """seconds() with deep3 at each second's frame and still_low (the ball on the tape and deep3 <= still_low_m)."""
    rd = seconds(M, att)
    sg = np.array([attack_sign(M, a, p) for a, p in zip(rd.team_id, rd.period)])
    rd["deep3"] = deep3(M, rd.row.to_numpy(int), rd.opp_id.to_numpy(), sg) if len(rd) else np.zeros(0)
    rd["still_low"] = rd.ball.astype(bool) & (rd.deep3 <= cfg.low_block.still_low_m)
    return rd


def periods(rd):
    """Adds period_start to the readout (module notes): for a readout row (the ball on the tape) inside a low-block period,
    the first second of that period; -1 otherwise."""
    rd = rd.copy()
    on = rd[rd.ball.astype(bool)].sort_values(["team_id", "possession", "period", "k"])
    a = on.groupby(["team_id", "possession", "period"], sort=False).ngroup().to_numpy()
    low = on.still_low.to_numpy(bool).copy()
    low[1:-1] |= ~low[1:-1] & low[:-2] & low[2:] & (a[1:-1] == a[:-2]) & (a[1:-1] == a[2:])
    start = low & np.r_[True, ~low[:-1] | (a[1:] != a[:-1])]
    k = on.k.to_numpy()
    first = np.maximum.accumulate(np.where(start, np.arange(len(on)), 0))
    rd["period_start"] = -1
    rd.loc[on.index, "period_start"] = np.where(low, k[first], -1)
    return rd
