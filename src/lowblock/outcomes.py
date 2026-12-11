"""What followed each decision, read at its strike frame: the frame nearest its decision time t_dec (lowblock.tracking.
frames_at), whose clock is tau0. The outcome labels stay anchored there whatever frame the model reads.

Who has the ball next (next_team, per attack ending at t_end): the first event of the period at or after
t_end - Control.time_tol_s that is not administrative (NextTeam.admin), not of the attack's own possession up to
NextTeam.guard_s after the end, and, later than that, of its own possession only when it is the attackers' own play
(NextTeam.on_ball, or a take-on with outcome NextTeam.dribble_complete): its possession team (-1 when none). The attackers
lost the ball (lost_att) when that is the opponent.
Per decision, with our shots of its period (lowblock.events.shots on the tracking clock):
  shot      a shot of ours from tau0 - Control.shot_lead_s to t_end + Outcomes.possession_tail_s;
  axg       1 - prod(1 - xG) over those shots, clipped to [0, 1], in single precision;
  xg        shot x axg;
  turnover  lost_att, t_end - tau0 <= Outcomes.horizon_s, and no shot.
At the strike frame (positions in the attacking team's frame; goalkeepers and teams as lowblock.tracking.read_match):
  bd, by    the ball's depth and lateral, in single precision; zone = lowblock.pitch.zone_of;
  clean     a clean break (Section 3.1): at a frame after the strike within Outcomes.horizon_s (never the strike frame), on
            the tape at the exact 0.2 s spacing in the same period and not past t_end + Control.time_tol_s, the ball at
            most Control.break_ball_height_m high, an attacker within Control.break_radius_m of it and nearer than any
            opponent (goalkeepers count), and the ball in the box or deeper than the mean depth of the Graph.line_defenders
            deepest outfield defenders on the tape (their mean over those present, when fewer);
  already   the place test alone (box, or deeper than that line) at the strike frame;
  filtered  not already (FILTERED); brk = clean on FILTERED decisions, missing otherwise.
"""
import numpy as np
import pandas as pd

from lowblock import tracking
from lowblock.config import CONTROL, DEFAULT, GRAPH, NEXT_TEAM
from lowblock.pitch import in_box, zone_of

OUTCOMES = ["filtered", "turnover", "shot", "axg", "xg", "brk", "zone", "bd", "by"]
IDENTITY = ["season", "possession", "team_id", "opp_id", "t_dec", "since_set", "minute", "score_diff", "kind", "pid", "role2_match", "str_att",
            "str_def", "odd"]                       # the population's decision table: identity and match context


def decision_table(identity, labels, keys):
    """The decisions table: one row per decision, keyed by `keys` (the attempt key and the event key), with the population's
    identity and match context (IDENTITY, from identity), the outcomes at the strike (OUTCOMES, from labels) and the final
    option as `option` (labels' k_f3B, an index into config.OPTIONS). identity and labels must hold the same decisions."""
    X = identity[keys + IDENTITY].merge(labels[keys + OUTCOMES + ["k_f3B"]], on=keys, how="outer", validate="one_to_one", indicator=True)
    assert (X._merge == "both").all(), "the identity table and the labels hold different decisions"
    return X.drop(columns="_merge").rename(columns={"k_f3B": "option"}).sort_values(keys).reset_index(drop=True)


def next_team(ev, attacks, nt=NEXT_TEAM):
    """next_team_r of each attack (attacks: period, possession, team_id, t_end; ev: the match's events on the tracking clock,
    in period, t, event-index order, with type_name, possession, possession_team_id, team_id, dribble_outcome_name)."""
    assert "dribble_outcome_name" in ev, "next_team needs the events' dribble_outcome_name (lowblock.events.COLUMNS)"
    by_p = {int(p): g for p, g in ev.groupby("period")}
    out = np.full(len(attacks), -1, dtype="int64")
    for i, a in enumerate(attacks.itertuples(index=False)):
        e = by_p.get(int(a.period), ev.iloc[:0])
        after = e[e.tt >= a.t_end - CONTROL.time_tol_s]
        t = after.type_name.to_numpy()
        own = (after.possession == a.possession).to_numpy()
        late = (after.tt > a.t_end + nt.guard_s).to_numpy()
        play = (after.team_id.to_numpy() == a.team_id) & (np.isin(t, list(nt.on_ball)) | ((t == "Dribble") & (after.dribble_outcome_name.to_numpy() == nt.dribble_complete)))
        ok = ~np.isin(t, list(nt.admin)) & ~(own & ~late) & ~(own & late & ~play)
        if ok.any():
            out[i] = int(after.possession_team_id.to_numpy()[ok][0])
    return out


def shot_labels(D, shots, cfg=DEFAULT):
    """shot, axg, xg, turnover of the decisions D (season, sb_match_id, period, team_id, tau0, t_end, lost_att); shots:
    season, sb_match_id, period, team_id, tt, xg."""
    S = shots.assign(season=shots.season.astype(str)).sort_values("tt")
    sh = {k: (v.tt.to_numpy(float), v.xg.to_numpy(float)) for k, v in S.groupby(["season", "sb_match_id", "period", "team_id"])}
    n = len(D)
    tau0, t_end = D.tau0.to_numpy(float), D.t_end.to_numpy(float)
    shot, keep = np.zeros(n, bool), np.ones(n)
    for i, (s, m, per, tm) in enumerate(zip(D.season.astype(str), D.sb_match_id, D.period, D.team_id)):
        tt, xg = sh.get((s, int(m), int(per), int(tm)), (np.empty(0), np.empty(0)))
        u = tt <= t_end[i] + cfg.outcomes.possession_tail_s
        if u.any():
            on = tt[u][None, :] >= tau0[i] - CONTROL.shot_lead_s
            shot[i] = on.any()
            keep[i] = np.where(on, 1 - xg[u][None, :], 1.0).prod(1)[0]
    axg = np.clip(1 - keep, 0, 1).astype(np.float32).astype(float)
    lost = D.lost_att.to_numpy(bool) & (t_end - tau0 <= cfg.outcomes.horizon_s) & ~shot
    return pd.DataFrame({"turnover": lost.astype(float), "shot": shot.astype(float), "axg": axg, "xg": shot.astype(float) * axg}, index=D.index)


def at_strike(M, D, cfg=DEFAULT):
    """tau0, bd, by, zone, clean, already, filtered and brk of one match's decisions D (period, team_id, t_dec, t_end)."""
    n = len(D)
    per, team, t_end = D.period.to_numpy(int), D.team_id.to_numpy("int64"), D.t_end.to_numpy(float)
    k0 = np.full(n, -1)
    for p in np.unique(per):
        ix = np.where(per == p)[0]
        k0[ix] = tracking.frames_at(M, int(p), D.t_dec.to_numpy(float)[ix])
    assert (k0 >= 0).all(), "a decision has no strike frame"
    fr, pr, half, P, bxy, nF = M["fr"], M["per"], M["half"], M["P"], M["bxy"], len(M["fr"])
    nf = int(round(cfg.outcomes.horizon_s / cfg.frames.dt))
    fwd = np.arange(nf + 1)
    Kx = k0[:, None] + fwd[None, :]
    Kc = np.clip(Kx, None, nF - 1)
    there = (Kx < nF) & (fr[Kc] == fr[k0][:, None] + tracking.step(cfg) * fwd[None, :]) & (pr[Kc] == pr[k0][:, None])
    inposs = M["tclk"][Kc] <= t_end[:, None] + CONTROL.time_tol_s
    sg = np.array([tracking.attack_sign(M, a, p) for a, p in zip(team, per)])
    isA = M["team_of"][None, :] == team[:, None]
    outf = ~M["gk_of"][None, :]
    Z = {k: np.full((n, nf + 1), np.nan) for k in ("na", "no", "bz", "bd", "by", "line")}
    for f in range(nf + 1):
        Pf, b = P[Kc[:, f]], bxy[Kc[:, f]]
        d, y = half - Pf[..., 0] * sg[:, None], Pf[..., 1] * sg[:, None]
        bd, by = half - b[:, 0] * sg, b[:, 1] * sg
        pres = np.isfinite(d)
        dist = np.hypot(d - bd[:, None], y - by[:, None])
        Z["na"][:, f] = np.where(pres & isA, dist, np.inf).min(1)
        Z["no"][:, f] = np.where(pres & ~isA, dist, np.inf).min(1)
        low = np.sort(np.where(pres & ~isA & outf, d, np.inf), 1)[:, :GRAPH.line_defenders]
        ok = np.isfinite(low)
        Z["line"][:, f] = np.where(ok.any(1), np.where(ok, low, 0.0).sum(1) / np.maximum(ok.sum(1), 1), np.nan)
        Z["bz"][:, f], Z["bd"][:, f], Z["by"][:, f] = M["bz"][Kc[:, f]], bd, by
    cnt = there & inposs
    cnt[:, 0] = False
    with np.errstate(invalid="ignore"):
        ctrl = np.isfinite(Z["bd"]) & (Z["na"] <= CONTROL.break_radius_m) & (Z["na"] < Z["no"]) & (Z["bz"] <= CONTROL.break_ball_height_m)
        place = in_box(Z["bd"], Z["by"], cfg) | (Z["bd"] < Z["line"])
    clean, already = (ctrl & place & cnt).any(1), place[:, 0]
    bd32, by32 = Z["bd"][:, 0].astype(np.float32).astype(float), Z["by"][:, 0].astype(np.float32).astype(float)
    return pd.DataFrame({"tau0": M["tclk"][k0].astype(float), "bd": bd32, "by": by32, "zone": zone_of(bd32, by32).astype("int64"), "clean": clean,
                         "already": already, "filtered": ~already, "brk": np.where(already, np.nan, clean.astype(float))}, index=D.index)
