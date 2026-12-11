"""The decisions: every attempted action against a set low block that is still low at its decision second (config.population).

Three steps, in this order:
  1. actions(): every on-ball action (config.events.actions) of the attacking side in an attack's possession and period,
     before and after the set, with the event and tracking facts below; in_attack = from the set to the attack's end
     + event_tolerance_s. An attempt is an in-attack Pass, Carry, Dribble or Shot; its kind is cross (a pass the provider
     marks as a cross), pass, carry, take-on or shot.
  2. candidates(): the attempts whose decision second has a readout row (lowblock.low_block.readout) and is still low there.
     The decision time t_dec is the tracked release for passes and crosses (the event start when none is found) and the event
     start otherwise; the decision second is k_dec = floor(t_dec - t_set). A pass whose tracked release comes before the set
     has no decision second (k_dec < 0): a release before the block is set is not a decision against a set block, and it is
     dropped here (with the other attempts whose second has no readout row).
     The option typing (lowblock.options.classify) gives each candidate its pattern (pattern_B).
  3. decisions(candidates, patterns):
     - a carry is absorbed into its player's play when it is typed keep and he releases the ball (pass, shot or take-on)
       later in the same spell, or when it lasts under short_carry_s and the next action of the spell is a pass;
     - one dribble per spell: the carries and take-ons left in a spell form one decision when any of them is a dribble
       pattern (config.population.dribble_patterns); it keeps the first one's key, times and facts (first by start time,
       then event index) and takes the first pattern it holds in that order (take-on, carry into the box, carry into the block);
     - decisions are the actions left with one of the nine options' patterns (config.TYPING.names gives option_typed, the
       option the typing's pattern names; the final option label comes from the labels layer) whose decision frame (the
       frame nearest t_dec) is no later than span_tol_s after the attack's end, unless it is the attack's first action (the
       first decision frame of the attack's actions left after the merge).
     The low-block periods (lowblock.low_block.periods) add no decision and drop none: every decision's second is still
     low, so it lies inside a period. They give the score at the period's start (score_diff).

A spell is a run of consecutive in-attack actions (all action types) of one player inside a possession; a pass, shot,
miscontrol or dispossession ends it (config.events.spell_ends).

Keys. The key of a decision is (sb_match_id, period, ev_index), the provider's event index of its event; a merged dribble
keeps its first action's. The attempt key (group, attempt_id) numbers the attempts of each season group
(config.population.groups) in season, match, period, possession, start time and event-index order; the model and analysis
layers join on it.

actions() columns (one row per action; times in s on the tracking clock from the start of the period; places in m in the
attacking team's frame: depth = distance from the goal line attacked, along the length; lateral = across, in the tracking
provider's y times the team's attacking sign; rows are frame rows of lowblock.tracking.read_match's 5 Hz arrays):
  season, sb_match_id, period, ev_index   the key (ev_index: the event provider's `index`)
  possession, team_id, opp_id             the attack's possession number, attacking and defending team (provider ids)
  t_set, t_end                            the attack's set and end (lowblock.low_block.attacks)
  type                                    provider type: Pass, Carry, Dribble, Shot, Miscontrol, Dispossessed
  kind                                    cross, pass, carry, take-on, shot; empty for Miscontrol and Dispossessed
  in_attack                               t_set <= t0 <= t_end + event_tolerance_s
  player_id, recipient_id                 the actor and the pass's recipient (provider ids; -1 when missing)
  pslot, rslot                            their player columns in read_match's arrays (-1 when not on the tape in the match)
  completed                               a pass with no outcome (= completed); True for every other type
  cross, cut_back                         the provider's cross and cut-back marks (passes)
  height                                  the provider's pass height name (passes)
  sb_x, sb_y                              the event's start on the provider grid (config.TYPING.grid; the actor's team attacking +x)
  sb_ex, sb_ey                            its end on that grid: the pass end for passes, the carry end for carries
  Lp, Wp                                  pitch length and width (m)
  t0                                      event start (the event's time on the tracking clock)
  t1                                      event end: t0 + its duration (missing = 0, clipped to config.events.max_duration_s)
  t_rec                                   reception: for a completed pass with a recipient, the first receipt event of the
                                          recipient in [t0 - receipt_window_s[0], t1 + receipt_window_s[1]]; else t1
  since_set                               t0 - t_set
  k0, k1                                  the frames nearest t0 and t1
  b0d, b0y                                the ball at k0 (event start)
  b1d, b1y                                the ball at k1 (event end)
  p0d, p0y                                the actor at k0 (missing when he is off the tape there)
  rel_shift, k_rel                        passes: the tracked release minus t0 (a multiple of 0.2 s) and its frame: the first
                                          frame from k0 - release_scan_frames to k0 + release_scan_frames, consecutive with
                                          the next one, from which the ball moves release_away_m or more away from the
                                          passer over the next 0.2 s (away from where it was, when the passer is off the
                                          tape at either frame); missing / -1 when none
  t_dec, k_dec                            decision time (t0 + rel_shift for passes and crosses with a release, else t0) and
                                          its second since the set, floor(t_dec - t_set)
  readout, still_low                      the decision second has a readout row (the ball on the tape) / and is still low
  period_start                            the first second of the low-block period that holds the decision second (-1: none)
  score_diff                              the attacking team's score (lowblock.events.score) at that period's start
  row_dec, tau_dec                        the strike frame: the frame nearest t_dec, and its clock (the model's decision
                                          frame steps back from it: lowblock.frame)
  actor_on_tape                           the actor is on the tape at the strike frame and plays for the attacking team
  spell                                   the action's spell (numbered within the match; in-attack actions only, else -1)
  next_type                               the type of the next action in the spell (empty when last)
  later_release                           a pass, shot or take-on follows in the spell
"""
import numpy as np
import pandas as pd

from lowblock.config import DEFAULT, EVENTS, POPULATION, TYPING
from lowblock.events import score
from lowblock.tracking import attack_sign, frames_at, step

KEY = ["sb_match_id", "period", "ev_index"]
ATTEMPT_KEY = ["group", "attempt_id"]


def _step(M, k, n, cfg=DEFAULT):
    """Frame rows k + n where that row is the model frame n x 0.2 s away in the same period, else -1."""
    fr, per = M["fr"], M["per"]
    j = k + n
    jc = np.clip(j, 0, len(fr) - 1)
    ok = (j >= 0) & (j < len(fr)) & (per[jc] == per[k]) & (fr[jc] - fr[k] == step(cfg) * n)
    return np.where(ok, jc, -1)


def release(M, k0, pslot, pop=POPULATION, cfg=DEFAULT):
    """The tracked release of passes started at frame rows k0 [n] by players in columns pslot [n]: (row, or -1)."""
    P, bxy = M["P"], M["bxy"]
    kr = np.full(len(k0), -1)
    open_ = np.ones(len(k0), bool)
    for n in range(-pop.release_scan_frames, pop.release_scan_frames + 1):
        kc, kc1 = _step(M, k0, n, cfg), _step(M, k0, n + 1, cfg)
        c, c1 = np.clip(kc, 0, None), np.clip(kc1, 0, None)
        ball_ok = (kc >= 0) & (kc1 >= 0) & ~np.isnan(bxy[c]).any(1) & ~np.isnan(bxy[c1]).any(1)
        ps = np.clip(pslot, 0, None)
        q0, q1 = P[c, ps], P[c1, ps]
        passer = (pslot >= 0) & ~np.isnan(q0).any(1) & ~np.isnan(q1).any(1)
        gap0 = np.hypot(*(bxy[c] - q0).T)
        gap1 = np.hypot(*(bxy[c1] - q1).T)
        moved = np.hypot(*(bxy[c1] - bxy[c]).T)
        with np.errstate(invalid="ignore"):
            away = np.where(passer, gap1 - gap0 >= pop.release_away_m, moved >= pop.release_away_m)
        hit = open_ & ball_ok & away
        kr[hit] = kc[hit]
        open_ &= ~hit
    return kr


def _slot(pids, ids):
    """Column of each provider id in pids (sorted), -1 when absent or missing."""
    ids = np.asarray(ids, float)
    ok = np.isfinite(ids)
    q = np.where(ok, ids, -1).astype("int64")
    i = np.clip(np.searchsorted(pids, q), 0, len(pids) - 1)
    return np.where(ok & (pids[i] == q), i, -1)


def actions(M, feed, ev, att, rd, season, cfg=DEFAULT, ev_cfg=EVENTS, pop=POPULATION):
    """The match's actions (see the module notes for the columns). M: lowblock.tracking.read_match; feed:
    lowblock.low_block.read_feed; ev: events on the tracking clock (lowblock.events.on_clock); att: lowblock.low_block.attacks;
    rd: lowblock.low_block.periods(lowblock.low_block.readout(...))."""
    cols = ["possession", "period", "team_id", "opp_id", "t_set", "t_end"]
    E = ev.merge(att[cols], on=["possession", "period", "team_id"], how="inner")
    E = E[E.type_name.isin(ev_cfg.actions)].sort_values(["period", "t", "index"]).reset_index(drop=True)
    is_pass = E.type_name.eq("Pass")
    kind = E.type_name.map(dict(ev_cfg.kinds)).fillna("")
    cross = E.pass_cross.astype(str).eq("True")
    t0 = E.tt.to_numpy(float)
    t1 = (E.tt + E.dur).to_numpy(float)
    A = pd.DataFrame({"season": str(season), "sb_match_id": feed["sb_match_id"], "period": E.period.to_numpy(int), "ev_index": E["index"].to_numpy("int64"),
                      "possession": E.possession.to_numpy("int64"), "team_id": E.team_id.to_numpy("int64"), "opp_id": E.opp_id.to_numpy("int64"),
                      "t_set": E.t_set.to_numpy(float), "t_end": E.t_end.to_numpy(float), "type": E.type_name.to_numpy(object),
                      "kind": np.where(is_pass & cross, ev_cfg.cross_kind, kind)})
    A["in_attack"] = (A.t_set <= t0) & (t0 <= A.t_end + cfg.low_block.event_tolerance_s)
    A["player_id"] = E.player_id.fillna(-1).astype(float).astype("int64").to_numpy()
    A["recipient_id"] = E.pass_recipient_id.fillna(-1).astype(float).astype("int64").to_numpy()
    A["pslot"], A["rslot"] = _slot(M["pids"], E.player_id), _slot(M["pids"], E.pass_recipient_id)
    A["completed"] = ~is_pass.to_numpy() | E.pass_outcome_name.isna().to_numpy()
    A["cross"], A["cut_back"] = cross.to_numpy(), E.pass_cut_back.astype(str).eq("True").to_numpy()
    A["height"] = E.pass_height_name.to_numpy(object)
    A["sb_x"], A["sb_y"] = E.location_x.to_numpy(float), E.location_y.to_numpy(float)
    A["sb_ex"] = np.where(is_pass, E.pass_end_location_x, E.carry_end_location_x).astype(float)
    A["sb_ey"] = np.where(is_pass, E.pass_end_location_y, E.carry_end_location_y).astype(float)
    A["Lp"], A["Wp"] = feed["length"], feed["width"]
    A["t0"], A["t1"] = t0, t1
    A["t_rec"] = _receptions(ev, A, ev_cfg, pop)
    A["since_set"] = t0 - A.t_set.to_numpy(float)
    k0, k1 = np.full(len(A), -1), np.full(len(A), -1)
    for p, ix in A.groupby("period").indices.items():
        k0[ix], k1[ix] = frames_at(M, p, t0[ix]), frames_at(M, p, t1[ix])
    A["k0"], A["k1"] = k0, k1
    sg = np.array([attack_sign(M, a, p) for a, p in zip(A.team_id, A.period)])
    half, bxy, P = M["half"], M["bxy"], M["P"]
    A["b0d"], A["b0y"] = half - bxy[k0, 0] * sg, bxy[k0, 1] * sg
    A["b1d"], A["b1y"] = half - bxy[k1, 0] * sg, bxy[k1, 1] * sg
    ps = A.pslot.to_numpy()
    q = P[k0, np.clip(ps, 0, None)] * sg[:, None]
    there = (ps >= 0) & ~np.isnan(q[:, 0])
    A["p0d"], A["p0y"] = np.where(there, half - q[:, 0], np.nan), np.where(there, q[:, 1], np.nan)
    kr = np.where(is_pass, release(M, k0, ps, pop, cfg), -1)
    A["k_rel"] = kr
    A["rel_shift"] = np.where(kr >= 0, cfg.frames.dt * (kr - k0), np.nan)
    passes = A.kind.isin(["pass", ev_cfg.cross_kind]).to_numpy()
    A["t_dec"] = t0 + np.where(passes, np.nan_to_num(A.rel_shift.to_numpy(), nan=0.0), 0.0)
    A["k_dec"] = np.floor(A.t_dec - (A.t0 - A.since_set)).astype("int64")
    R = rd[rd.ball.astype(bool)][["possession", "k", "still_low", "period_start"]].rename(columns={"k": "k_dec"})
    A = A.merge(R, on=["possession", "k_dec"], how="left", validate="many_to_one")
    A["readout"] = A.still_low.notna()
    A["still_low"] = A.still_low.fillna(False).astype(bool)
    A["period_start"] = A.period_start.fillna(-1).astype("int64")
    inp = A.period_start.to_numpy() >= 0
    A["score_diff"] = np.nan
    if inp.any():
        q = A[inp]
        A.loc[inp, "score_diff"] = score(ev, q.team_id.to_numpy(), q.period.to_numpy(), q.t_set.to_numpy(float) + q.period_start.to_numpy())
    row = np.full(len(A), -1)
    for p, ix in A.groupby("period").indices.items():
        row[ix] = frames_at(M, p, A.t_dec.to_numpy(float)[ix])
    A["row_dec"], A["tau_dec"] = row, M["tclk"][row]
    ps = A.pslot.to_numpy()
    A["actor_on_tape"] = (ps >= 0) & ~np.isnan(P[row, np.clip(ps, 0, None), 0]) & (M["team_of"][np.clip(ps, 0, None)] == A.team_id.to_numpy())
    return _spells(A, ev_cfg)


def _receptions(ev, A, ev_cfg, pop):
    """t_rec per action (see the module notes)."""
    t_rec = A.t1.to_numpy(float).copy()
    want = (A.type.eq("Pass") & A.completed & (A.recipient_id >= 0)).to_numpy()
    if not want.any():
        return t_rec
    rc = ev[ev.type_name.eq(ev_cfg.receipt) & ev.player_id.notna()].reset_index(drop=True)
    rc = rc.assign(order=np.arange(len(rc)), player=rc.player_id.astype(float).astype("int64"))[["order", "possession", "period", "team_id", "player", "tt"]]
    Q = A.loc[want, ["possession", "period", "team_id", "recipient_id", "t0", "t1"]].reset_index()
    X = Q.merge(rc, left_on=["possession", "period", "team_id", "recipient_id"], right_on=["possession", "period", "team_id", "player"])
    lo, hi = pop.receipt_window_s
    X = X[(X.tt >= X.t0 - lo) & (X.tt <= X.t1 + hi)].sort_values("order").drop_duplicates("index")
    t_rec[X["index"].to_numpy()] = X.tt.to_numpy(float)
    return t_rec


def _spells(A, ev_cfg):
    """Spells of the in-attack actions (see the module notes)."""
    A = A.copy()
    S = A[A.in_attack].sort_values(["period", "possession", "t0", "ev_index"])
    g = S.groupby(["period", "possession"], sort=False)
    prev_player, prev_type = g.player_id.shift(1), g.type.shift(1)
    new = prev_player.isna() | (prev_player != S.player_id) | prev_type.isin(ev_cfg.spell_ends)
    spell = pd.Series(np.cumsum(new.to_numpy()), index=S.index)
    same_next = spell.shift(-1) == spell
    nxt = pd.Series(np.where(same_next, g.type.shift(-1), ""), index=S.index)
    rel = S.type.isin(ev_cfg.releases).astype(int)
    later = (rel[::-1].groupby(spell[::-1]).cumsum()[::-1] - rel) > 0
    A["spell"] = spell.reindex(A.index).fillna(-1).astype("int64")
    A["next_type"] = nxt.reindex(A.index).fillna("")
    A["later_release"] = later.reindex(A.index).fillna(False).astype(bool)
    return A


def attempt_ids(A, pop=POPULATION):
    """The attempt key: group and attempt_id of every attempt (in-attack action with a kind); -1 / '' for other actions."""
    A = A.copy()
    group = {s: g for g, ss in pop.groups for s in ss}
    A["group"] = A.season.map(group).fillna("")
    A["attempt_id"] = -1
    att = A.in_attack & A.kind.ne("")
    for g, q in A[att].groupby("group"):
        o = q.sort_values(["season", "sb_match_id", "period", "possession", "t0", "ev_index"]).index
        A.loc[o, "attempt_id"] = np.arange(len(o))
    return A


def candidates(A):
    """The attempts still low at their decision second (step 2 of the module notes)."""
    return A[A.in_attack & A.kind.ne("") & A.readout & A.still_low].reset_index(drop=True)


def merged(C, patterns, pop=POPULATION):
    """Step 3 up to the dribble merge: the candidates left after carry absorption and the merge, with pattern_B (the merged
    dribble's). C: candidates(); patterns: the stable key and pattern_B of every candidate (more rows are ignored)."""
    D = C.merge(patterns[KEY + ["pattern_B"]], on=KEY, how="left", validate="one_to_one")
    if D.pattern_B.isna().any():
        raise ValueError("a candidate has no pattern")
    carry = D.kind.eq("carry")
    absorbed = (carry & D.pattern_B.eq(pop.keep_pattern) & D.later_release) | \
        (carry & ((D.t1 - D.t0) < pop.short_carry_s) & D.next_type.eq("Pass"))
    D = D[~absorbed].sort_values(["sb_match_id", "spell", "t0", "ev_index"]).reset_index(drop=True)
    run = ["sb_match_id", "spell"]
    ck = D.kind.isin(["carry", "take-on"])
    rank = {p: i for i, p in enumerate(pop.dribble_patterns)}
    has = D[ck].groupby(run).pattern_B.transform(lambda s: s.isin(pop.dribble_patterns).any())
    in_run = pd.Series(False, index=D.index)
    in_run[has.index] = has.to_numpy(bool)
    R = D[in_run]
    first = R.groupby(run).head(1).index
    best = R.assign(r=R.pattern_B.map(rank).fillna(len(rank))).sort_values(run + ["r"]).groupby(run).head(1).set_index(run).pattern_B
    D.loc[first, "pattern_B"] = best.reindex(pd.MultiIndex.from_frame(D.loc[first, run])).to_numpy()
    return D[~(in_run & ~D.index.isin(first))].reset_index(drop=True)


def decisions(C, patterns, pop=POPULATION, typing=TYPING):
    """Step 3 of the module notes: the decisions, with pattern_B and option_typed (the option of config.OPTIONS that the
    typing's pattern names; it defines the decisions, and the final option label comes from the labels layer)."""
    D = merged(C, patterns, pop)
    attack = ["season", "sb_match_id", "possession", "period", "team_id"]
    t_first = D.groupby(attack).tau_dec.transform("min")
    D["option_typed"] = D.pattern_B.map(dict(typing.names))
    keep = D.option_typed.notna() & (D.tau_dec <= np.maximum(D.t_end, t_first) + pop.span_tol_s)
    return D[keep].reset_index(drop=True)


def identity(D, pop=POPULATION):
    """The decision table's identity and timing columns: the keys, season, match, period, possession, team_id, opp_id, t_dec,
    minute, since_set, score_diff, kind, player_id and pid (the actor when he is on the tape at the strike frame, else
    missing), pattern_B and option_typed (the final option label comes from the labels layer). lowblock.context adds the match
    context."""
    out = D[ATTEMPT_KEY + ["season"] + KEY + ["possession", "team_id", "opp_id", "t_dec", "since_set", "score_diff", "kind", "player_id", "pattern_B",
                                         "option_typed"]].copy()
    out["minute"] = D.t_dec / 60 + pop.period_minutes * (D.period - 1)
    out["pid"] = np.where(D.actor_on_tape, D.player_id.astype(float), np.nan)
    return out.sort_values(["season", "sb_match_id", "period", "t_dec", "ev_index"]).reset_index(drop=True)
