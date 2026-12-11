"""Tests of the label layer (option typing, outcomes, block geometry, realised targets, pass-run links) on SYNTHETIC data
only. CPU. Runs under pytest, or on its own with PYTHONPATH=src."""
import numpy as np
import pandas as pd

from lowblock import geometry, links, options, outcomes, runs, targets
from lowblock.config import OPTIONS

HALF = 52.5
K = {o: i for i, o in enumerate(OPTIONS)}


def match(n=40):
    """One period at 5 Hz; team 1 (home) attacks +x, so depth = 52.5 - x. Team 2's outfield: a back four at depth 8, a midfield
    four at depth 20, two forwards at depth 40; its goalkeeper (column 11) at depth 1. Team 1: goalkeeper (column 0) far back,
    a passer (5), a carrier (6), a target (7) at depth 15 just off the axis, a team-mate (8) at depth 15 wide of the cone."""
    P = np.full((n, 22, 2), np.nan)
    P[:, 0] = (-50.0, 0.0)
    P[:, 1:5] = np.c_[np.full(4, 2.5), [-20.0, -10.0, 10.0, 20.0]][None]
    P[:, 5] = (22.5, 0.0)
    P[:, 6] = (20.0, -20.0)
    f = np.arange(n)
    P[15:21, 6, 0] = 20.0 + (f[15:21] - 15)
    P[21:, 6, 0] = 25.0
    P[:, 7], P[:, 8] = (37.5, 1.0), (37.5, 10.0)
    P[:, 9:11] = (2.5, 30.0)
    P[:, 11] = (51.5, 0.0)
    P[:, 12:16] = np.c_[np.full(4, 44.5), [-15.0, -5.0, 5.0, 15.0]][None]
    P[:, 16:20] = np.c_[np.full(4, 32.5), [-15.0, -5.0, 5.0, 15.0]][None]
    P[:, 20:22] = np.c_[np.full(2, 12.5), [-10.0, 10.0]][None]
    bxy = np.tile([22.5, 0.0], (n, 1))
    bxy[6], bxy[7:13] = (25.5, 0.0), (28.5, 0.0)
    bxy[13:] = (20.0, -20.0)
    bxy[15:21, 0] = 20.0 + (f[15:21] - 15)
    bxy[21:, 0] = 25.0
    return {"fr": 5 * f, "per": np.ones(n, int), "tclk": 0.2 * f, "bxy": bxy, "bz": np.zeros(n), "P": P, "pids": np.arange(22) + 100,
            "team_of": np.r_[np.full(11, 1), np.full(11, 2)], "gk_of": np.isin(f[:22], [0, 11]), "pidx": {1: f}, "half": HALF, "home": 1, "dirp": {1: True}}


def actions(rows):
    base = {"season": "20242025", "sb_match_id": 1, "period": 1, "possession": 1, "team_id": 1, "opp_id": 2, "in_attack": True, "k_rel": -1, "pslot": -1}
    return pd.DataFrame([{**base, **r} for r in rows])


def test_lines():
    assert options.lines(np.array([5.0, 6, 7, 20, 21])) is None
    b, m, back = options.lines(np.array([5.0, 6, 7, 20, 21, 22, 23]))
    assert (b, m) == (6.0, 21.5) and back.sum() == 3
    b, m, _ = options.lines(np.array([5.0, 15, 16, 17, 18, 30]))      # the 10 m gap would leave one player behind: not allowed
    assert b == 12.0 and abs(m - 65 / 3) < 1e-12


def test_measure_lines_banks_target_and_carry():
    M = match()
    A = actions([{"ev_index": 1, "type": "Pass", "k0": 4, "k_rel": 5, "t0": 0.8, "t_rec": 1.4, "pslot": 5},
                 {"ev_index": 2, "type": "Carry", "k0": 15, "t0": 3.0, "t_rec": 4.0, "pslot": 6},
                 {"ev_index": 3, "type": "Pass", "k0": 4, "k_rel": -1, "t0": 0.8, "t_rec": 0.8, "pslot": 5},
                 {"ev_index": 4, "type": "Shot", "k0": 4, "t0": 0.8, "t_rec": 0.8, "pslot": 5}])
    G = options.measure(M, A)
    assert G.has_lines.all() and (G.back_d == 8.0).all() and (G.mid_d == 20.0).all()
    assert (G.back8s == 8.0).all() and (G.mid8s == 20.0).all() and (G.ylo8r == -15.0).all() and (G.yhi8r == 15.0).all()
    p = G.iloc[0]
    assert p.blocked == 0 and p.dir_ok == 1 and abs(p.v0 - 15.0) < 1e-12 and (p.u_d, p.u_y) == (-1.0, 0.0) and p.z04 == 0.0
    assert p.tgt_slot == 7 and abs(p.int_d - 15.0) < 1e-9 and abs(p.int_y - 1.0) < 1e-9          # column 8 is outside the 15 degree cone
    c = G.iloc[1]
    assert (c.c1_dd, c.c1_dy, c.proj_d, c.proj_y) == (-5.0, 0.0, 22.5, -20.0)
    assert G.iloc[2].blocked == 1 and G.iloc[2].dir_ok == 0 and np.isnan(G.iloc[2].tgt_slot)       # no tracked release
    assert np.isnan(G.iloc[3][["blocked", "c1_dd", "int_d"]].astype(float)).all()
    gk = {**M, "gk_of": np.zeros(22, bool)}                                                         # the keeper counted as outfield
    assert options.measure(gk, A.iloc[:1]).back8s.iloc[0] != 8.0


def table(rows):
    base = {"season": "20242025", "sb_match_id": 1, "period": 1, "possession": 1, "team_id": 1, "type": "Pass", "height": "Ground Pass", "cross": False,
            "cut_back": False, "completed": False, "sb_x": 60.0, "sb_y": 40.0, "Lp": 105.0, "Wp": 68.0, "has_lines": True, "b0d": 30.0, "b0y": 0.0,
            "mid_d": 25.0, "back_d": 12.0, "mid8s": 25.0, "back8s": 12.0, "prev_between": False, "since_rec": np.nan}
    return pd.DataFrame([{**base, **r} for r in rows])


def test_rule_list():
    rows = [({}, 8.0, 0.0, "behind_ground"), ({"height": "High Pass"}, 8.0, 0.0, "over_top"), ({}, 18.0, 10.0, "pocket"), ({}, 18.0, 25.0, "outside"),
            ({"b0y": -10.0}, 30.0, 15.0, "switch"), ({}, 33.0, 3.0, "keep"), ({"cross": True}, 8.0, 0.0, "low_cross"),
            ({"cross": True, "height": "High Pass", "sb_x": 100.0}, 8.0, 0.0, "cross_deep"), ({"cross": True, "height": "High Pass", "sb_x": 110.0}, 8.0, 0.0, "cross_byline"),
            ({}, np.nan, np.nan, "unclear"), ({"type": "Carry"}, 22.0, 0.0, "carry_in"), ({"type": "Shot", "sb_x": 90.0}, np.nan, np.nan, "shot_range"),
            ({"type": "Shot", "sb_x": 110.0}, np.nan, np.nan, "shot_in_box"), ({"b0d": 20.0, "prev_between": True, "since_rec": 1.5}, 30.0, 0.0, "lay_off"),
            ({}, 24.0, 0.0, "near_line"), ({"type": "Dribble"}, np.nan, np.nan, "take_on")]
    E = table([r for r, *_ in rows])
    d, y = np.array([r[1] for r in rows]), np.array([r[2] for r in rows])
    combo, drop = np.zeros(len(E), bool), np.zeros(len(E), bool)
    pat = options.rules(E, d, y, np.abs(y), np.isfinite(d) & np.isfinite(y), combo, drop)
    assert list(pat) == [r[3] for r in rows]
    combo[2], drop[5] = True, True                                       # a combination precedes pocket; a drop precedes keep
    pat = options.rules(E, d, y, np.abs(y), np.isfinite(d) & np.isfinite(y), combo, drop)
    assert pat[2] == "combination" and pat[5] == "to_drop"
    assert list(options.option_index(["behind_ground", "over_top", "keep", "near_line", "carry_box", "cross_deep"])) == [K["in behind"], K["in behind"], K["recycle"], -1, K["carry"], K["lofted cross"]]


def test_history_and_combination():
    R = pd.DataFrame({"season": "20242025", "sb_match_id": 1, "period": 1, "possession": 1, "type": ["Pass", "Pass", "Carry", "Pass"], "completed": True,
                      "player_id": [1, 2, 2, 3], "recipient_id": [2, 1, -1, -1], "t0": [10.0, 12.0, 15.0, 12.0], "t_rec": [11.0, 13.0, 15.5, 12.5],
                      "b1d": [18.0, 30.0, 20.0, 30.0], "b1y": [5.0, 0.0, 0.0, 0.0], "mid8r": 25.0, "back8r": 12.0, "ylo8r": -15.0, "yhi8r": 15.0})
    pb, sr = options.history(R)
    assert pb.tolist() == [False, True, False, False] and sr[1] == 1.0 and np.isnan(sr[2]) and np.isnan(sr[3])
    pb, sr = options.history(R.iloc[:2].assign(player_id=[1.0, np.nan], recipient_id=[np.nan, 1.0]))
    assert pb.tolist() == [False, False] and np.isnan(sr).all()               # a reception counts only with both ids known
    E = pd.DataFrame({"season": "20242025", "sb_match_id": 1, "period": 1, "possession": 1, "type": "Pass", "completed": [True, True], "player_id": [1, 2],
                      "recipient_id": [2, 1], "t0": [10.0, 12.0], "t_rec": [11.0, 13.0], "pslot": [5, 7], "p0d": [30.0, 28.0], "b0d": [30.0, 28.0], "b1d": [28.0, 30.0],
                      "tgt_slot": [7.0, 5.0], "has_lines": True, "mid_d": 25.0, "back_d": 12.0, "back8s": 12.0, "mid8s": 25.0})
    assert options.combination(E, np.array([28.0, 26.0]), np.array([True, True])).tolist() == [False, True]      # a one-two
    assert options.combination(E, np.array([28.0, 28.0]), np.array([True, True])).tolist() == [False, False]     # not 3 m nearer goal
    blank = E.assign(player_id=[1.0, np.nan], recipient_id=[np.nan, 1.0])
    assert options.combination(blank, np.array([28.0, 26.0]), np.array([True, True])).tolist() == [False, False]  # two missing ids: not one player


def test_drop_runs_and_to_drop():
    n = 40
    M = match(n)
    f = np.arange(n)
    M["bxy"] = np.tile([HALF - 35.0, 0.0], (n, 1))                       # the ball at depth 35 with team-mate 6 on it
    M["P"][:, 6] = M["bxy"]
    M["P"][:, 12:16, 0], M["P"][:, 16:20, 0] = HALF - 8.0, HALF - 18.0
    d = np.full(n, 18.0)
    d[11:20] = 18.0 + (f[11:20] - 10)
    d[20:] = 28.0
    M["P"][:, 7] = np.c_[HALF - d, np.full(n, 5.0)]                     # column 7 drops off the midfield line towards the ball
    att = pd.DataFrame({"sb_match_id": [1], "team_id": [1], "opp_id": [2], "period": [1], "possession": [1], "t_set": [1.0], "t_end": [6.0]})
    M["poss"] = np.ones(n, int)
    D = runs.drop_runs(M, att)
    assert len(D) == 1 and D.slot.iloc[0] == 7 and abs(D.abs_s.iloc[0] - 2.2) < 1e-9 and abs(D.abs_e.iloc[0] - 3.8) < 1e-9
    E = pd.DataFrame({"sb_match_id": 1, "team_id": 1, "period": [1, 1, 1, 2], "type": "Pass", "tgt_slot": [7.0, 7.0, 8.0, 7.0], "t0": [2.1, 4.5, 3.0, 2.1]})
    assert options.to_drop(E, D).tolist() == [True, False, False, False]     # the last pass is in the other period
    late = att.assign(t_set=3.0)                                         # the run starts before the set: read only while team 1 has the ball
    assert len(runs.drop_runs(M, late)) == 1 and len(runs.drop_runs({**M, "poss": np.r_[np.full(15, 2), np.ones(n - 15, int)]}, late)) == 0


def labelled(rows):
    """An attempt table typed as options.attempts leaves it (ends B, no combination or drop flags)."""
    blank = {"t0": 10.0, "t_rec": 12.0, "b1d": 40.0, "b1y": 0.0, "sb_ex": 60.0, "sb_ey": 40.0, "int_d": np.nan, "int_y": np.nan, "proj_d": np.nan, "proj_y": np.nan,
             "blocked": np.nan, "dir_ok": np.nan, "v0": np.nan, "u_d": np.nan, "u_y": np.nan, "z04": np.nan, "c1_dd": np.nan, "c1_dy": np.nan}
    E = table([{**blank, **r} for r in rows])
    E["ev_index"] = np.arange(len(E))
    _, _, _, eB_d, eB_y, eB_ay = options.ends(E)
    E["eB_d"], E["eB_y"], E["eB_ay"], E["hasB"] = eB_d, eB_y, eB_ay, np.isfinite(eB_d) & np.isfinite(eB_y)
    E["combo"], E["dropping"] = False, False
    return E


def test_deceleration_and_aim_rule():
    ground = {"completed": True, "blocked": 0.0, "dir_ok": 1.0, "v0": 14.0, "t0": 10.0, "t_rec": 12.0, "b0d": 30.0, "b0y": 0.0, "b1d": 10.0, "b1y": 0.0}
    E = labelled([ground, {**ground, "v0": 16.0}, {**ground, "cross": True, "v0": 50.0}, {**ground, "height": "High Pass", "v0": 50.0}, {**ground, "blocked": 1.0, "v0": 50.0},
                  {"blocked": 0.0, "dir_ok": 1.0, "v0": 15.0, "u_d": -1.0, "u_y": 0.0, "sb_ex": 70.0},
                  {"blocked": 0.0, "dir_ok": 1.0, "v0": 15.0, "u_d": -1.0, "u_y": 0.0, "sb_ex": 70.0, "int_d": 26.0, "int_y": 0.0},
                  {"blocked": 0.0, "dir_ok": 1.0, "v0": 15.0, "u_d": -1.0, "u_y": 0.0, "sb_ex": 70.0}])
    a = options.deceleration(E)
    assert a == 5.0                                                     # median of 4 and 6; crosses, lofted and blocked passes left out
    D = E.iloc[5:][options.KEY].assign(k_v2=K["recycle"], moved=[False, False, True])
    after = options.aim_labels(E, D, a)
    assert after.tolist() == [K["in behind"], K["recycle"], K["recycle"]]     # stop at 30 - 15^2 / 10 = 7.5; a runner short of the line; moved
    other = options.aim_labels(E, D.assign(k_v2=[K["switch"], K["recycle"], K["recycle"]]), a)
    assert other.tolist() == [K["switch"], K["recycle"], K["recycle"]]        # only a pass whose option is recycle is labelled in behind


def test_stopped_carries():
    base = {"type": "Carry", "completed": True, "t0": 10.0, "b0d": 30.0, "b0y": 0.0, "c1_dd": -2.0, "c1_dy": 0.0, "proj_d": 26.0, "proj_y": 0.0}
    E = labelled([{**base, "t_rec": 10.6}, {**base, "t_rec": 10.6}, {**base, "t_rec": 12.0, "c1_dd": -3.0}, {**base, "t_rec": 12.0, "c1_dd": -4.0004},
                  {**base, "t_rec": 12.0, "c1_dd": -5.0}])
    D = E[options.KEY].assign(kind="carry", turnover=[1.0, 0.0, 0.0, 0.0, 0.0], attack_end_s=[1.0, 1.0, 9.0, 9.0, 9.0])
    before = np.array([K["recycle"], K["recycle"], K["carry"], K["carry"], K["carry"]])
    v = options.carry_floor(E, D, before)
    assert v == 4.0004                                                  # the median itself, not rounded
    final = options.carry_labels(E, D, before, v)
    assert final.tolist() == [K["carry"], K["recycle"], K["carry"], K["carry"], K["carry"]]  # 30 - 2 x 4.0004 is beyond the midfield line - 2 m
    M = match(50)
    assert options.attack_end_s(M, np.array([1, 1]), np.array([2.0, 2.0]), np.array([3.0, 100.0])).tolist()[0] == 0.2 * 6
    assert np.isinf(options.attack_end_s(M, np.array([1]), np.array([2.0]), np.array([100.0]))[0])
    M2 = {**M, "per": np.r_[np.ones(10, int), np.full(40, 2)], "tclk": np.r_[0.2 * np.arange(10), 50.0 + 0.2 * np.arange(40)]}
    assert np.isinf(options.attack_end_s(M2, np.array([1]), np.array([1.0]), np.array([1.8]))[0])        # the next period's frames are not read


def test_cross_relabel():
    acts = pd.DataFrame({"season": "20242025", "sb_match_id": 1, "period": [1, 1, 1, 1, 2], "ev_index": [1, 2, 3, 4, 5], "team_id": 1, "kind": "pass",
                         "t_dec": [10.0, 20.0, 30.0, 40.0, 5.0]})
    imp = pd.DataFrame({"season": "20242025", "sb_match_id": 1, "sb_team_id": 1, "period_id": [1, 1, 1, 1, 2], "action_type": "PASS",
                        "game_time_in_sec": [13.0, 23.0, 33.0, 43.0, 10008.0], "action": ["PASS", "LOW_CROSS", "HIGH_CROSS", "PASS", "LOW_CROSS"]})
    D = acts[options.KEY + ["kind"]].assign(completed=[True, False, False, False, False], k=[0, 0, 6, 0, 0])
    V = options.cross_relabel(acts, D, imp)
    assert V.moved.tolist() == [False, True, True, False, True] and V.k_v2.tolist() == [0, K["low cross"], K["lofted cross"], 0, K["low cross"]]
    assert not V.no_pass_events.any()
    W = options.cross_relabel(acts, D, None)
    assert W.k_v2.tolist() == [0, 0, 6, 0, 0] and not W.moved.any()


def test_next_team_and_counter_xg():
    ev = pd.DataFrame({"period": 1, "tt": [99.0, 100.2, 100.5, 101.5, 102.0, 105.0, 130.0, 140.0],
                       "type_name": ["Pass", "Pass", "Substitution", "Ball Receipt*", "Pass", "Shot", "Shot", "Shot"],
                       "possession": [5, 5, 5, 5, 6, 6, 6, 8], "possession_team_id": [1, 1, 1, 1, 2, 2, 2, 2], "team_id": [1, 1, 2, 1, 2, 2, 2, 2],
                       "dribble_outcome_name": [None] * 8, "shot_statsbomb_xg": [np.nan] * 5 + [0.3, 0.4, 0.5]})
    att = pd.DataFrame({"period": [1], "possession": [5], "team_id": [1], "opp_id": [2], "t_end": [100.0]})
    assert outcomes.next_team(ev, att).tolist() == [2]
    assert targets.counter_xg(ev, att).tolist() == [0.3]                     # the opponent's first possession, within 20 s
    play = ev.copy()
    play.loc[3, ["type_name", "dribble_outcome_name"]] = ["Dribble", "Complete"]
    assert outcomes.next_team(play, att).tolist() == [1]                     # the attackers play on in their own possession
    play.loc[3, "dribble_outcome_name"] = "Incomplete"
    assert outcomes.next_team(play, att).tolist() == [2]


def test_shot_labels():
    D = pd.DataFrame({"season": "20242025", "sb_match_id": 1, "period": 1, "team_id": 1, "tau0": [10.0, 20.0, 20.0, 30.0], "t_end": [14.0, 24.0, 26.0, 33.0],
                      "lost_att": [True, True, True, False]})
    S = pd.DataFrame({"season": "20242025", "sb_match_id": 1, "period": 1, "team_id": 1, "tt": [9.95, 15.5, 31.0, 32.0], "xg": [0.1, 0.9, 0.2, 0.5]})
    L = outcomes.shot_labels(D, S)
    assert L.shot.tolist() == [1.0, 0.0, 0.0, 1.0] and L.turnover.tolist() == [0.0, 1.0, 0.0, 0.0]
    assert L.axg.iloc[0] == float(np.float32(0.1)) and L.axg.iloc[3] == float(np.float32(1 - 0.8 * 0.5)) and L.xg.iloc[1] == 0.0


def test_clean_break_and_strike():
    n = 50
    M = match(n)
    f = np.arange(n)
    M["bxy"] = np.c_[np.full(n, HALF - 35.0), np.full(n, 3.0)]
    M["bxy"][12:21, 0] = HALF - (35.0 - 2.0 * (f[12:21] - 12))          # carried into the box (depth 19 at frame 20)
    M["bxy"][21:, 0] = HALF - 15.0
    M["P"][:, 5] = M["bxy"]
    D = pd.DataFrame({"period": 1, "team_id": [1, 1, 1], "t_dec": [2.0, 2.0, 5.0], "t_end": [100.0, 2.5, 100.0]})
    S = outcomes.at_strike(M, D)
    assert S.clean.tolist() == [True, False, True] and S.already.tolist() == [False, False, True]
    assert S.filtered.tolist() == [True, True, False] and S.brk.iloc[0] == 1.0 and S.brk.iloc[1] == 0.0 and np.isnan(S.brk.iloc[2])
    assert S.zone.tolist() == [0, 0, 1] and S.bd.iloc[0] == float(np.float32(35.0)) and S.by.iloc[0] == 3.0


def test_block_shape_and_mechanisms():
    dd = np.array([[10, 10.5, 11, 12, 22, 23, 24, 45, np.nan, np.nan, np.nan], [10, 10.5, 11, 12, 20, 21, 45, np.nan, np.nan, np.nan, np.nan]])
    dy = np.array([[-20, -8, 6, 18, -10, 0, 10, 0, np.nan, np.nan, np.nan], [-20, -8, 6, 18, -10, 0, 10, np.nan, np.nan, np.nan, np.nan]])
    seam, spacing, lag, height, length = geometry.block_shape(dd, dy, np.array([40.0, 50.0]), np.array([0.0, 0.0]))
    assert seam.tolist() == [14.0, 14.0] and lag.tolist() == [1.0, 1.0] and height.tolist() == [24.0, 45.0]    # the one at 45 is not deeper than the ball in row 1
    assert spacing[0] == 23 - 10.875 and spacing[1] == 20.5 - 10.875 and length[0] == 24 - 10.875           # row 2's midfield line stops at the 24 m gap
    assert geometry.compact(height, length).tolist() == [True, False]
    N = np.zeros((1, 21, 23, 4))
    N[..., 0], N[..., 1] = np.nan, np.nan
    N[0, :, 0, :2] = (30.0, 25.0)                                        # the ball, wide
    N[0, :, 1, :2] = (30.0, 25.0)                                        # the man on the ball
    N[0, :, 3, 0] = 25.0 + np.arange(21)                                 # a team-mate running past him at 5 m/s
    N[0, :, 3, 1], N[0, :, 3, 2] = 22.0, -5.0
    N[0, 0, 4, :2], N[0, 0, 12, :2] = (32.0, 28.0), (33.0, 20.0)
    wide, lap = geometry.mechanisms(N, np.ones((1, 21), bool))
    assert wide.tolist() == [True] and lap.tolist() == [True]
    N[0, :, 3, 2] = -2.0                                                 # too slow
    assert geometry.mechanisms(N, np.ones((1, 21), bool))[1].tolist() == [False]


def test_realised_targets():
    D = pd.DataFrame({"season": "20242025", "sb_match_id": 1, "period": 1, "team_id": 1, "possession": 1, "t_dec": [15.0, 10.0, 12.0], "ev_index": [3, 1, 2]})
    att = pd.DataFrame({"season": ["20242025"], "sb_match_id": [1], "period": [1], "team_id": [1], "possession": [1], "t_end": [18.0], "opp_xg20": [0.25]})
    S = pd.DataFrame({"sb_match_id": 1, "period": 1, "team_id": 1, "tt": [11.0, 13.0, 18.5, 20.0], "xg": [0.1, 0.2, 0.3, 0.4]})
    T = targets.realised(D, att, S)
    assert T.t_dec.tolist() == [10.0, 12.0, 15.0] and np.allclose(T.r, [0.1, 0.2, 0.3]) and np.allclose(T.net_real, [0.35, 0.25, 0.05])
    assert (T.t_end == 18.0).all()


def test_pass_links():
    R = pd.DataFrame({"season": "20242025", "sb_match_id": [1, 1, 1, 2, 2, 3], "period": [1, 1, 1, 2, 2, 2], "sb_player_id": [21.0, 22.0, 23.0, 24.0, 25.0, 26.0],
                      "time_start": ["00:10.0", "00:20.0", "00:10.0", "00:05.0", "00:05.0", "01:00.0"],
                      "time_end": ["00:14.0", "00:21.0", "00:14.0", "00:08.0", "00:08.0", "01:02.0"],
                      "event_subtype": "run", "targeted": [True, True, False, True, True, False], "received": [True, False, True, False, False, False],
                      "player_in_possession_id": ["501", "501", "501", "502", "502", "503"]})
    shifts = pd.DataFrame({"season": ["20242025", "20242025"], "sb_match_id": [1, 3], "period": [1, 2], "shift": [1.0, -2.0]})
    placed = links.place_runs(R, shifts)
    assert placed.t_r0.tolist() == [11.0, 21.0, 11.0, 3.0, 3.0, 58.0]             # match 2's second half takes the median over the period's runs
    maps = pd.DataFrame({"season": "20242025", "sb_match_id": [1, 2], "sc_player_id": [501, 502], "sb_player_id": [11, 12]})
    P = pd.DataFrame({"ev_index": [1, 2, 3, 4], "season": "20242025", "sb_match_id": [1, 1, 1, 2], "period": [1, 1, 1, 2], "pid": [11.0, 11.0, np.nan, 12.0],
                      "t_dec": [16.5, 30.0, 12.0, 7.0]})
    L = links.pass_links(P, placed, maps)
    assert L.run_pid.tolist() == [21, -1, -1, 24] and L.n_runs.tolist() == [1, 0, 0, 2] and L.run_gap.iloc[0] == 1.5
    assert bool(L.run_received.iloc[0]) and not L.run_received.iloc[1]


def test_grid_runs():
    n = 40
    M = match(n)
    f = np.arange(n)
    M["bxy"] = np.tile([22.5, 0.0], (n, 1))                              # the ball with the passer (5), who has no rows
    M["P"][:, 6] = (20.0, -20.0)                                         # the carrier column stands still here
    x = np.full(n, 37.5)
    x[10:21] = 37.5 - 1.0 * (f[10:21] - 10)                              # column 8 runs 5 m/s from t = 2.0 s to 4.0 s ...
    x[21:] = x[20]
    x[14] = x[12] - 1.4                                                  # ... with one 0.4 s step at 3.5 m/s inside it
    M["P"][:, 8, 0] = x
    M["P"][:, 9, 0] = 2.5 + np.where(f >= 30, 6.0, 0.0)                  # column 9 jumps 6 m in one step: no run
    att = pd.DataFrame({"team_id": [1], "period": [1], "possession": [1], "t_set": [0.0], "t_end": [7.0]})
    rd = pd.DataFrame({"team_id": 1, "possession": 1, "period": 1, "k": np.arange(7), "period_start": [-1, -1, 2, 2, 2, -1, -1]})
    U = links.grid_runs(M, att, rd)
    assert len(U) == 1 and U.player.iloc[0] == M["pids"][8] and (U.t0.iloc[0], U.t1.iloc[0]) == (2.0, 4.0) and abs(U.dist.iloc[0] - 10.0) < 1e-4
    assert len(links.grid_runs(M, att, rd.assign(period_start=-1))) == 0  # its first second is not in a low-block period


def test_clock_shifts():
    prov = pd.DataFrame({"season": "20242025", "sb_match_id": [1, 1, 2, 3, 2], "period": [1, 2, 1, 1, 2], "sb_player_id": [21.0, 22.0, 23.0, 24.0, 25.0],
                         "time_start": ["00:10.0", "46:40.0", "00:30.0", "01:00.0", "00:05.0"], "time_end": ["00:12.0", "46:42.0", "00:32.0", "01:02.0", "00:07.0"],
                         "team_out_of_possession_phase_type": "low_block"})
    ours = pd.DataFrame({"season": "20242025", "sb_match_id": [1, 1, 3, 2], "period": [1, 2, 1, 2], "player": [21, 22, 24, 25], "t0": [12.5, 103.0, 90.0, 9.0],
                         "t1": [14.5, 105.0, 91.0, 11.0]})
    T = links.clock_shifts(prov, ours).set_index(["sb_match_id", "period"])
    assert T.loc[(1, 1), "lag"] == 2.5 and T.loc[(1, 1), "shift"] == 2.5 and T.loc[(1, 2), "shift"] == 3.0 - 2700.0   # this half's clock ran on from 45:00
    assert T.loc[(2, 2), "shift"] == 4.0                                       # a second half whose clock starts at 0 keeps it
    assert not T.loc[(3, 1), "paired"] and T.loc[(3, 1), "lag"] == 3.0         # pairs that never overlap: the season median of the paired halves
    assert not T.loc[(2, 1), "paired"] and T.loc[(2, 1), "lag"] == 3.0         # no pair: the same median (2.5, 3, 4)
    late = ours.assign(t0=ours.t0 + np.where(ours.sb_match_id.eq(1) & ours.period.eq(1), 9.5, 0.0), t1=ours.t1 + np.where(ours.sb_match_id.eq(1) & ours.period.eq(1), 9.5, 0.0))
    assert links.clock_shifts(prov, late).set_index(["sb_match_id", "period"]).loc[(1, 1), "lag"] == 12.0   # found up to 12 s


def test_decision_table():
    keys = ["group", "attempt_id", "sb_match_id", "period", "ev_index"]
    ident = pd.DataFrame({"group": "a", "attempt_id": [5, 1, 3, 2, 4], "sb_match_id": 1, "period": [2, 1, 1, 1, 2], "ev_index": [50, 10, 30, 20, 40]})
    for c in outcomes.IDENTITY:
        ident[c] = np.arange(5.0) if c not in ("season", "kind", "role2_match", "odd") else "x"
    lab = ident[keys].sample(frac=1.0, random_state=0).reset_index(drop=True)
    for c in outcomes.OUTCOMES:
        lab[c] = lab.attempt_id * 1.5
    lab["k_f3B"] = lab.attempt_id % 3
    T = outcomes.decision_table(ident, lab, keys)
    assert T.attempt_id.tolist() == [1, 2, 3, 4, 5] and T.option.tolist() == [1, 2, 0, 1, 2]          # sorted by the keys; option = k_f3B
    assert (T.turnover == T.attempt_id * 1.5).all() and T.t_dec.tolist() == [1.0, 3.0, 2.0, 4.0, 0.0]  # each row keeps its own values
    assert list(T.columns) == keys + outcomes.IDENTITY + outcomes.OUTCOMES + ["option"]
    try:
        outcomes.decision_table(ident, lab.iloc[1:], keys)
        raise AssertionError("different decision sets must fail")
    except AssertionError as e:
        assert "different decisions" in str(e)


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_"):
            fn()
    print("all label tests passed")
