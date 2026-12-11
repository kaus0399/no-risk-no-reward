"""Tests of the data layer (sync, events, low block, population, frame, context) on SYNTHETIC data only (no club, player or match data).
Runs under pytest, or on its own:  PYTHONPATH=src python tests/test_population.py"""
import tempfile
from pathlib import Path

import numpy as np
import pandas as pd

from lowblock import context, events, frame, low_block, population, sync
from lowblock.config import DEFAULT, EVENTS, POPULATION, TYPING

A, B = 1, 2                                   # attacking (home, attacks +x) and defending team ids


def toy_match(seconds=60.0, depths=(10.0, 12.0, 14.0, 18.0, 20.0, 22.0, 24.0, 26.0, 28.0, 30.0)):
    """A 5 Hz toy match in one period: B's outfield players at the given depths from the goal A attacks, A in front of them,
    the ball at 32.5 m from goal and the possession flagged to A throughout."""
    n = int(round(seconds * DEFAULT.frames.hz))
    half = 52.5
    pids = np.r_[np.arange(101, 112), np.arange(201, 212)]
    team_of = np.where(pids < 200, A, B)
    P = np.full((n, 22, 2), np.nan)
    P[:, 0] = [-45.0, 0.0]                                                   # A's keeper
    P[:, 1:11, 0] = np.linspace(0.0, 25.0, 10)[None, :]
    P[:, 1:11, 1] = np.linspace(-20.0, 20.0, 10)[None, :]
    P[:, 11] = [half - 1.0, 0.0]                                             # B's keeper
    P[:, 12:22, 0] = half - np.asarray(depths)[None, :]
    P[:, 12:22, 1] = np.linspace(-12.0, 12.0, 10)[None, :]
    bxy = np.tile([20.0, 0.0], (n, 1))
    M = {"fr": 5 * np.arange(n), "per": np.ones(n, int), "tclk": 0.2 * np.arange(n), "bxy": bxy, "bz": np.zeros(n), "live": np.ones(n, bool),
         "poss": np.full(n, A), "P": P, "pids": pids,
         "team_of": team_of, "gk_of": np.isin(pids, [101, 201]), "pidx": {1: np.arange(n)}, "half": half, "home": A, "dirp": {1: True}}
    feed = {"home": A, "away": B, "sb_match_id": 7, "length": 105.0, "width": 68.0}
    return M, feed


def toy_events(rows):
    """Events on the tracking clock from (t, possession, team, type, player, extra) rows."""
    ev = pd.DataFrame([{c: np.nan for c in events.COLUMNS} | {"index": i + 1, "period": 1, "t": t, "possession": p, "possession_team_id": tm, "team_id": tm,
                                                             "type_name": ty, "player_id": pl, "play_pattern_name": "Regular Play", "location_x": 60.0,
                                                             "location_y": 40.0} | x for i, (t, p, tm, ty, pl, x) in enumerate(rows)])
    ev["duration"] = ev.duration.astype(float)
    return events.on_clock(ev, {1: 0.0})


def test_first_set():
    H = DEFAULT.low_block.hold_frames
    T, F = np.ones, np.zeros
    assert low_block.first_set(T(H, bool)) == H - 1
    assert low_block.first_set(T(H - 1, bool)) == -1
    bridged = np.r_[T(8), F(DEFAULT.low_block.bridge_frames - 1), T(8)].astype(bool)
    assert low_block.first_set(bridged) == H - 1
    broken = np.r_[T(8), F(DEFAULT.low_block.bridge_frames), T(8)].astype(bool)
    assert low_block.first_set(broken) == -1
    lead = np.r_[F(2), T(H)].astype(bool)                                    # a break at the edge is not bridged
    assert low_block.first_set(lead) == H + 1


def test_sync_recovers_the_offset():
    rng = np.random.default_rng(0)
    true = 1.24
    t = np.arange(0, 300, 0.04)
    x, y = 30 * np.sin(t / 7), 20 * np.cos(t / 5)
    ball = pd.DataFrame({"period": 1, "game_clock": t, "live": True, "x": x, "y": y})
    M = {"half": 52.5, "home": A, "dirp": {1: True}}
    te = np.sort(rng.uniform(5, 290, 200))
    bx, by = np.interp(te + true, t, x), np.interp(te + true, t, y)
    team = np.where(rng.random(len(te)) < 0.5, A, B)
    sx = np.where(team == A, bx, -bx)                                       # the away side attacks -x: its grid is mirrored
    sy = np.where(team == A, by, -by)
    gx, gy = TYPING.grid
    ev = pd.DataFrame({"type_name": "Pass", "period": 1, "t": te, "team_id": team, "location_x": (sx + 52.5) / 105.0 * gx,
                       "location_y": (34.0 - sy) / 68.0 * gy})
    off, dist = sync.offsets(M, ball, ev, 68.0)
    assert abs(off[1] - true) <= DEFAULT.sync.step_s / 2 and dist[1] < 0.5
    off, _ = sync.offsets(M, ball.head(DEFAULT.sync.min_live_frames - 1), ev, 68.0)
    assert off == {}


def test_shots_on_the_clock():
    ev = toy_events([(10.0, 1, A, "Shot", 105, {"shot_statsbomb_xg": 0.3, "shot_outcome_name": EVENTS.goal}),
                     (20.0, 1, A, "Shot", 105, {"shot_type_name": EVENTS.penalty})])
    S = events.shots(events.on_clock(ev.drop(columns=["tt", "dur"]), {1: 1.5}), 7, "20242025")
    assert np.allclose(S.tt, [11.5, 21.5]) and np.allclose(S.xg, [0.3, 0.0]) and S.goal.tolist() == [True, False] and S.pen.tolist() == [False, True]


def test_attack_readout_and_actions():
    M, feed = toy_match()
    rows = [(0.0, 1, A, "Pass", 103, {})] + [(t, 1, A, "Pass", 104 + i % 3, {}) for i, t in enumerate(np.arange(5.0, 45.0, 4.0))]
    rows += [(46.0, 1, A, "Carry", 106, {"duration": 0.6}), (46.6, 1, A, "Pass", 106, {}), (50.0, 2, B, "Pass", 205, {})]
    ev = toy_events(rows)
    att = low_block.attacks(M, feed, ev)
    assert len(att) == 1
    a = att.iloc[0]
    assert a.k_set == DEFAULT.low_block.hold_frames - 1 and np.isclose(a.t_set, 2.8) and a.t_end == 50.0      # the next possession's first event
    rd = low_block.periods(low_block.readout(M, att))
    assert len(rd) == int(np.ceil(50.0 - 2.8)) and rd.still_low.all() and np.allclose(rd.deep3, 12.0) and (rd.period_start == 0).all()
    A_ = population.attempt_ids(population.actions(M, feed, ev, att, rd, "20242025"))
    assert (~A_.in_attack).sum() == 1                                          # the pass at 0 s comes before the set
    C = population.candidates(A_)
    assert len(C) == len(A_) - 1 and (C.t_dec == C.t0).all()                 # the ball never moves: no tracked release
    assert sorted(C.attempt_id) == list(range(len(C))) and C.group.eq(POPULATION.groups[0][0]).all()
    m = frame.measures(M, C)
    pslot = np.searchsorted(M["pids"], C.player_id.to_numpy())
    assert (m.onb.to_numpy() == pslot).all() and (m.frame_shift == 0).all() and (~m.left_early).all()
    pat = C[population.KEY].assign(pattern_B="keep")
    D = population.decisions(C, pat)
    assert len(D) == len(C) - 1 and D.option_typed.eq("recycle").all()             # the short carry is absorbed into its player's pass
    assert (D.score_diff == 0).all()
    T = frame.table(population.identity(D), m)
    assert len(T) == len(D) and T.gap_passer_new.notna().all()


def test_block_depth_is_one_rule():
    M, _ = toy_match(seconds=2.0, depths=(25.003, 25.003, 25.003, 30, 30, 30, 30, 30, 30, 30))
    d3 = lambda: low_block.deep3(M, np.array([0]), np.array([B]), np.array([1.0]))[0]      # noqa: E731
    assert d3() > DEFAULT.low_block.still_low_m                                  # full precision: 25.003 is not within 25 m
    M["P"][0, 12:21] = np.nan                                                   # one outfield player on the tape: never low
    assert np.isinf(d3())
    M2, _ = toy_match(seconds=2.0, depths=(30,) * 10)
    M2["P"] = np.concatenate([M2["P"], np.full((len(M2["fr"]), 1, 2), [M2["half"] - 5.0, 0.0])], 1)     # an 11th outfield player on the tape
    M2["pids"], M2["team_of"], M2["gk_of"] = np.r_[M2["pids"], 212], np.r_[M2["team_of"], B], np.r_[M2["gk_of"], False]
    assert np.isclose(low_block.deep3(M2, np.array([0]), np.array([B]), np.array([1.0]))[0], (5.0 + 30 + 30) / 3)
    M2["gk_of"][-1] = True                                                      # the same man as a goalkeeper: not counted
    assert np.isclose(low_block.deep3(M2, np.array([0]), np.array([B]), np.array([1.0]))[0], 30.0)


def test_periods_bridge_one_second():
    rd = pd.DataFrame({"possession": 1, "period": 1, "team_id": A, "k": np.arange(8), "ball": True,
                       "still_low": [True, False, True, True, False, False, True, True]})
    assert low_block.periods(rd).period_start.tolist() == [0, 0, 0, 0, -1, -1, 6, 6]


def test_score_counts_goals_before_the_time():
    ev = toy_events([(10.0, 1, A, "Shot", 105, {"shot_outcome_name": EVENTS.goal}), (20.0, 2, B, EVENTS.own_goal_for, 205, {}),
                     (30.0, 3, B, "Shot", 205, {"shot_outcome_name": "Saved"})])
    s = events.score(ev, np.array([A, A, A, B]), np.array([1, 1, 2, 1]), np.array([10.0, 25.0, 0.0, 25.0]))
    assert s.tolist() == [0, 0, 0, 0]                                       # strictly before; the own goal counts for B
    s = events.score(ev, np.array([A, A, B]), np.array([1, 2, 2]), np.array([10.5, 0.0, 0.0]))
    assert s.tolist() == [1, 0, 0]


def test_context_strength_order_and_roles():
    S = pd.DataFrame({"season": "s", "sb_match_id": [1, 1, 2, 2, 3, 3], "team_id": [A, B, A, B, A, B], "npxgd": [1.0, -1.0, 0.5, -0.5, -2.0, 2.0]})
    st = context.strength(S).set_index(["sb_match_id", "team_id"]).strength
    assert np.isclose(st[(1, A)], (0.5 - 2.0) / 2) and np.isclose(st[(3, B)], (-1.0 - 0.5) / 2)
    F = pd.DataFrame({"season": "s", "sb_match_id": [1, 2, 3], "date": ["2024-09-01", "2024-08-20", "2024-10-01"], "home": [A, B, A], "away": [B, A, B]})
    o = context.fixture_order(F).set_index(["sb_match_id", "team_id"]).order
    assert o[(2, A)] == 1 and o[(1, A)] == 2 and o[(3, A)] == 3
    with tempfile.TemporaryDirectory() as d:
        path = Path(d)
        (path / "statsbomb").mkdir()
        pd.DataFrame({"player_statsbomb_id": [5, 5, 6, 7], "position_group": ["6s and 8s", "Fullback", "6s and 8s", "Fullback"],
                      "versatility_position_group": ["", "LB", "", "LWB"], "player_position_name": ["Left Defensive Midfield", "Left Back", "Centre Midfield", "Left Wing Back"],
                      "player_position_from_period": [1, 2, 1, 2], "player_position_from_s": [0, 3000, 0, 3000], "player_position_to_period": [2, 2, 2, 2],
                      "player_position_to_s": [3000, 5400, 3000, 5400], "player_position_end_reason": ["Tactical Shift", "Final Whistle", "Substitution - Off (Tactical)", "Final Whistle"],
                      "did_start_match": [True, True, True, False]}).to_csv(path / "statsbomb" / "player_positions.csv", index=False)
        ev = pd.DataFrame({"index": [1], "type_name": ["Substitution"], "period": [2], "minute": [50], "second": [0], "player_id": [6.0],
                           "substitution_replacement_id": [7.0]})
        R = context.lineup_roles(path, ev).set_index("player_id").role2
    assert R[5] == "holding midfielder" and R[6] == "centre midfielder" and R[7] == "wing-back"


def test_release_is_the_first_frame_the_ball_leaves():
    M, _ = toy_match(seconds=4.0)
    k0, col = 10, 4                                                            # passer: A's player in column 4
    M["bxy"][:] = M["P"][:, col] + [0.5, 0.0]
    for j in range(k0 + 1, len(M["fr"])):                                      # leaves from frame k0 + 1 at 10 m/s
        M["bxy"][j] = M["P"][j, col] + [0.5 + 2.0 * (j - k0 - 1), 0.0]
    kr = population.release(M, np.array([k0]), np.array([col]))
    assert kr[0] == k0 + 1
    M["P"][:, col] = np.nan                                                    # passer off the tape: the ball's own move counts
    assert population.release(M, np.array([k0]), np.array([col]))[0] == k0 + 1


def test_absorption_merge_named_and_span():
    rows = [  # player, type, kind, t0, t1, pattern
        (1, "Carry", "carry", 1.0, 1.5, "keep"),           # under 1 s before its player's pass: absorbed
        (1, "Pass", "pass", 1.6, 2.0, "keep"),
        (2, "Carry", "carry", 3.0, 5.0, "carry_in"),       # a dribble run: carry, take-on (merged into the carry's key) ...
        (2, "Dribble", "take-on", 5.1, 5.5, "take_on"),
        (2, "Carry", "carry", 5.6, 7.0, "keep"),           # ... a keep carry before its player's shot: absorbed
        (2, "Shot", "shot", 7.2, 7.3, "shot_in_box"),      # not one of the nine options
        (3, "Pass", "pass", 9.5, 9.8, "pocket"),           # after the attack's end and not its first action: dropped
    ]
    A_ = pd.DataFrame([{"season": "20242025", "sb_match_id": 7, "period": 1, "ev_index": i + 1, "possession": 1, "team_id": A, "opp_id": B, "t_set": 0.0,
                        "t_end": 9.0, "type": ty, "kind": k, "in_attack": True, "player_id": p, "t0": t0, "t1": t1, "t_dec": t0, "since_set": t0,
                        "tau_dec": t0, "readout": True, "still_low": True, "actor_on_tape": True, "score_diff": 0} for i, (p, ty, k, t0, t1, _) in enumerate(rows)])
    A_ = population.attempt_ids(population._spells(A_, EVENTS))
    assert A_.spell.tolist() == [1, 1, 2, 2, 2, 2, 3] and A_.later_release.tolist()[:3] == [True, False, True]
    pat = A_[population.KEY].assign(pattern_B=[r[5] for r in rows])
    C = population.candidates(A_)
    V = population.merged(C, pat)
    assert V.ev_index.tolist() == [2, 3, 6, 7] and V.pattern_B.tolist() == ["keep", "take_on", "shot_in_box", "pocket"]
    D = population.decisions(C, pat)
    assert D.ev_index.tolist() == [2] and D.option_typed.tolist() == [dict(TYPING.names)["keep"]]
    one = population.decisions(C[C.ev_index == 7], pat)                         # the attack's first action is kept past the end
    assert one.ev_index.tolist() == [7]
    assert population.identity(D).minute.iloc[0] == 1.6 / 60


def test_step_back():
    M, _ = toy_match(seconds=4.0)
    k0, col = 15, 4
    M["bxy"][:] = M["P"][:, col] + [1.0, 0.0]
    for j in range(k0 - 2, k0 + 1):                                            # leaving at rows 2, 1 and 0 (> 3 m/s)
        M["bxy"][j] = M["P"][j, col] + [1.0 + 1.0 * (j - k0 + 3), 0.0]
    rows = pd.DataFrame({"sb_match_id": 7, "period": 1, "ev_index": [1, 2], "row_dec": k0, "team_id": A, "player_id": M["pids"][col],
                         "kind": ["pass", "carry"]})
    m = frame.measures(M, rows)
    assert m.frame_shift.tolist() == [DEFAULT.step_back.max_rows, 0] and m.left_early.tolist() == [True, False]
    assert np.isclose(m.gap_passer_new.iloc[0], 2.0) and np.isclose(m.gap_passer_new.iloc[1], 4.0)


def test_groups_cover_the_seasons():
    assert sorted(s for _, ss in POPULATION.groups for s in ss) == sorted(DEFAULT.seasons.all)


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_"):
            fn()
            print(name, "ok")
