"""Tests of the analysis layer on SYNTHETIC data only (no club, player or match data). Runs under pytest, or on its own:
  PYTHONPATH=src python tests/test_analysis.py"""
import tempfile
from pathlib import Path

import numpy as np
import pandas as pd

from lowblock import baselines as BL
from lowblock import prices as P
from lowblock.analysis import bootstrap as B
from lowblock.analysis import drawn_move as DM
from lowblock.analysis import outcomes, patience, patterns, players, release, table, teams
from lowblock.analysis import persistence as PS
from lowblock.analysis import two_pass as TP
from lowblock.analysis import validation as VA
from lowblock.analysis.identity import hashed
from lowblock.config import DEFAULT, OPTIONS, Bootstrap, Config

SEASONS = DEFAULT.seasons.all
SMALL = Config(bootstrap=Bootstrap(n=200, seed=26))


def decisions(n=6000, seed=0):
    """A synthetic decision table with option values: one row per decision."""
    rng = np.random.default_rng(seed)
    match = rng.integers(0, 60, n)
    X = pd.DataFrame({"group": "g", "attempt_id": np.arange(n), "season": [SEASONS[m % 5] for m in match], "sb_match_id": match,     # a match lies in one season
                      "team_id": rng.integers(1, 9, n), "zone": rng.integers(0, 4, n), "k": rng.integers(0, 9, n), "filtered": rng.random(n) < 0.9,
                      "compact": rng.random(n) < 0.8})
    for a in range(9):
        base = rng.uniform(0.05, 0.4, n)
        X[f"pt_{a}"], X[f"pb_{a}"], X[f"ps_{a}"] = base, rng.uniform(0.0, 0.6, n), rng.uniform(0.0, 0.1, n)
        X[f"xg_{a}"] = X[f"ps_{a}"] * 0.1
    X.loc[~X.filtered, [f"pb_{a}" for a in range(9)]] = np.nan
    ar = np.arange(n)
    X["turnover"] = (rng.random(n) < P.q(X, "pt")[ar, X.k]).astype(float)
    X["brk"] = np.where(X.filtered, (rng.random(n) < np.nan_to_num(P.q(X, "pb")[ar, X.k])).astype(float), np.nan)
    X["shot"] = (rng.random(n) < P.q(X, "ps")[ar, X.k]).astype(float)
    X["p_turn"] = P.q(X, "pt").mean(1)
    X["p_break"] = np.where(X.filtered, np.nan_to_num(P.q(X, "pb")).mean(1), np.nan)
    X["p_shot"] = P.q(X, "ps").mean(1)
    prop = rng.dirichlet(np.full(9, 0.6), n).astype(np.float32)               # P(a | s), many options below the 2% floor
    for a in range(9):
        X[f"p_{a}"] = prop[:, a]
    return X


def test_match_weights_resample_whole_matches_within_season():
    X = decisions()
    mc, W = B.match_weights(X.sb_match_id, X.season, SMALL)
    assert W.shape == (200, X.sb_match_id.nunique())
    sea = pd.Series(X.season.to_numpy()).groupby(mc).first()
    for s in SEASONS:
        assert np.all(W[:, (sea == s).to_numpy()].sum(1) == (sea == s).sum())     # each resample draws as many matches as the season has
    pt, bs = B.mean(mc, W, X.turnover.to_numpy(), np.ones(len(X), bool))
    assert abs(pt - 100 * X.turnover.mean()) < 1e-9 and B.interval(bs)[0] < pt < B.interval(bs)[1]


def test_ece_is_small_when_calibrated_and_large_when_not():
    rng = np.random.default_rng(1)
    p = rng.uniform(0, 1, 50000)
    y = (rng.random(50000) < p).astype(float)
    assert VA.ece(y, p) < 0.01
    assert VA.ece(y, np.clip(p + 0.2, 0, 1)) > 0.1


def test_table1_has_every_season_and_pooled():
    X = decisions()
    T = VA.table1(X.assign(ball_turn=X.p_turn, ball_break=X.p_break, ball_shot=X.p_shot), {"ball-only": "ball"})
    assert set(T.season) == set(SEASONS) | {"pooled"} and set(T.outcome) == {"lost ball", "clean break", "shot"}
    assert np.allclose(T["V: AUC"], T["ball-only: AUC"]) and np.allclose(T["V: ECE"], T["ball-only: ECE"])
    assert (T[T.outcome == "clean break"].decisions.to_numpy() <= T[T.outcome == "lost ball"].decisions.to_numpy()).all()


def test_priced_cells_need_enough_decisions_in_every_fold():
    n = 5 * 300
    zone, option, season = np.zeros(n, int), np.zeros(n, int), np.repeat(SEASONS, 300)
    option[:240] = 1                                   # option 1 in zone 0: 240 decisions, all in the first season
    priced, tab = P.priced_cells(zone, option, season)
    assert priced[0, 0] and not priced[0, 1]           # recycle: >= 200 in every fold; option 1: 0 when its season is held in
    assert int(tab.set_index(["zone", "option"]).loc[("deep", OPTIONS[1]), "fewest training decisions"]) == 0


def test_pooled_price_over_priced_zones_and_in_support():
    X = decisions()
    priced = np.ones((4, 9), bool)
    priced[3, 6] = False                               # in behind not priced in the wide zone
    R = P.pooled_prices(X, priced).set_index("option")
    assert R.loc["recycle", "every decision: lose"] == 0 and R.loc["recycle", "every decision: decisions"] == len(X)
    m = (X.zone != 3).to_numpy()
    ins = X.p_6.to_numpy(np.float64) >= DEFAULT.propensity.support_floor
    assert 0 < ins.sum() < len(X)                      # the floor bites in the synthetic table
    d = 100 * (X.pt_6 - X.pt_0).to_numpy()
    assert abs(R.loc["in behind", "every decision: lose"] - d[m].mean()) < 1e-9
    assert abs(R.loc["in behind", "in support: lose"] - d[m & ins].mean()) < 1e-9     # equation 4: D_a, P(a | s) >= 0.02
    f = X.filtered.to_numpy(bool)
    db = 100 * (X.pb_6 - X.pb_0).to_numpy()
    assert abs(R.loc["in behind", "in support: break"] - db[m & ins & f].mean()) < 1e-9
    assert R.loc["in behind", "in support: decisions"] == (m & ins).sum() and R.loc["in behind", "every decision: decisions"] == m.sum()
    Z = P.zone_prices(X, priced).set_index(["zone", "option"])
    assert not Z.loc[("wide", "in behind"), "priced"]
    z0 = X.zone.to_numpy() == 0
    assert abs(Z.loc[("deep", "in behind"), "lose per 100"] - d[z0 & ins].mean()) < 1e-9
    Za = P.zone_prices(X, priced, in_support=False).set_index(["zone", "option"])
    assert abs(Za.loc[("deep", "in behind"), "lose per 100"] - d[z0].mean()) < 1e-9


def test_on_flags_use_the_other_seasons_percentile():
    X = decisions()
    smp = X.filtered.to_numpy(bool)
    on, cuts = P.on_flags(P.q(X, "pb"), X.season, smp)
    s = SEASONS[0]
    cut = np.percentile(X.pb_6[smp & (X.season != s)], DEFAULT.prices.on_percentile)
    rows = (X.season == s).to_numpy() & smp
    assert (on[rows, 6] == (X.pb_6.to_numpy()[rows] > cut)).all() and not on[~smp].any()
    assert abs(cuts.set_index(["held-out season", "option"]).loc[(s, "in behind"), "cut per 100"] - 100 * cut) < 1e-9
    m = P.on_moments(X, on, smp)
    assert 0 < m["take-up %"] < 100 and m["on moments taken"] <= m["on moments"]


def test_open_options_and_v_outside():
    X = decisions(600)
    priced = np.ones((4, 9), bool)
    ok = VA.layoff_ok(pd.Series([True, None, False] * 200), np.full(600, 1.0))
    o = VA.open_options(X.zone, priced, ok)
    assert o[0, 3] and not o[1, 3] and not o[2, 3] and o[:, 0].all()
    out = VA.v_outside_q(X.assign(p_turn=2.0), o)
    assert out["lost ball"]["outside all nine %"] == 100.0
    assert VA.v_outside_q(X, o)["lost ball"]["outside all nine %"] == 0.0        # the mean of the nine sits inside their range


def test_forcing_by_group():
    rng = np.random.default_rng(2)
    X = decisions(8000)
    for c in patience.MEASURES:
        X[c] = rng.gamma(4, 3, len(X))
    X["k"] = rng.integers(0, 9, len(X))
    v = np.where(X.filtered, rng.uniform(0, 0.6, len(X)), np.nan)
    y = rng.normal(0, 0.1, len(X)) + 0.02 * np.isin(X.k, (4, 5, 6, 7, 8))        # forcing adds 2 per 100
    mc, W = B.match_weights(X.sb_match_id, X.season, SMALL)
    R, cuts = patience.forcing_by_group(X, v, y, mc, W, SMALL)
    assert len(R) == 6 and len(cuts) == 5
    assert (R["FORCE minus KEEP"] > 0).mean() >= 0.5 and np.isfinite(R["like for like: FORCE minus KEEP"]).all()
    g, _ = patience.groups(X, v)
    assert set(np.unique(g)) <= set(range(-1, 6)) and (g[~(X.filtered & X.compact)] == -1).all()


def test_like_for_like_removes_a_difference_driven_by_v():
    rng = np.random.default_rng(3)
    n = 20000
    v = rng.uniform(0, 1, n)
    force = rng.random(n) < v                          # forcing happens at high v ...
    y = v + rng.normal(0, 0.01, n)                     # ... and the outcome follows v only
    mc, W = B.match_weights(rng.integers(0, 50, n), np.repeat("s", n), SMALL)
    plain = patience.force_v_keep(mc, W, y, force, ~force)["diff"]
    lfl, _, _ = patience.like_for_like(mc, W, y, v, force, ~force, 10)
    assert plain > 20 and abs(lfl) < 5


def test_persistence_and_split_half():
    rng = np.random.default_rng(4)
    U = pd.DataFrame([{"season": s, "team": t, "n": 100, "m": t + rng.normal(0, 0.5)} for s in SEASONS for t in range(20)])
    Pp = PS.season_pairs(U, "team")
    assert len(Pp) == 4 * 20 and set(Pp.transition) == {f"{a} -> {b}" for a, b in zip(SEASONS[:-1], SEASONS[1:])}
    r = PS.persistence(Pp.m_a, Pp.m_b, Pp.transition, Pp.team_a, SMALL)
    assert r["rho"] > 0.9 and r["units"] == 20 and r["unit 95%"][0] <= r["rho"] <= r["unit 95%"][1]
    assert abs(PS.matches_needed(0.5) - 19.0) < 1e-12 and np.isnan(PS.matches_needed(0.0)) and np.isnan(PS.matches_needed(0.1))
    h = PS.split_half(U.m.to_numpy(), U.m.to_numpy() + rng.normal(0, 0.5, len(U)), U.season, U.team, SMALL)
    assert h["rho"] > 0.9 and h["matches needed"] < 19


def test_team_line_and_players_line():
    X = decisions()
    on, _ = P.on_flags(P.q(X, "pb"), X.season, X.filtered.to_numpy(bool))
    U = teams.team_seasons(X, on)
    assert len(U) == X.groupby(["season", "team_id"]).ngroups and U.team.str.len().eq(10).all()
    fit, V = teams.risk_reward(U.assign(**{"observed breaks per 100": 2 + 0.5 * U["model risk"]}), SMALL)
    assert abs(fit["slope (breaks per 100 per point of risk)"] - 0.5) < 1e-9 and abs(fit["R squared"] - 1) < 1e-9
    assert (V["residual rank (1 = furthest above)"].sort_values().to_numpy() == np.arange(1, len(V) + 1)).all()
    oe = teams.odd_even(X.assign(odd=X.sb_match_id % 2 == 1, xg=0.01))
    assert np.allclose(oe.to_numpy(), 1.0)
    rng = np.random.default_rng(5)
    Xp = X.assign(pid=rng.integers(0, 15, len(X)).astype(float), role2_match=rng.choice(["winger", "full-back"], len(X)))
    E, line, US = players.risk_reward(Xp)
    assert line["players"] == len(E) == 15 and abs(E.residual.mean()) < 1e-9 and "pid" not in E and "pid" not in US
    assert np.allclose(E.groupby("role")["position-centred"].mean(), 0)


def test_patterns_found_only_within_the_gap():
    rows = []
    for poss, gap_s in ((1, 2.0), (2, 7.0)):          # an overload then a switch 2 s later; the same 7 s later
        rows += [{"attempt_id": 10 * poss, "possession": poss, "t_dec": 0.0, "k": 0, "wide_overload": True},
                 {"attempt_id": 10 * poss + 1, "possession": poss, "t_dec": gap_s, "k": 1, "wide_overload": False}]
    X = pd.DataFrame(rows).assign(group="g", season=SEASONS[0], sb_match_id=1, period=1, team_id=1, compact=True, lap_run=False, bd=30.0)
    _, found = patterns.find(X)
    assert len(found["overload then switch"][0]) == 1 and len(found["all two-step sequences"][0]) == 1


def test_identity_hashes():
    a, b = hashed([1, 2, 1], "club"), hashed([1], "player")
    assert a[0] == a[2] and a[0] != a[1] and a[0] != b[0] and len(a[0]) == 10


def test_table_build_drops_data_errors_and_checks_labels():
    D = decisions(50)
    F = D[["group", "attempt_id"]].assign(gap_passer_new=5.0, left_early=False)
    F.loc[0, "gap_passer_new"], F.loc[1, "left_early"] = 25.0, True
    G = D[["group", "attempt_id"]].assign(compact=True, seam0=1.0, spacing0=1.0, lag0=1.0, wide_overload=False, lap_run=False)
    Tg = D[["group", "attempt_id"]].assign(net_real=0.0, t_end=60.0)
    Ly = D[["attempt_id"]].assign(group="g", prev_between=True, since_rec=1.0)
    keep = D.iloc[2:]
    Vv, Q = keep[["group", "attempt_id"] + table.V], keep[["group", "attempt_id", "k"] + table.Q]
    Dc = D.drop(columns=["compact"] + table.V + table.Q).rename(columns={"k": "option"})      # the combined table holds the final label as option
    X = table.build(Dc, F, G, Tg, Ly, Vv, Q)
    assert len(X) == 48 and X.layoff_ok.all()
    try:
        table.build(Dc, F, G, Tg, Ly, Vv, Q.assign(k=(Q.k + 1) % 9))
        raise AssertionError("labels that differ were not caught")
    except AssertionError as e:
        assert "other labels" in str(e)


def test_drawn_move_edits_and_run():
    cfg = DEFAULT
    m, F = 3, cfg.frames.graph_frames
    XY = np.tile(np.arange(cfg.frames.after, dtype=float)[None, :, None], (m, 1, 2))           # he moves 1 m a frame
    there = np.ones((m, cfg.frames.after), bool)
    k1, pos, vel = DM.arrival(np.array([0.0, 0.4, 1.0]), XY, there, np.full((m, 2), 7.0), cfg)
    assert (k1 == [0, 2, 5]).all() and (pos[:, 0] == [0, 2, 5]).all() and vel[0, 0] == 7.0 and np.allclose(vel[1:, 0], 1 / cfg.frames.dt)
    there[2, 5] = False
    assert np.isnan(DM.arrival(np.array([1.0]), XY[2:], there[2:], np.zeros((1, 2)), cfg)[1]).all()
    N = np.zeros((m, F, 23, 6), np.float32)
    BZ = np.ones((m, F, 2), np.float32)
    NA, BA, NB = DM.edited_windows(N, BZ, np.full((m, 2), 11.0), np.array([[5.0, 3.0, 1.0, 0.0]] * m), np.array([1, 2, 3]), np.array([4, 5, 6]), cfg)
    assert (NA[:, 0, 0, :2] == 11).all() and (NA[:, :, 0, 2:] == 0).all() and (BA[:, :, 1] == 0).all()
    assert NA[0, 0, 5, 0] == 5 and np.isclose(NA[0, 1, 5, 0], 5 - cfg.frames.dt) and (NB[1, 0, 3, :2] == 11).all() and (NA[1, 0, 3, :2] == 0).all()
    with tempfile.TemporaryDirectory() as d:
        folders = {name: Path(d) / name for name in ("frames_after", "windows", "window_labels")}
        for f in folders.values():
            f.mkdir()
        rng = np.random.default_rng(6)
        n, fn = 40, "g_s_x.npz"
        np.savez(folders["frames_after"] / fn, attempt_id=np.arange(n), XY=rng.normal(0, 1, (n, cfg.frames.after, 22, 2)).astype(np.float32), there=np.ones((n, cfg.frames.after), bool))
        np.savez(folders["windows"] / fn, attempt_id=np.arange(n), N=rng.normal(0, 1, (n, cfg.frames.window, 23, 6)).astype(np.float32), BZ=np.zeros((n, cfg.frames.window, 2), np.float32),
                 kin=np.zeros((n, cfg.frames.window), np.int8), gk=np.zeros((n, 22), bool))
        np.savez(folders["window_labels"] / fn, attempt_id=np.arange(n), vctx=np.ones((n, cfg.frames.window), bool))
        pairs = pd.DataFrame({"season": SEASONS[0], "file": fn, "a1": np.arange(n), "a2": (np.arange(n) + 1) % n, "shift1": np.arange(n) % 3, "shift2": 0, "onb1": 0, "r1": 1,
                              "j": 2, "onb2": 1, "s2": 3, "k2": 6, "b1d": 10.0, "b1y": 0.0, "dur1": 1.0, "gap": rng.uniform(0.5, 4, n), "sb_match_id": rng.integers(0, 8, n),
                              "filtered2": True, "completed2": rng.random(n) < 0.5, "brk2": (rng.random(n) < 0.5).astype(float), "lo1": True, "lo2": np.arange(n) % 2 == 0})
        first_rows, masks = [], []

        def fold_model(held):
            def emb(N_, BZ_, gk, kin, vc):
                first_rows.append(N_[:, 0].copy())
                return N_[:, 0].reshape(len(N_), -1), N_[:, 0]

            def completion(N0, h, nodes, cand, on):
                p_ = 1 / (1 + np.exp(-nodes[np.arange(len(h)), 1 + cand, 0]))
                return np.where(cand == 3, np.where(np.arange(len(h)) == 0, np.nan, p_), p_)      # pair 0: not a candidate at pass 2

            def moment(h, possible):
                masks.append(possible)
                P_ = np.full((len(h), 9), 0.01)
                P_[:, 6] = 1 / (1 + np.exp(-h[:, 1]))
                return {"p_break": 1 / (1 + np.exp(-h[:, 0])), "propensity": P_}
            return emb, completion, moment
        R, left = DM.run(pairs, fold_model, folders, cfg)
        assert len(R) == n - 1 and left == {"second receiver not a candidate at pass 2's decision frame": {"gap <= 3.0 s": int(pairs.gap[0] <= 3), "gap <= 2.0 s": int(pairs.gap[0] <= 2), "gap <= 4.0 s": 1}}
        Nz = np.load(folders["windows"] / fn)["N"]
        assert np.array_equal(first_rows[0], Nz[np.arange(n), np.arange(n) % 3])        # the real frame at pass 1 is row shift1 of its window
        assert R.onB.all() and R.pass2_in_population.dtype == bool
        lay = OPTIONS.index("lay-off")                                              # decision 1's rule on its frame; decision 2's on the drawn frames and its own
        assert masks[0][:, lay].all() and all(np.array_equal(m[:, lay], np.arange(n) % 2 == 0) for m in masks[1:])
        S = DM.summary(R, SMALL)
        assert {"drawn calibration gap 95%", "real-frame mean %", "observed %"} <= set(S.columns) and np.allclose(R[["pkA", "pkB"]], 0.5)     # the drawn ball sits at lateral 0
        U = DM.support(R)
        assert len(U) == 9 and set(U.frame) == {"literal edit", "first receiver also on the ball", "real frame at pass 2"}
        assert len(S) == 12


def two_pass_inputs():
    """Six decisions of one match: a pass to slot 2 then his pass (a pair, 1.5 s), his pass then a pass by someone else (not a
    move), a failed pass then the next decision (not a move), and a pass whose recipient's next decision is in a new
    possession (not a move). Slot k holds provider id 100 + k in every window."""
    D = pd.DataFrame({"group": "g", "attempt_id": range(6), "season": SEASONS[0], "sb_match_id": 1, "team_id": 1, "period": 1, "possession": [1, 1, 1, 2, 2, 3],
                      "t_dec": [10.0, 11.5, 13.0, 30.0, 31.0, 40.0], "filtered": True, "brk": [0.0, 1.0, 0.0, 0.0, 0.0, 0.0]})
    L = pd.DataFrame({"group": "g", "attempt_id": range(6), "kind": ["pass", "pass", "pass", "pass", "pass", "pass"], "a_row": [True, True, True, False, True, True],
                      "f_row": [False, False, False, True, False, False], "rec_slot": [2, 5, 7, 0, 4, 1], "tgt_slot": [2, 5, 7, 6, 4, 1], "onb": [0, 2, 3, 7, 6, 4], "filtered": True})
    ev = pd.DataFrame({"group": "g", "attempt_id": range(6), "player_id": [100.0, 102, 103, 107, 106, 104], "recipient_id": [102.0, 105, 107, np.nan, 104, 101],
                       "t0": D.t_dec, "t1": D.t_dec + 0.6, "b1d": 20.0, "b1y": 3.0})
    return D, L, ev


def test_two_pass_moves():
    D, L, ev = two_pass_inputs()
    sp = pd.DataFrame(np.tile(100.0 + np.arange(11), (6, 1)), index=pd.MultiIndex.from_frame(D[["group", "attempt_id"]]))
    A = ev.assign(sb_match_id=1, period=1, ev_index=10 * np.arange(6))
    carry = pd.DataFrame({"group": "g", "attempt_id": [100], "sb_match_id": 1, "period": 1, "ev_index": [5], "player_id": [102.0], "recipient_id": [np.nan]})
    M = TP.moves(D, L, sp, pd.concat([A, carry], ignore_index=True))                   # his own carry between: still a move
    assert M[["a1", "a2"]].values.tolist() == [[0, 1]] and np.isclose(M.gap[0], 1.5)      # 1 -> 2: passer 103 is not the recipient 105
    for pid in (109.0, np.nan):                                                         # someone else, or nobody known, on the ball between
        assert len(TP.moves(D, L, sp, pd.concat([A, carry.assign(player_id=pid)], ignore_index=True))) == 0


def test_layoff_history_needs_both_ids():
    A = pd.DataFrame({"group": "g", "attempt_id": range(3), "player_id": [7.0, np.nan, 8.0], "prev_between": [True, True, None], "since_rec": [1.0, 1.0, np.nan]})
    H = VA.layoff_history(A)
    assert H.prev_between.tolist() == [True, False, False] and np.isnan(H.since_rec[1]) and VA.layoff_ok(H.prev_between, H.since_rec).tolist() == [True, False, False]


def test_two_pass_pairs():
    D, L, ev = two_pass_inputs()
    cfg = DEFAULT
    with tempfile.TemporaryDirectory() as d:
        fa, wi = Path(d) / "frames_after", Path(d) / "windows"
        fa.mkdir()
        wi.mkdir()
        fn = "g_s_x.npz"
        XY = np.tile(np.arange(cfg.frames.after, dtype=np.float32)[None, :, None, None], (6, 1, 22, 2))
        there = np.ones((6, cfg.frames.after), bool)
        np.savez(fa / fn, attempt_id=np.arange(6), XY=XY, there=there)
        np.savez(wi / fn, attempt_id=np.arange(6), N=np.zeros((6, cfg.frames.window, 23, 6), np.float32))
        S = pd.DataFrame({"group": "g", "attempt_id": range(6), "file": fn, "slot_pid": list(np.tile(100.0 + np.arange(11), (6, 1))), "N0": list(np.zeros((6, 23, 6)))})
        P = TP.pairs(D, ev, L, S, fa, wi, cfg)
        assert P[["a1", "a2", "j", "s2", "r1", "onb1"]].values.tolist() == [[0, 1, 5, 5, 2, 0]] and P.completed2.all() and not P.one_two.any() and P.brk2[0] == 1
        there[1, 3] = False                                       # pass 2 arrives 0.6 s after its strike: frame 3, off the tape
        np.savez(fa / fn, attempt_id=np.arange(6), XY=XY, there=there)
        assert len(TP.pairs(D, ev, L, S, fa, wi, cfg)) == 0


def test_v_against_played_and_reliability():
    X = decisions()
    mc, W = B.match_weights(X.sb_match_id, X.season, SMALL)
    va = VA.v_against_played(X.assign(p_turn=P.q(X, "pt")[np.arange(len(X)), X.k]), mc, W)
    assert abs(va["lost ball"]["Spearman"] - 1) < 1e-12 and va["lost ball"]["mean absolute gap, points"] == 0
    R, s = VA.played_reliability(X, OPTIONS.index("in behind"), mc, W)
    assert len(R) == 5 and R.played.sum() == s["played"] == (X.filtered & (X.k == 6)).sum()
    assert (np.diff(R["rated per 100"]) > 0).all() and s["mean absolute gap, points"] < 10


def test_release_at_or_after_the_peak():
    rows = [(1, 0.0, 0, 0.5), (1, 2.0, 0, 0.3), (1, 4.0, 6, 0.4),            # in behind rated 0.5 two decisions before: after the peak
            (2, 0.0, 0, 0.2), (2, 3.0, 6, 0.6),                              # rated higher than before: at the peak
            (3, 0.0, 0, 0.9), (3, 7.0, 6, 0.4)]                              # the earlier decision is outside the window: no history
    X = pd.DataFrame(rows, columns=["possession", "t_dec", "k", "pb_6"]).assign(season=SEASONS[0], sb_match_id=1, period=1, team_id=1, attempt_id=np.arange(7),
                                                                              filtered=True, brk=[0, 0, 0, 0, 1, 0, 1.0])
    for a in range(9):
        if a != 6:
            X[f"pb_{a}"] = 0.1
    count, best, own = release.peaks(X)
    assert list(count[[2, 4, 6]]) == [2, 1, 0] and np.isclose(best[2], 0.5) and np.isclose(own[4], 0.6)
    mc, W = B.match_weights(X.sb_match_id, X.season, SMALL)
    R = release.by_option(X, mc, W, np.ones(len(X), bool)).set_index("option")
    assert R.loc["in behind", "released at the peak"] == 1 and R.loc["in behind", "released after the peak"] == 1 and R.loc["in behind", "with a history"] == 2


def test_clean_break_worth():
    X = pd.DataFrame({"season": SEASONS[0], "sb_match_id": [1, 1, 2, 2], "period": 1, "team_id": 1, "t_dec": [0.0, 5.0, 0.0, 5.0], "t_end": [9.0, 9.0, 9.0, 9.0],
                      "filtered": True, "brk": [1.0, 0.0, 1.0, 0.0], "shot": [1.0, 1.0, 0.0, 0.0], "xg": [0.5, 0.0, 0.0, 0.0]})
    shots = pd.DataFrame({"season": [SEASONS[0]], "sb_match_id": [1], "period": [1], "team_id": [1], "tt": [3.0], "xg": [0.5], "goal": [True]})
    mc, W = B.match_weights(X.sb_match_id, X.season, SMALL)
    o = outcomes.clean_break_worth(X, shots, mc, W)
    assert o["followed by a clean break"]["goals per 100"] == 50 and o["not followed by one"]["goals per 100"] == 0
    assert o["decisions whose shots give back the attack xG label %"] == 100


def test_tracking_features_on_a_drawn_frame():
    N = np.full((1, 23, 6), np.nan)
    N[0, 0, :4] = [20, 0, 3, 4]                         # the ball at 20 m, moving at 5 m/s
    N[0, 1, :4] = [21, 0, 0, 2]                         # slot 0, the passer, moving at 2 m/s
    N[0, 2, :4] = [10, 5, 0, 0]                         # an attacker goal-side, in the box, marked from 2 m
    N[0, 3, :4] = [15, -25, 0, 0]                       # an attacker goal-side, wide of the box, free
    N[0, 12, :4] = [1, 0, 0, 0]                         # the keeper
    N[0, 13, :4] = [12, 5, -1, 0]
    N[0, 14, :4] = [18, 0, -3, 0]
    gk = np.zeros((1, 22), bool)
    gk[0, 11] = True
    F = BL.tracking_features(N, gk, np.array([0])).iloc[0]
    want = {"ball_speed": 5, "passer_speed": 2, "nearest_defender_to_ball": 2, "defenders_within_5m": 1, "defenders_within_10m": 2, "attackers_goal_side": 2,
            "defenders_goal_side": 3, "deepest_outfield_defender_depth": 12, "attackers_beyond_deepest_defender": 1, "attackers_in_box": 1, "defenders_in_box": 2,
            "free_attackers_ahead_3m": 1, "max_space_attacker_ahead": np.hypot(3, 25), "defenders_speed_to_own_goal": 2}
    assert all(np.isclose(F[k], v) for k, v in want.items()), {k: F[k] for k in want}


def test_baseline_out_of_fold():
    rng = np.random.default_rng(7)
    n = 3000
    D = pd.DataFrame({"season": rng.choice(SEASONS, n), "val": rng.random(n) < 0.1, "filtered": rng.random(n) < 0.9, "bd": rng.uniform(5, 40, n), "by": rng.uniform(-30, 30, n),
                      "zone": rng.integers(0, 4, n), "since_set": rng.uniform(0, 30, n)})
    D["absy"] = D.by.abs()
    D["turnover"] = (rng.random(n) < 1 / (1 + np.exp((D.bd - 20) / 5))).astype(float)
    D["shot"] = (rng.random(n) < 0.1).astype(float)
    D["brk"] = np.where(D.filtered, (rng.random(n) < 0.15).astype(float), np.nan)
    O, log = BL.out_of_fold(D, "ball")
    assert list(O.columns) == ["ball_turn", "ball_shot", "ball_break"] and len(log) == 15
    assert O.ball_turn.between(0, 1).all() and O.ball_break.isna().to_numpy().tolist() == (~D.filtered).tolist()
    from sklearn.metrics import roc_auc_score
    assert roc_auc_score(D.turnover, O.ball_turn) > 0.7


def test_drawn_move_coverage():
    F = pd.DataFrame({"group": "g", "attempt_id": range(6), "frame_shift": 0, "onb": 0, "gap_passer_new": [1.0, 1, 1, 1, 30, 1], "left_early": False})
    pairs = pd.DataFrame({"group": "g", "a1": [0, 2], "a2": [1, 3], "season": SEASONS[0]})
    moves = pd.DataFrame({"group": "g", "a1": [0, 2, 4], "a2": [1, 3, 5], "season": SEASONS[0]})       # decision 4 is a data error
    C = DM.coverage(pairs, moves, pd.DataFrame({"group": "g", "attempt_id": [1, 2]}), F).set_index(["set", "season"])
    p, m = C.loc[("pairs", "pooled")], C.loc[("every two-pass move", "pooled")]
    assert p["count"] == 2 and p["second decision in the population %"] == 50 and p["first decision in the population %"] == 50 and p["both in the population %"] == 0
    assert m["count"] == 2 and m["of which pairs"] == 2 and C.loc[("pairs", SEASONS[1]), "count"] == 0


def test_one_on_sample_and_table_b3():
    X = decisions()
    on, cuts = P.on(X)
    assert not on[~P.on_sample(X)].any() and P.on_sample(X).sum() == (X.compact & X.filtered).sum()
    U = teams.team_seasons(X, on)
    rng = np.random.default_rng(8)
    Xp = X.assign(pid=rng.integers(0, 4, len(X)).astype(float), role2_match=rng.choice(["winger", "full-back"], len(X)))     # 300 decisions a player-season
    _, _, US = players.risk_reward(Xp)
    T = PS.table_b3(U, US, teams.odd_even(X.assign(odd=X.sb_match_id % 2 == 1, xg=rng.uniform(0, 0.1, len(X)))), SMALL)
    assert len(T) == len(PS.TEAM_MEASURES) + 3 and T.measure.str.contains("take-up").sum() == 1


if __name__ == "__main__":
    tests = [f for name, f in sorted(globals().items()) if name.startswith("test_") and callable(f)]
    for t in tests:
        t()
        print("ok", t.__name__)
    print(f"{len(tests)} tests passed")
