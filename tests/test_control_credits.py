"""Tests of control frames, build-up curves and player credits on SYNTHETIC data only (no club, player or match data). CPU.
Runs under pytest, or on its own:
  PYTHONPATH=src python tests/test_control_credits.py"""
import numpy as np
import pandas as pd
import torch

from lowblock import buildup, control, credits as CR, model, positioning as PO, shapley as SH, tracking
from lowblock.config import CREDITS, DEFAULT


def test_auc_ece_and_slope():
    rng = np.random.default_rng(0)
    y = np.r_[np.zeros(500), np.ones(500)]
    assert control.wauc(y, y) == 1.0 and control.wauc(y, -y) == 0.0 and control.wauc(y, np.zeros(1000)) == 0.5
    W = rng.multinomial(10, np.ones(10) / 10, 50).astype(float)
    mc = np.arange(1000) % 10
    pt, bs = control.auc_boot(y, y + rng.normal(0, 1, 1000), mc, W)
    assert bs.shape == (50,) and 0.5 < pt < 1.0 and np.isfinite(bs).all()
    z = rng.normal(0, 1, 50000)
    p = 1 / (1 + np.exp(-z))
    yy = (rng.random(50000) < 1 / (1 + np.exp(-0.5 * z))).astype(float)      # true slope 0.5 on the logit
    assert abs(control.slope(yy, p) - 0.5) < 0.05
    yc = (rng.random(50000) < p).astype(float)                                 # calibrated
    e, eb = control.ece_boot(yc, p, np.zeros(50000, int), np.ones((3, 1)))
    assert e < 0.01 and abs(eb[0] - e) < 1e-12
    assert control.ece_boot(yc, np.clip(p + 0.2, 0, 1), np.zeros(50000, int), np.ones((1, 1)))[0] > 0.1
    assert control.ttr_labels() == ["under 0.5 s", "0.5 to 1 s", "1 to 2 s", "over 2 s"]


def test_holding_intervals_and_event_clock():
    ev = pd.DataFrame({"period": 1, "t": [10.0, 10.5, 11.0, 12.0, 12.4, 13.0], "index": range(6), "player_id": [7.0, 7.0, 7.0, 8.0, 8.0, 9.0],
                       "team_id": [1.0, 1.0, 1.0, 1.0, 1.0, 2.0], "type_name": ["Ball Receipt*", "Carry", "Pass", "Ball Receipt*", "Carry", "Interception"]})
    Q = pd.DataFrame({"period": [1], "sbp": [7.0], "t_dec": [11.2]})
    H = control.holding_intervals(ev, Q, np.array([7, 8]))
    assert len(H) == 3 and H.released.tolist() == [True, False, False]
    assert H.end.tolist()[0] == 11.2                                          # timed at his own decision's strike (within 0.5 s)
    assert H.end.tolist()[1] == 13.0 and np.isinf(H.end.tolist()[2]) and H.col.tolist() == [0, 1, -1]
    E = pd.DataFrame({"index": range(8), "period": 1, "ts": [5.0, 9.0, 15.0, 19.0, 25.0, 29.0, 35.0, 39.0], "type_name": ["Pass", "Carry"] * 4, "team_id": 1.0, "player_id": 7.0})
    strikes = [ts + 2.0 for ts in (5.0, 15.0, 25.0, 35.0, 9.0)]                     # each decision's strike 2 s after its event
    Qc = pd.DataFrame({"period": 1, "t_dec": strikes, "sbp": 7.0, "t0": strikes, "ev_index": [0, 2, 4, 6, 1]})
    assert control.event_clock(E, Qc) == {1: 2.0}


def synthetic_match(frames=130, seed=0):
    """22 players and a ball moving at constant velocity, 5 Hz, one period; the home team attacks towards +x."""
    rng = np.random.default_rng(seed)
    t = np.arange(frames) * 0.2
    v = rng.normal(0, 2, (22, 2))
    P = rng.uniform(-30, 30, (1, 22, 2)) + t[:, None, None] * v[None]
    return {"fr": np.arange(frames) * tracking.step(), "per": np.ones(frames, int), "tclk": t, "bxy": np.c_[10 + 3 * t, 5 - t], "bz": np.zeros(frames), "P": P,
            "pids": np.arange(22), "team_of": np.r_[np.full(11, 1), np.full(11, 2)], "gk_of": np.r_[[True], np.zeros(10, bool), [True], np.zeros(10, bool)],
            "pidx": {1: np.arange(frames)}, "half": 52.5, "home": 1, "dirp": {1: True}}


def test_windows_and_frames_at():
    M = synthetic_match()
    assert tracking.frames_at(M, 1, [0.09, 0.11, 100.0]).tolist() == [0, 1, 129]
    w = tracking.windows(M, np.array([120, 50]), np.array([1, 2]), np.array([1, 1]))
    assert w["N"].shape == (2, DEFAULT.frames.window, 23, 6) and w["BZ"].shape == (2, DEFAULT.frames.window, 2)
    assert np.allclose(w["N"][0, :10, 0, 2], -3.0, atol=1e-4) and np.allclose(w["N"][0, :10, 0, 4], 0.0, atol=1e-3)   # depth falls 3 m/s, no acceleration
    assert w["kin"][0, 0] == 2 and w["kin"][1, 50] == 0 and not w["live"][1, 51]                                        # frame 50 has no earlier frame
    assert w["gk"][0, 0] and w["gk"][0, 11] and not w["gk"][0, 1:11].any()                                              # keepers in slot 0 of each team
    assert np.allclose(w["N"][1, 0, 0, 1], -(5 - 0.2 * 50), atol=1e-5)                                                  # the away team attacks towards -x: lateral mirrored


def test_buildup_bins_and_means():
    every, full = buildup.bins()
    assert list(every) == list(range(-13, 0)) and list(full) == list(range(-12, 0))
    F = pd.DataFrame({"group": "g", "attempt_id": [1, 2], "season": "20212022", "sb_match_id": [1, 2], "period": 1, "team_id": 1, "possession": [1, 2], "t_dec": [10.0, 20.0], "k": [6, 6]})
    C = pd.DataFrame({"season": "20212022", "sb_match_id": [1, 1, 1, 2], "period": 1, "team_id": 1, "possession": [1, 1, 1, 2], "tau": [9.8, 9.7, 4.0, 19.9],
                      "already": [False, True, False, False],
                      "p_turn": [0.1, 0.3, 0.9, 0.2], "p_break": [0.4, 0.8, 0.9, 0.6]})
    I = buildup.instances(F, C)
    assert len(I) == 2 and np.allclose(sorted(I.vl), [0.2, 0.2]) and np.allclose(sorted(I.vb), [0.4, 0.6])            # 6 s before is outside; a break on is left out
    U = buildup.curves(I, F)
    r = U[(U.option == "in behind") & (U["bin start s"] == -0.4)].iloc[0]
    assert r.instances == 2 and abs(r["V_lose per 100"] - 20.0) < 1e-9 and abs(r["V_break per 100"] - 50.0) < 1e-9


def test_credit_helpers():
    vals = np.array([[20.0, 5.0, -2.0, 1.0]])
    tr = CR.straight(vals, np.ones((1, 4), bool), 4)
    assert np.allclose(tr[0, :, 0], [20.0, 20.4, 20.8, 21.2]) and np.allclose(tr[0, :, 1], [5.0, 4.8, 4.6, 4.4]) and (tr[0, :, 4:] == 0).all()
    assert CR.rel_side(np.array([[-1, 0, 1]]), 1.0, np.array([3.0])).tolist() == [[1, 0, -1]]
    N0 = np.full((1, 23, 6), np.nan, np.float32)
    N0[0, 0, :2] = [10, 0]
    N0[0, 1:4, :2] = [[11, 0], [20, 5], [12, 1]]
    slot = np.full((1, 22), -1)
    slot[0, :3] = [100, 101, 102]
    assert CR.on_ball(slot, N0, np.array([101]))[0].tolist() == [1] and CR.on_ball(slot, N0, np.array([999]))[0].tolist() == [0]
    rows = pd.DataFrame({"group": "g", "attempt_id": [1, 1, 2, 2, 3, 3], "season": "20212022", "slot": [0, 1, 0, 1, 0, 1], "player": [5, 6, 5, 6, 5, 6], "role": [7, 8, 7, 0, 7, 8], "team": 1})
    PA, C = np.full((2, 11), np.nan), np.full((2, 11), np.nan)
    PA[:, 1], C[:, 1] = [0.5, 0.25], [0.8, 0.4]
    U = CR.safe_outlet(rows, [{"group": np.array(["g", "g"]), "attempt_id": np.array([1, 2]), "PA": PA, "C": C}]).set_index("player")
    assert np.allclose(U.outlet, [0.0, 25.0]) and U.role.tolist() == [7, 8] and U.n.tolist() == [2, 2]   # man on the ball: 0; decision 3 not scored: left out
    assert U.outlet_role_removed.isna().all() and np.allclose(U["var"], [0.0, 2 * 15.0 ** 2])               # under min_decisions: no role-removed value


def test_pooled_role_removed():
    U = pd.DataFrame({"season": ["20212022", "20222023", "20212022", "20222023", "20212022", "20242025"], "player": ["a", "a", "b", "b", "c", "c"],
                      "n": [200, 100, 300, 100, 150, 150], "outlet": [10.0, 12.0, 6.0, 4.0, 8.0, 9.0], "var": 400.0, "team": ["t", "u", "t", "t", "t", "t"], "role": [7, 7, 7, 7, 8, 8]})
    Pl, info = CR.pooled_role_removed(U)
    c = np.array([10 - 7.6, 12 - 8.0, 6 - 7.6, 4 - 8.0, 0.0, 0.0])                     # minus the decisions-weighted mean of the season and role
    se2 = 400.0 / U.n.to_numpy(float)
    tau2 = c.var() - se2.mean()
    s = tau2 / (tau2 + se2) * c
    a = Pl.set_index("player")
    assert Pl.player.tolist() == ["a", "b"] and abs(info["tau2"] - tau2) < 1e-12                # c has no two consecutive seasons
    assert np.allclose(a.outlet_role_removed_shrunk, [(200 * s[0] + 100 * s[1]) / 300, (300 * s[2] + 100 * s[3]) / 400]) and np.allclose(a.outlet, [32 / 3, 5.5])
    assert a.team.tolist() == ["u", "t"] and a.last_season.tolist() == ["20222023"] * 2 and a.decisions.tolist() == [300, 400]


def test_shapley_values_add_up():
    torch.manual_seed(0)
    net = model.Net().eval()
    rng = np.random.default_rng(1)
    n, T = 2, net.RF + 1
    N = rng.normal(0, 10, (n, T, 23, 6)).astype(np.float32)
    S = {"group": np.array(["earlier", "earlier"]), "attempt_id": np.array([11, 12]), "season": np.array(["20242025"] * 2), "w": np.array([1.0, 5.0]), "first": np.array([True, False]),
         "onb": np.array([0, 0]), "slot_pid": np.tile(np.arange(11), (n, 1)), "role": np.full((n, 11), 7), "onpitch": np.ones((n, 11), bool),
         "game": np.r_[[np.r_[False, np.ones(4, bool), np.zeros(6, bool)]], [np.r_[False, np.ones(2, bool), np.zeros(8, bool)]]], "ta": rng.normal(0, 5, (n, 11, 4)),
         "team": np.array([1, 1]), "possible": np.ones((n, 9), bool)}
    value = lambda h, possible: 1 / (1 + np.exp(-h[:, 0].astype(np.float64)))      # noqa: E731
    R = SH.match_values(net, value, N, rng.normal(0, 1, (n, T, 2)).astype(np.float32), np.zeros((n, 22), bool), np.full((n, T), 2, np.int8), np.ones((n, T), bool), S)
    d = R.groupby("attempt_id").agg(phi=("phi", "sum"), v_all=("v_all", "first"), v_none=("v_none", "first"), n=("n_players", "first"), k=("n_forward", "first"))
    assert np.allclose(d.phi, d.v_all - d.v_none, atol=1e-12) and d.n.tolist() == [4, 2]                               # Shapley values share out v(all) - v(none)
    assert d.k.tolist()[1] == 4 and (R[~R.game].phi == 0).all() and len(R) == 2 * 11                                    # 2 players: every coalition is met
    assert np.array_equal(SH.orders("earlier", 11, 4), SH.orders("earlier", 11, 4)) and SH.orders("earlier", 11, 4).shape == (CREDITS.shapley_orders, 4)
    assert SH.prefix_masks(np.array([[2, 0, 1]])).tolist() == [[0, 4, 5, 7]]


def test_positioning_credit_is_zero_where_the_player_already_is_typical():
    torch.manual_seed(0)
    net = model.Net().eval()
    rng = np.random.default_rng(2)
    n, T, dt = 2, net.RF + 1, DEFAULT.frames.dt
    N = rng.normal(0, 10, (n, T, 23, 6))
    ta = np.zeros((n, 11, 4))
    ta[:, 3] = [[30.0, 5.0, -2.0, 1.0], [25.0, -8.0, 1.5, 0.5]]                 # slot 3 runs straight at his role-typical pace
    k = np.arange(T) * dt
    for d in range(n):
        N[d, :, 4] = np.stack([ta[d, 3, 0] - ta[d, 3, 2] * k, ta[d, 3, 1] - ta[d, 3, 3] * k, np.full(T, ta[d, 3, 2]), np.full(T, ta[d, 3, 3]), np.zeros(T), np.zeros(T)], -1)
    N = N.astype(np.float32)
    game = np.zeros((n, 11), bool)
    game[:, [3, 5]] = True
    ta[:, 5] = [[10.0, 0.0, 0.0, 0.0], [12.0, 3.0, 0.0, 0.0]]
    values = lambda z, h, possible: (1 / (1 + np.exp(-h[:, 0].astype(np.float64))), 1 / (1 + np.exp(-h[:, 1].astype(np.float64))))   # noqa: E731
    r = PO.match_values(net, values, N, rng.normal(0, 1, (n, T, 2)).astype(np.float32), np.zeros((n, 22), bool), np.full((n, T), 2, np.int8), np.ones((n, T), bool), game, ta,
                        np.ones((n, 9), bool))
    assert np.abs(r["xg"][:, 3]).max() < 1e-6 and np.abs(r["lost"][:, 3]).max() < 1e-6                         # moving him there changes nothing
    assert np.isfinite(r["xg"][:, 5]).all() and np.isnan(r["xg"][:, [0, 1, 2, 4] + list(range(6, 11))]).all()   # only players of the game get a credit
    assert r["lost_real"].shape == (n,)


if __name__ == "__main__":
    tests = [f for name, f in sorted(globals().items()) if name.startswith("test_") and callable(f)]
    for t in tests:
        t()
        print("ok", t.__name__)
    print(f"{len(tests)} tests passed")
