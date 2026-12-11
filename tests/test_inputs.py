"""Tests of the model's inputs built from raw data (lowblock.tracking touch and forward, lowblock.control.breaks_after,
lowblock.slots, lowblock.receivers) on SYNTHETIC data only (no club, player or match data). Runs under pytest, or on its own:
  PYTHONPATH=src python tests/test_inputs.py"""
import numpy as np
import pandas as pd

from lowblock import control, receivers, slots, tracking
from lowblock.config import DEFAULT

HALF = 52.5


def match(frames=130, seed=0):
    """22 players and a ball moving at constant velocity, 5 Hz, one period; the home team (1) attacks towards +x; the home
    team is last on the ball for the first half of the frames, the away team (2) after."""
    rng = np.random.default_rng(seed)
    t = np.arange(frames) * 0.2
    v = rng.normal(0, 2, (22, 2))
    P = rng.uniform(-30, 30, (1, 22, 2)) + t[:, None, None] * v[None]
    return {"fr": np.arange(frames) * tracking.step(), "per": np.ones(frames, int), "tclk": t, "bxy": np.c_[10 + 3 * t, 5 - t], "bz": np.zeros(frames), "P": P,
            "pids": np.arange(22), "team_of": np.r_[np.full(11, 1), np.full(11, 2)], "gk_of": np.r_[[True], np.zeros(10, bool), [True], np.zeros(10, bool)],
            "pidx": {1: np.arange(frames)}, "half": HALF, "home": 1, "dirp": {1: True}, "last_touch": np.where(np.arange(frames) < frames // 2, 1, 2)}


def test_touch_and_forward():
    M = match()
    k0, team, per = np.array([120, 50]), np.array([1, 2]), np.array([1, 1])
    T = tracking.touch(M, k0, team)
    w = tracking.windows(M, k0, team, per)
    assert T.shape == w["live"].shape and not (T & ~w["live"]).any()
    assert T[0].sum() == 45 and T[0, 56:].all() and not T[0, :56].any()    # home last on the ball on frames 0-64: rows 56-100 back from 120
    assert T[1].sum() == 0                                                     # the away team is never last on the ball before frame 65
    fw = tracking.forward(M, k0, team, per, np.array([100.0, 15.0]), w["sl"])
    assert fw["there"][0].sum() == 10 and fw["there"][1].sum() == 80          # frames 120-129 and 50-129 are on the tape
    assert fw["inposs"][1, :26].all() and not fw["inposs"][1, 26:].any()     # the attack ends at 15 s (frame 75)
    assert np.array_equal(fw["XY"][:, 0], w["N"][:, 0, 1:, :2], equal_nan=True) and np.allclose(fw["B"][:, 0, :2], w["N"][:, 0, 0, :2])


def test_breaks_after():
    n = 20
    P = np.full((n, 22, 2), np.nan)
    P[:, :11] = np.c_[np.linspace(-40, -30, 11), np.zeros(11)][None]          # attackers far back ...
    P[:, 11:] = np.c_[np.linspace(-50, -45, 11), np.full(11, 30.0)][None]     # ... defenders further back and wide
    bxy = np.tile([45.0, 0.0], (n, 1))                                         # the ball 7.5 m from the goal attacked: in the box
    P[5:, 3] = [45.5, 0.0]                                                     # an attacker reaches it from frame 5 on
    M = {"fr": 5 * np.arange(n), "per": np.ones(n, int), "tclk": 0.2 * np.arange(n), "bxy": bxy, "bz": np.zeros(n), "P": P, "pids": np.arange(22),
         "team_of": np.r_[np.full(11, 1), np.full(11, 2)], "gk_of": np.zeros(22, bool), "pidx": {1: np.arange(n)}, "half": HALF, "home": 1, "dirp": {1: True}}
    k0 = np.array([0, 0])
    fw = tracking.forward(M, k0, np.array([1, 1]), np.array([1, 1]), np.array([100.0, 1.0]), np.tile(np.arange(22), (2, 1)))
    hit = control.breaks_after(M, fw, np.array([1, 1]), np.array([1, 1]))
    assert hit.shape == (2, DEFAULT.frames.window) and not hit[:, 0].any()
    assert hit[0, 5:n].all() and not hit[0, 1:5].any() and not hit[0, n:].any()   # from frame 5, while on the tape
    assert hit[1].sum() == 1 and hit[1, 5]                                        # that attack ended at 1 s: frame 5 (1.0 s) still counts


def test_roles_at():
    St = pd.DataFrame({"pid": [7, 7, 9], "on": [0.0, 100.0, 50.0], "off": [100.0, 200.0, 60.0], "role": [3, 5, 8], "lat": [-1, 0, 1]})
    role, lat = slots.roles_at(St, np.array([[7, 9, -1], [7, 9, 8]]), np.array([150.0, 55.0]))
    assert role.tolist() == [[5, -1, -1], [3, 8, -1]] and lat.tolist() == [[0, slots.NO_SIDE, slots.NO_SIDE], [-1, 1, slots.NO_SIDE]]


def test_receiver_labels():
    n = 4
    N0 = np.full((n, 23, 6), np.nan, np.float32)
    N0[:, 0, :2], N0[:, 0, 4:6] = [20.0, 0.0], [3.0, 0.0]
    N0[:, 1:12, :2] = np.c_[20 + np.arange(11, dtype=np.float32), np.zeros(11)][None]   # slot j stands j m from the ball
    N0[:, 1:12, 2:] = 0.0
    N0[3, 0, 4] = 9.0                                                          # this ball is already struck
    sp = np.full((n, 22), -1)
    sp[:, :11] = 100 + np.arange(11)
    actor, recipient, run = np.array([103, -1, 103, 103]), np.array([106, 106, -1, 106]), np.array([-1, -1, 108, -1])
    L = receivers.labels(sp, N0, actor, recipient, run, np.array(["pass", "cross", "pass", "carry"]), np.array([True, True, False, True]))
    assert L["onb"].tolist() == [3, 0, 3, 3] and L["own_found"].tolist() == [True, False, True, True]     # else the slot nearest the ball
    assert L["rec_slot"].tolist() == [6, 6, -1, 6] and L["tgt_slot"].tolist() == [6, 6, 8, 6] and L["tgt_from_run"].tolist() == [False, False, True, False]
    assert L["a_row"].tolist() == [True, True, False, False] and L["f_row"].tolist() == [False, False, True, False]   # a carry is no pass
    assert L["keep"].tolist() == [True, True, True, False] and L["n_cand"].tolist() == [10] * 4


if __name__ == "__main__":
    tests = [f for name, f in sorted(globals().items()) if name.startswith("test_") and callable(f)]
    for t in tests:
        t()
        print("ok", t.__name__)
    print(f"{len(tests)} tests passed")
