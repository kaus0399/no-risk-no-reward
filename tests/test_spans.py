"""Hand-traced cases of lowblock.spans on SYNTHETIC data only (no club, player or match data). Runs under pytest, or on its own:
  PYTHONPATH=src python tests/test_spans.py"""
import numpy as np
import pandas as pd

from lowblock import spans
from lowblock.config import DEFAULT

DT = DEFAULT.frames.dt


def attacks(rows):
    """One action window per row: (possession, tau0, nok, t_end); one match, one team, opponent 2."""
    return pd.DataFrame([{"season": "20242025", "sb_match_id": 1, "possession": p, "period": 1, "team_id": 1, "opp_id": 2, "t_end": te, "tau0": t, "nok": k} for p, t, k, te in rows])


def test_attack_spans_hand_traced():
    S = spans.attack_spans(attacks([(1, 105.0, 3, 110.0), (1, 100.0, 26, 110.0),         # 1: the earlier window is the first one
                                    (2, 300.0, 60, 320.0),                                 # 2: the own frames run past the 10 s span start
                                    (3, 500.0, 5, 499.0),                                  # 3: the first window comes after the attack's end
                                    (4, 700.0, 0, 710.0)])).set_index("possession")       # 4: no own frame before the first action
    assert S.t_first.tolist() == [100.0, 300.0, 500.0, 700.0] and S.nok_first.tolist() == [26, 60, 5, 0]
    assert np.allclose(S.t_ctx, [100.0 - DT * 25, 300.0 - DT * 59, 500.0 - DT * 4, 700.0])
    assert np.allclose(S.t_start, [95.0, 290.0, 499.2, 700.0])                             # max(t_ctx, t_first - 10)
    assert S.t_stop.tolist() == [110.0, 320.0, 500.0, 710.0]                               # max(t_end, t_first)


def test_own_frames_end_at_a_break_or_a_dead_ball():
    touch = np.ones((3, 8), bool)
    touch[1, 5] = False                                                                    # 1: the opponent last on the ball at frame 5
    live = np.ones((3, 8), bool)
    live[2, 3] = False                                                                     # 2: the ball dead at frame 3 (a stoppage in a feed that keeps it)
    assert spans.own_frames(touch, live).tolist() == [8, 5, 3]


def test_window_labels_hand_traced():
    a = attacks([(1, 100.0, 26, 102.0)])
    a = spans.attach(a, spans.attack_spans(a).assign(lost_att=True))
    live = np.ones((1, DEFAULT.frames.window), bool)
    live[0, 40] = False                                                                    # frame 40 (92 s) is off the tape
    shots = {("20242025", 1, 1, 1): (np.array([99.0]), np.array([0.3])), ("20242025", 1, 1, 2): (np.array([115.0, 130.0]), np.array([0.2, 0.5]))}
    L = spans.window_labels(a, np.array([100.0]), live, shots)
    tau = 100.0 - DT * np.arange(spans.LABEL_FRAMES)
    assert np.array_equal(L["y_shot"][0], tau <= 99.0 + 0.1 + 1e-9)                       # our shot at 99 s counts on frames from 99.1 s back
    assert np.allclose(L["axg"][0], np.where(L["y_shot"][0], 0.3, 0.0))
    assert np.array_equal(L["y_lost"][0], (102.0 - tau <= 5.0) & ~L["y_shot"][0])        # lost: the end within 5 s, no shot to come
    assert L["cshot"][0] and np.isclose(L["cxg"][0], 0.2)                                  # their shot 13 s after the end counts, 28 s after does not
    tauF, t_ctx = 100.0 - DT * np.arange(DEFAULT.frames.window), 100.0 - DT * 25
    assert np.array_equal(L["vctx"][0], (np.arange(DEFAULT.frames.window) < 40) & (tauF >= t_ctx - 0.05))   # on the tape since the anchor, from t_ctx (95 s)
    assert L["vctx"][0].sum() == 26 and not L["vctx"][0, 40:].any()
    assert np.array_equal(L["vsup"][0], L["vctx"][0, :spans.LABEL_FRAMES] & (tau <= 102.0 + 0.05))
    assert np.array_equal(L["vpop"][0], L["vsup"][0] & (tau >= 100.0 - 0.05)) and L["vpop"][0].sum() == 1   # only the anchor: the first action


def test_tiles_label_every_frame_of_every_span_once():
    S = spans.attack_spans(attacks([(1, 100.0, 26, 110.0), (2, 300.0, 60, 335.0), (3, 500.0, 5, 499.0), (4, 700.0, 1, 710.0)]))
    T = spans.tiles(S)
    assert T.groupby("possession").size().tolist() == [2, 5, 1, 1]           # spans of 15.0, 45.0, 0.8 and 10.0 s (51 frames: one window)
    assert np.allclose(T[T.possession == 1].t_dec, [110.0, 110.0 - DT * spans.LABEL_FRAMES])
    for p, q in T.groupby("possession"):
        s = S[S.possession == p].iloc[0]
        tau = (q.t_dec.to_numpy()[:, None] - DT * np.arange(spans.LABEL_FRAMES)[None, :]).ravel()
        on = tau[(tau >= s.t_start - 0.05) & (tau <= s.t_stop + 0.05)]
        want = np.arange(round(s.t_stop / DT), round(s.t_start / DT) - 1, -1)
        assert sorted(np.round(on / DT).astype(int).tolist()) == sorted(want.tolist())   # every span frame once, none twice


if __name__ == "__main__":
    tests = [f for name, f in sorted(globals().items()) if name.startswith("test_") and callable(f)]
    for t in tests:
        t()
        print("ok", t.__name__)
    print(f"{len(tests)} tests passed")
