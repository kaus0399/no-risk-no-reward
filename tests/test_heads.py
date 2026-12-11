"""Tests of the heads on SYNTHETIC data only (no club, player or match data). Runs under pytest, or on its own:
  PYTHONPATH=src python tests/test_heads.py"""
import tempfile
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from lowblock import decisions, heads
from lowblock.config import DEFAULT, OPTIONS

SEASONS = DEFAULT.seasons.all[:3]
HELD = SEASONS[0]
A = len(OPTIONS)
Q_COLS = [f"{c}_{j}" for j in range(A) for c in ("pt", "ps", "pb", "xg")]


def fold(n=1500, dim=16, seed=0):
    """A synthetic fold: stand-ins for the 128 numbers, seasons, validation matches, the option played, and outcomes that
    depend on both."""
    rng = np.random.default_rng(seed)
    h = rng.normal(size=(n, dim)).astype(np.float32)
    k = rng.integers(0, A, n)
    z = 0.5 * h @ rng.normal(size=(dim, 3)) + 0.5 * rng.normal(size=(A, 3))[k] - 1.0
    u = rng.random((n, 3))
    E = {"group": np.full(n, "g"), "attempt_id": np.arange(n), "season": np.array(SEASONS)[rng.integers(0, len(SEASONS), n)],
         "val": rng.random(n) < 0.2, "h": h, "lost": u[:, 0] < 1 / (1 + np.exp(-z[:, 0])), "shot": u[:, 1] < 1 / (1 + np.exp(-z[:, 1])),
         "axg": rng.uniform(0.02, 0.4, n).astype(np.float32), "frame_shift": rng.integers(0, 3, n).astype(np.int8)}
    filtered = rng.random(n) < 0.85
    brk = np.where(filtered, (u[:, 2] < 1 / (1 + np.exp(-z[:, 2]))).astype(float), np.nan)
    return E, k, filtered, brk


def receiver_data(n=1200, seed=1):
    """Synthetic receiver rows: the tracking at the decision frame, node embeddings in which the recipient carries a signal,
    and labels."""
    rng = np.random.default_rng(seed)
    N0 = (10 * rng.normal(size=(n, 23, 6))).astype(np.float32)
    N0[:, 0, 4:6] = rng.normal(size=(n, 2))                                  # ball acceleration mostly under the limit
    N0[:, 0, 4][::25] = 9.0                                                  # ... and some balls already struck
    gone = rng.random((n, 23)) < 0.1
    gone[:, 0] = False
    N0[gone] = np.nan
    onb = rng.integers(0, 11, n)
    cand = np.isfinite(N0[:, 1:12, 0]) & (np.arange(11)[None, :] != onb[:, None])
    pick = np.array([rng.choice(np.where(c)[0]) if c.any() else -1 for c in cand])
    completed = rng.random(n) < 0.7
    labels = pd.DataFrame({"group": "g", "attempt_id": np.arange(n), "season": np.array(SEASONS)[rng.integers(0, len(SEASONS), n)], "val": rng.random(n) < 0.2,
                           "onb": onb, "rec_slot": np.where(completed, pick, -1), "tgt_slot": np.where(~completed, pick, -1),
                           "a_row": completed & (pick >= 0), "f_row": ~completed & (pick >= 0)})
    nodes = rng.normal(size=(n, 12, 8)).astype(np.float32)
    has = pick >= 0
    nodes[np.where(has)[0], 1 + pick[has]] += 1.5
    return labels, N0, rng.normal(size=(n, 16)).astype(np.float32), nodes


def test_fit_shapes_and_same_result_under_one_seed():
    E, _, _, _ = fold()
    te, tr, va = heads.splits(E["season"], E["val"], HELD)
    X, Y = E["h"], np.stack([E["lost"], E["shot"]], 1).astype(np.float32)
    runs = [heads.fit(X[tr], Y[tr], X[va], Y[va], 2) for _ in range(2)]
    p = [heads.predict(net, t, X[te]) for net, t, _ in runs]
    assert p[0].shape == (te.sum(), 2) and len(runs[0][1]) == 2
    assert np.array_equal(p[0], p[1]) and runs[0][2] == runs[1][2]
    assert ((p[0] > 0) & (p[0] < 1)).all()
    net, t, _ = heads.fit(X[tr], Y[tr, 0], X[va], Y[va, 0], 3)
    assert heads.predict(net, t, X[te]).shape == (te.sum(),) and len(t) == 1
    other = heads.predict(*heads.fit(X[tr], Y[tr], X[va], Y[va], 3)[:2], X[te])
    assert not np.array_equal(p[0], other)                                   # another seed, another head


def saved_and_loaded(saved):
    """The heads after a round trip through a fold_<season>.pt file."""
    with tempfile.TemporaryDirectory() as d:
        torch.save({"fold": HELD, "part": saved}, Path(d) / f"fold_{HELD}.pt")
        return heads.load(Path(d) / f"fold_{HELD}.pt")["part"]


def test_kept_drops_far_passers_and_flagged_step_backs():
    far = DEFAULT.data_errors.passer_far_m
    F = pd.DataFrame({"gap_passer_new": [3.0, far, far + 0.5, np.nan, 3.0], "left_early": [False, False, False, False, True]})
    m = decisions.kept(F)
    assert m.dtype == bool and m.tolist() == [True, True, False, True, False]


def test_state_heads_table_and_saved_heads():
    E, _, filt, brk = fold()
    O, log, saved = heads.state_heads(E, filt, brk, HELD)
    te = E["season"] == HELD
    assert len(O) == te.sum() and (O.season == HELD).all()
    assert (O.p_break.isna().to_numpy() == ~filt[te]).all()                  # the break is read on FILTERED decisions only
    assert np.allclose(O.xg, O.p_shot * log["xg_constant"])
    for c in ("p_turn", "p_shot", "p_break_unfiltered"):
        assert O[c].between(0, 1).all()
    assert O.equals(heads.state_heads(E, filt, brk, HELD)[0])
    p = heads.predict_state(saved_and_loaded(saved), E["h"][te])            # the saved heads give the held-out scores exactly
    assert all(np.array_equal(p[a], O[b].to_numpy()) for a, b in (("p_turn", "p_turn"), ("p_shot", "p_shot"), ("xg", "xg"), ("p_break", "p_break_unfiltered")))


def test_option_heads_ensemble_and_propensity():
    E, k, filt, brk = fold()
    tabs = [heads.option_heads(E, k, filt, brk, HELD, s)[0] for s in (2, 3)]
    assert all(set(Q_COLS) <= set(t.columns) and len(t) == (E["season"] == HELD).sum() for t in tabs)
    assert ((tabs[0][Q_COLS[:3]] > 0) & (tabs[0][Q_COLS[:3]] < 1)).all().all()
    assert tabs[0].equals(heads.option_heads(E, k, filt, brk, HELD, 2)[0])
    ens = heads.ensemble(tabs)
    assert np.allclose(ens[Q_COLS].to_numpy(), (tabs[0][Q_COLS].to_numpy() + tabs[1][Q_COLS].to_numpy()) / 2)
    P, log, _ = heads.propensity(E, k, HELD)
    p = P[[f"p_{j}" for j in range(A)]].to_numpy(float)
    assert p.shape == (len(ens), A) and np.abs(p.sum(1) - 1).max() < 1e-5      # probabilities sum to 1 (stored as float32)
    assert P.equals(heads.propensity(E, k, HELD)[0])


def test_saved_vmix_heads_give_the_held_out_vmix_exactly():
    E, k, filt, brk = fold()
    fits = [heads.option_heads(E, k, filt, brk, HELD, s) for s in (2, 3)]
    P, _, saved_p = heads.propensity(E, k, HELD)
    V = heads.vmix(P, heads.ensemble([f[0] for f in fits]))
    saved = saved_and_loaded({"options": [f[2] for f in fits], "propensity": saved_p})
    te = E["season"] == HELD
    o = heads.predict_options(saved["options"][0], E["h"][te])
    assert all(np.array_equal(o[c], fits[0][0][c].to_numpy()) for c in Q_COLS)                # one seed's table, from the saved heads
    assert np.array_equal(heads.predict_propensity(saved["propensity"], E["h"][te]).astype(np.float32), P[[f"p_{j}" for j in range(A)]].to_numpy())
    v = heads.predict_vmix(saved, E["h"][te])                                 # V_mix on any reading, the held-out ones exactly
    assert all(np.array_equal(v[c], V[c].to_numpy()) for c in ("p_turn", "p_break", "p_shot"))


def test_vmix_stays_between_the_smallest_and_largest_q():
    E, k, filt, brk = fold()
    ens = heads.ensemble([heads.option_heads(E, k, filt, brk, HELD, s)[0] for s in (2, 3)])
    P, _, _ = heads.propensity(E, k, HELD)
    V = heads.vmix(P, ens)
    assert len(V) == len(ens) and (V[heads.KEY].to_numpy() == ens[heads.KEY].to_numpy()).all()
    for name, c in (("p_turn", "pt"), ("p_break", "pb"), ("p_shot", "ps")):
        Q = ens[[f"{c}_{j}" for j in range(A)]].to_numpy()
        assert ((V[name] >= Q.min(1) - 1e-12) & (V[name] <= Q.max(1) + 1e-12)).all()
    rng = np.random.default_rng(5)                                           # any probabilities over the options, any Q
    Pr = P.copy()
    Pr[[f"p_{j}" for j in range(A)]] = rng.dirichlet(np.ones(A), len(P)).astype(np.float32)
    Qr = ens.copy()
    Qr[Q_COLS] = rng.random((len(ens), len(Q_COLS)))
    V = heads.vmix(Pr, Qr)
    Q = Qr[[f"pb_{j}" for j in range(A)]].to_numpy()
    assert ((V.p_break >= Q.min(1) - 1e-6) & (V.p_break <= Q.max(1) + 1e-6)).all()


def test_vmix_over_the_possible_options():
    E, k, filt, brk = fold()
    fits = [heads.option_heads(E, k, filt, brk, HELD, s) for s in (2, 3)]
    ens = heads.ensemble([f[0] for f in fits])
    P, _, saved_p = heads.propensity(E, k, HELD)
    lay = OPTIONS.index("lay-off")
    lo = np.arange(len(ens)) % 3 == 0                                        # the lay-off possible at one decision in three
    possible = heads.possible_options(lo)
    assert possible[:, lay].tolist() == lo.tolist() and possible[:, [j for j in range(A) if j != lay]].all()
    V, V_all, V_mix = heads.vmix(P, ens, possible), heads.vmix(P, ens, np.ones((len(ens), A), bool)), heads.vmix(P, ens)
    for c in ("p_turn", "p_break", "p_shot"):                                # every option possible: V is sum P x Q, exactly
        assert np.array_equal(V_all[c].to_numpy(), V_mix[c].to_numpy()) and np.array_equal(V[c].to_numpy()[lo], V_mix[c].to_numpy()[lo])
    p = P.set_index(heads.KEY).reindex(pd.MultiIndex.from_frame(ens[heads.KEY]))[[f"p_{j}" for j in range(A)]].to_numpy(float)
    for name, c in (("p_turn", "pt"), ("p_break", "pb"), ("p_shot", "ps")):
        Q = ens[[f"{c}_{j}" for j in range(A)]].to_numpy()
        w = np.where(possible, p, 0.0)
        want = np.where(lo, (p * Q).sum(1), (w * Q).sum(1) / w.sum(1))
        assert np.allclose(V[name].to_numpy(), want, rtol=0, atol=1e-12)                                    # the impossible option's weight is removed
        Qp = np.where(possible, Q, np.nan)
        assert ((V[name] >= np.nanmin(Qp, 1) - 1e-12) & (V[name] <= np.nanmax(Qp, 1) + 1e-12)).all()      # inside the possible options' Q range
    ens2 = ens.copy()
    ens2[[f"{c}_{lay}" for c in ("pt", "pb", "ps")]] = 0.999                 # the impossible lay-off's Q does not move V
    V2 = heads.vmix(P, ens2, possible)
    assert all(np.array_equal(V2[c].to_numpy()[~lo], V[c].to_numpy()[~lo]) for c in ("p_turn", "p_break", "p_shot"))
    saved = saved_and_loaded({"options": [f[2] for f in fits], "propensity": saved_p})
    te = E["season"] == HELD
    v = heads.predict_vmix(saved, E["h"][te], possible=possible)            # the same V on any reading, from the saved heads
    assert all(np.allclose(v[c], V[c].to_numpy(), rtol=0, atol=1e-15) for c in ("p_turn", "p_break", "p_shot"))


def test_receiver_heads_probabilities_and_same_result_under_one_seed():
    labels, N0, h, nodes = receiver_data()
    S, log, saved = heads.receiver_heads(labels, N0, h, nodes, HELD)
    again, _, _ = heads.receiver_heads(labels, N0, h, nodes, HELD)
    assert all(np.array_equal(S[k], again[k], equal_nan=S[k].dtype.kind == "f") for k in S)
    te = (labels.season == HELD).to_numpy() & (np.hypot(N0[:, 0, 4], N0[:, 0, 5]) < DEFAULT.receiver.max_ball_acc)
    assert S["PA"].shape == (te.sum(), 11) and S["C"].shape == (te.sum(), 11)
    cand = np.isfinite(N0[te][:, 1:12, 0]) & (np.arange(11)[None, :] != labels.onb.to_numpy()[te][:, None])
    assert (np.isfinite(S["PA"]) == cand).all() and (np.isfinite(S["C"]) == cand).all()        # only candidates are scored
    assert np.abs(np.nansum(S["PA"].astype(float), 1)[cand.any(1)] - 1).max() < 1e-5            # who receives: sums to 1
    assert ((S["C"][cand] > 0) & (S["C"][cand] < 1)).all()
    assert log["A_held_out"]["top1"] > log["A_held_out"]["baseline_nearest_top1"]               # the planted signal is found
    PA, C = heads.predict_receiver(saved_and_loaded(saved), N0[te], h[te], nodes[te], labels.onb.to_numpy()[te])
    assert np.array_equal(PA.astype(np.float32), S["PA"], equal_nan=True) and np.array_equal(C.astype(np.float32), S["C"], equal_nan=True)


if __name__ == "__main__":
    tests = [f for name, f in sorted(globals().items()) if name.startswith("test_") and callable(f)]
    for t in tests:
        t()
        print("ok", t.__name__)
    print(f"{len(tests)} tests passed")
