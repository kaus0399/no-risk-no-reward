"""Tests of the graph and its training on SYNTHETIC data only (no club, player or match data). CPU. Runs under
pytest, or on its own:
  PYTHONPATH=src python tests/test_model.py"""
import dataclasses
import tempfile
from pathlib import Path

import numpy as np
import torch

from lowblock import embed, model, train
from lowblock.config import DEFAULT, GRAPH, GRAPH_TRAINING

LF, W = GRAPH.loss_frames, DEFAULT.frames.window


def windows(n, seed=0):
    """Synthetic windows of 101 frames: positions, velocities, accelerations (two absent players), ball height, flags."""
    rng = np.random.default_rng(seed)
    N = rng.normal(size=(n, W, 23, 6)).astype(np.float32)
    N[..., :2] *= 20
    N[:, :, 5:7] = np.nan
    gk = np.zeros((n, 22), bool)
    gk[:, 11] = True
    return {"N": N, "BZ": rng.normal(size=(n, W, 2)).astype(np.float32), "gk": gk, "kin": np.full((n, W), 2, np.int8),
            "vctx": np.ones((n, W), bool)}


def labels(n, seed=0):
    rng = np.random.default_rng(seed)
    return {"y_lost": rng.random((n, LF)) < 0.2, "y_shot": rng.random((n, LF)) < 0.2, "axg": rng.uniform(0, 0.5, (n, LF)).astype(np.float32),
            "cshot": rng.random(n) < 0.3, "cxg": rng.uniform(0, 0.5, n).astype(np.float32), "vpop": np.ones((n, LF), bool)}


def test_latest_frame_equals_the_full_forward_pass():
    torch.manual_seed(0)
    net = model.Net().eval()
    w = windows(3)
    T = net.T_in
    args = [torch.from_numpy(w["N"][:, :T]), torch.from_numpy(w["BZ"][:, :T]), torch.from_numpy(w["gk"]), torch.from_numpy(w["kin"][:, :T]).long()]
    with torch.no_grad():
        z = net(*args, torch.from_numpy(w["vctx"][:, :T]))
        lg, h = net.latest(*args, torch.from_numpy(w["vctx"][:, :T]))
        x = net.nodes(args[0][:, :1], args[1][:, :1], args[2], args[3][:, :1])
    assert z.shape == (3, LF, 5) and lg.shape == (3, 5) and h.shape == (3, GRAPH.width) and x.shape == (3, 1, 23, GRAPH.hidden)
    assert float((lg - z[:, 0]).abs().max()) < 1e-4


def test_the_graph_is_causal_and_has_no_clock():
    torch.manual_seed(0)
    net, y = model.Net(), labels(4)
    Dt = {k: (v[:, :net.T_in] if k in ("N", "BZ", "kin", "vctx") else v) for k, v in windows(4).items()}
    Dt |= {"lost": y["y_lost"], "shot": y["y_shot"], "axg": y["axg"], "cshot": np.repeat(y["cshot"][:, None], LF, 1),
           "cxg": np.repeat(y["cxg"][:, None], LF, 1), "vpop": y["vpop"]}
    r = train.selftest(net, Dt, torch.device("cpu"))
    assert r["later_frames_changed_earlier_outputs_moved_by"] < 1e-6
    assert r["frames_beyond_the_look_back_removed_outputs_moved_by"] < GRAPH_TRAINING.causal_tolerance
    assert r["slid_window_same_frames_outputs_differ_by"] < 1e-4
    assert r["later_frames_changed_their_own_outputs_moved_by"] > 0          # the test does change something


def test_platt_finds_a_known_scale_and_shift():
    rng = np.random.default_rng(0)
    z = rng.normal(size=40000)
    t = (rng.random(z.size) < 1 / (1 + np.exp(-(0.5 * z - 1.0)))).astype(float)
    a, b = train.platt(z, t, np.ones(z.size, bool))
    assert abs(a - 0.5) < 0.05 and abs(b + 1.0) < 0.05
    assert train.platt(z[:10], t[:10], np.ones(10, bool)) == (1.0, 0.0)    # too few frames: no calibration


def test_train_fold_writes_a_graph_that_loads():
    held, season = DEFAULT.seasons.all[0], DEFAULT.seasons.all[1]
    names, i = [], 0
    while len(names) < 2:                                                    # one validation and one training match file
        name = f"g_{season}_{i:04d}.npz"
        if train.is_validation(name) == (len(names) == 0):
            names.append(name)
        i += 1
    with tempfile.TemporaryDirectory() as d:
        tiles, tl, out = Path(d) / "tiles", Path(d) / "tile_labels", Path(d) / "fold"
        tiles.mkdir(), tl.mkdir()
        for j, name in enumerate(names):
            w, y = windows(6, j), labels(6, j)
            np.savez(tiles / name, attempt_id=np.arange(6), N=w["N"], BZ=w["BZ"], gk=w["gk"], kin=w["kin"])
            np.savez(tl / name, attempt_id=np.arange(6), vctx=w["vctx"], **y)
        info = train.train_fold(held, tiles, tl, out, "cpu", tcfg=dataclasses.replace(GRAPH_TRAINING, max_epochs=1, batch=3, bf16=False))
        ck = torch.load(out / "graph.pt", map_location="cpu")
        assert {"K", "state", "cal"} <= set(ck) and ck["K"] == DEFAULT.frames.lookback_per_layer
        net, cal = model.load(out / "graph.pt")
        assert cal.shape == (5, 2) and info["windows_train"] == 6 and info["windows_val"] == 6
        w = windows(2)
        s = np.array([0, 2])
        Nw = embed.shifted(w["N"], s, net.RF + 1)
        assert Nw.shape == (2, net.RF + 1, 23, 6) and np.array_equal(Nw[1, 0], w["N"][1, 2], equal_nan=True)


if __name__ == "__main__":
    tests = [f for name, f in sorted(globals().items()) if name.startswith("test_") and callable(f)]
    for t in tests:
        t()
        print("ok", t.__name__)
    print(f"{len(tests)} tests passed")
