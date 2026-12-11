"""The frozen graph read at each decision's decision frame.

For every decision of the frame table, in window-file order, embed_fold() gives: the 128 numbers the heads read, the graph's
own five logits and calibrated probabilities, the node embeddings of the ball and the 11 attacking slots (the last spatial
layer at the decision frame, 96 numbers each), the validation flag of the decision's match, and its outcome labels. The
labels stay the decision's own, anchored at the strike frame (row 0 of the saved window).

A decision stepped back by s model frames (the frame table's frame_shift) is read from rows s .. s + 48 of its saved
101-frame window, with positions, ball height, kinematics flags and validity shifted together. The graph's two time layers
reach 48 frames back, so these 49 frames are everything the decision frame's output can read.
"""
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from lowblock.config import DEFAULT
from lowblock.train import is_validation

BATCH = 256                       # windows per forward pass
KEPT_NODES = 12                   # the ball and the 11 attacking slots


def forward(net, N, BZ, gk, kin, valid, device="cpu", nodes=False):
    """The frozen graph on windows whose index 0 is the frame read (N [n, T, 23, 6], BZ [n, T, 2], gk [n, 22], kin [n, T],
    valid [n, T]; T at least the RF + 1 frames the graph reads, only those are used): that frame's five logits [n, 5] and 128
    numbers [n, 128], and with nodes=True its node embeddings of the ball and the 11 attacking slots [n, 12, 96]."""
    dev, T = torch.device(device), net.RF + 1
    Z, H, X = [np.empty((0, 5), np.float32)], [np.empty((0, net.cfg.width), np.float32)], [np.empty((0, KEPT_NODES, net.cfg.hidden), np.float32)]
    with torch.no_grad():
        for i in range(0, len(N), BATCH):
            b = slice(i, i + BATCH)
            tN, tB = torch.from_numpy(np.ascontiguousarray(N[b, :T])).to(dev, torch.float32), torch.from_numpy(np.ascontiguousarray(BZ[b, :T])).to(dev, torch.float32)
            tg, tk = torch.from_numpy(np.ascontiguousarray(gk[b])).to(dev), torch.from_numpy(np.ascontiguousarray(kin[b, :T])).to(dev, torch.int64)
            lg, h = net.latest(tN, tB, tg, tk, torch.from_numpy(np.ascontiguousarray(valid[b, :T])).to(dev))
            Z.append(lg.float().cpu().numpy()), H.append(h.float().cpu().numpy())
            if nodes:
                X.append(net.nodes(tN[:, :1], tB[:, :1], tg, tk[:, :1])[:, 0, :KEPT_NODES].float().cpu().numpy())
    return np.concatenate(Z), np.concatenate(H), (np.concatenate(X) if nodes else None)


def calibrated(z, cal):
    """The graph's own probabilities from its logits z [n, 5] and its calibration cal [5, 2] (scale, shift on the logit)."""
    return 1 / (1 + np.exp(-(z.astype(np.float64) * cal[None, :, 0] + cal[None, :, 1])))


def shifted(a, s, T):
    """Rows s .. s + T - 1 of each window: a [n, 101, ...], s [n] -> [n, T, ...]."""
    idx = s[:, None] + np.arange(T)[None, :]
    return a[np.arange(len(s))[:, None], idx]


def _shift_of(frame_shift, group, aid):
    """Each window's frame shift, NaN for a window that is not a decision of the frame table."""
    return frame_shift.reindex(pd.MultiIndex.from_arrays([np.full(len(aid), group), aid])).to_numpy()


def embed_fold(net, cal, frame_shift, windows_dir, labels_dir, device="cpu", files=None):
    """Embed the decisions of the frame table with one fold's frozen graph (model.load).

    frame_shift: Series of model frames stepped back, indexed by (group, attempt_id); its rows are the decisions embedded.
    files: the window files to read (default every file, in name order). Returns (E, nodes): E a dict of arrays, one row per
    decision (group, attempt_id, season, val, h [n, 128], z [n, 5] logits, lost, shot, axg, frame_shift, blind [n, 5]
    calibrated probabilities), and nodes [n, 12, 96] (the ball, then the 11 attacking slots).
    """
    T = net.RF + 1
    every = files is None
    files = sorted(Path(windows_dir).glob("*.npz")) if every else files
    acc = {k: [] for k in ("group", "attempt_id", "season", "val", "h", "z", "lost", "shot", "axg", "frame_shift")}
    nodes = []
    for p in files:
        g, season = p.name.split("_")[:2]
        z, y = np.load(p), np.load(Path(labels_dir) / p.name)
        aid = z["attempt_id"]
        assert np.array_equal(aid, y["attempt_id"]), f"{p.name}: windows and labels do not line up"
        s = _shift_of(frame_shift, g, aid)
        sel = np.where(np.isfinite(s))[0]
        if not len(sel):
            continue
        assert y["vpop"][sel, 0].all(), "a decision is outside the population at its strike frame"
        s = s[sel].astype(int)
        lg, h, x = forward(net, shifted(z["N"][sel], s, T), shifted(z["BZ"][sel], s, T), z["gk"][sel], shifted(z["kin"][sel], s, T), shifted(y["vctx"][sel], s, T), device, nodes=True)
        acc["h"].append(h), acc["z"].append(lg), nodes.append(x)          # row 0 of the shifted window = the decision frame
        acc["group"].append(np.full(len(sel), g)), acc["attempt_id"].append(aid[sel]), acc["season"].append(np.full(len(sel), season))
        acc["val"].append(np.full(len(sel), is_validation(p.name)))
        acc["lost"].append(y["y_lost"][sel, 0]), acc["shot"].append(y["y_shot"][sel, 0]), acc["axg"].append(y["axg"][sel, 0])
        acc["frame_shift"].append(s.astype(np.int8))
    E = {k: np.concatenate(v) for k, v in acc.items()}
    nodes = np.concatenate(nodes)
    assert not every or len(E["h"]) == len(frame_shift), "a decision of the frame table has no saved window"
    assert np.isfinite(E["h"]).all() and np.isfinite(E["z"]).all() and np.isfinite(nodes).all(), "NaN in the embeddings"
    E["blind"] = calibrated(E["z"], cal).astype(np.float32)
    return E, nodes


def decision_frame(group, attempt_id, frame_shift, windows_dir, cfg=DEFAULT):
    """The tracking at each decision's decision frame (row frame_shift of its saved window), [n, 23, 6] float32, in the
    order given. Every decision must have a saved window."""
    n = len(group)
    key = pd.Series(np.arange(n), index=pd.MultiIndex.from_arrays([np.asarray(group), np.asarray(attempt_id)]))
    s_all = np.asarray(frame_shift).astype(int)
    N0 = np.full((n, cfg.frames.nodes, cfg.frames.features), np.nan, np.float32)
    seen = np.zeros(n, bool)
    for f in sorted(Path(windows_dir).glob("*.npz")):
        g = f.name.split("_")[0]
        z = np.load(f)
        ix = key.reindex(pd.MultiIndex.from_arrays([np.full(len(z["attempt_id"]), g), z["attempt_id"]])).to_numpy()
        m = np.isfinite(ix)
        if m.any():
            r = ix[m].astype(int)
            N0[r] = z["N"][m][np.arange(int(m.sum())), s_all[r]]
            seen[r] = True
    assert seen.all(), "a decision has no saved window"
    return N0
