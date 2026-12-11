"""The frozen graph's reading of every decision at its decision frame, one leave-one-season-out fold at a time: the inputs of
run_heads.py.

  LOWBLOCK_DATA_ROOT=<data root> PYTHONPATH=src python scripts/run_embed.py [--device cpu|cuda|mps] [--folds ...]
      [--emb emb] [--nodes nodes] [--windows <folder>] [--labels <folder>]

For each fold, the fold's frozen graph (io.graph_path) reads every decision of the frame table at its decision frame: rows
frame_shift .. frame_shift + 48 of its saved window (lowblock.embed.embed_fold). It writes, under derived/, row for row in the
window files' order (the order run_heads.py reads them in):
  <emb>/fold_<season>.npz     group, attempt_id, season, val, h [n, 128], z [n, 5], lost, shot, axg, frame_shift, blind [n, 5]
  <nodes>/fold_<season>.npy   [n, 12, 96]: the ball's and the 11 attacking slots' node embeddings at the decision frame
A fold whose two files exist is skipped, so the run resumes; files are written under a temporary name and then renamed.
--windows / --labels: the per-match folders of windows and window labels under derived/ (default: the io inputs windows and
window_labels).
Device: on the CPU (six threads) a fold takes about half an hour. --device cuda or mps runs the graph on a GPU; its values differ
from the CPU's by about 1e-6. An operation the GPU lacks runs on the CPU (PYTORCH_ENABLE_MPS_FALLBACK, set here before
torch loads).
"""
import argparse
import json
import os
import time

os.environ.setdefault("PYTORCH_ENABLE_MPS_FALLBACK", "1")
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import torch  # noqa: E402

from lowblock import embed, io, model  # noqa: E402
from lowblock.config import DEFAULT, HEAD_FIT  # noqa: E402

KEY = ["group", "attempt_id"]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--device", default="cpu", choices=("cpu", "cuda", "mps"))
    ap.add_argument("--folds", nargs="+", default=list(DEFAULT.seasons.all))
    ap.add_argument("--emb", default=f"{io.OUTPUT_PREFIX}emb", help="folder under derived/ for fold_<season>.npz")
    ap.add_argument("--nodes", default=f"{io.OUTPUT_PREFIX}nodes", help="folder under derived/ for fold_<season>.npy")
    ap.add_argument("--windows", default=None, help="folder under derived/ with the per-match windows (default: the windows input)")
    ap.add_argument("--labels", default=None, help="folder under derived/ with the per-match window labels (default: the window_labels input)")
    a = ap.parse_args()
    torch.set_num_threads(HEAD_FIT.cpu_threads)
    t0 = time.time()
    windows = io.derived() / a.windows if a.windows else io.inp("windows")
    labels = io.derived() / a.labels if a.labels else io.inp("window_labels")
    emb_dir, nodes_dir = io.derived() / a.emb, io.derived() / a.nodes
    for d in (emb_dir, nodes_dir):
        d.mkdir(exist_ok=True)
    F = pd.read_parquet(io.inp("frame_table"), columns=KEY + ["frame_shift"])
    shift = F.set_index(KEY).frame_shift
    for held in a.folds:
        fe, fn = emb_dir / f"fold_{held}.npz", nodes_dir / f"fold_{held}.npy"
        if fe.exists() and fn.exists():
            continue
        assert not (fe.exists() or fn.exists()), f"fold {held}: one of its two files exists without the other"
        net, cal = model.load(io.graph_path(held), device=a.device)
        E, nodes = embed.embed_fold(net, cal, shift, windows, labels, device=a.device)
        with open(fe.with_name(fe.name + ".tmp"), "wb") as fh:
            np.savez(fh, **E)
        with open(fn.with_name(fn.name + ".tmp"), "wb") as fh:
            np.save(fh, nodes)
        os.replace(fe.with_name(fe.name + ".tmp"), fe)
        os.replace(fn.with_name(fn.name + ".tmp"), fn)
        print(json.dumps({"fold": held, "decisions": int(len(E["h"])), "device": a.device, "minutes": round((time.time() - t0) / 60, 1)}), flush=True)


if __name__ == "__main__":
    main()
