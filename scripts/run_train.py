"""Train the graph, one leave-one-season-out fold at a time (lowblock.train.train_fold).

  LOWBLOCK_DATA_ROOT=<data root> PYTHONPATH=src python scripts/run_train.py [--device cpu|cuda|mps] [--folds ...]

Reads the tiles and their labels (scripts/run_windows.py tiles) and writes, under derived/, for each held-out season:
  graphs/fold_<season>/graph.pt     the trained graph with its calibration (read by every later stage, io.graph_path)
  graphs/fold_<season>/graph.state.pt   the best state so far, rewritten during training
  graphs/fold_<season>/train.json   the fold's settings, training history, calibration and self-tests
A fold whose graph.pt exists is skipped. Training a fold takes many hours on a GPU; the settings are in
lowblock.config.GRAPH_TRAINING.
"""
import argparse
import json
import os

os.environ.setdefault("PYTORCH_ENABLE_MPS_FALLBACK", "1")
from lowblock import io, train  # noqa: E402
from lowblock.config import DEFAULT  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--device", default="cpu", choices=("cpu", "cuda", "mps"))
    ap.add_argument("--folds", nargs="+", default=list(DEFAULT.seasons.all), help="the held-out seasons to train")
    a = ap.parse_args()
    for held in a.folds:
        out = io.inp("graphs") / f"fold_{held}"
        if (out / "graph.pt").exists():
            print(f"fold {held}: graph.pt exists, skipped", flush=True)
            continue
        info = train.train_fold(held, io.inp("tiles"), io.inp("tile_labels"), out, device=a.device)
        print(json.dumps({"fold": held, "best_epoch": info["best_epoch"], "minutes": info["minutes"]}), flush=True)


if __name__ == "__main__":
    main()
