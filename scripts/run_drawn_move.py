"""Run the drawn-move check alone (lowblock.analysis.drawn_move.release) and write it under derived/analysis_<tag>/, never
overwriting. CPU; prints aggregates.

  LOWBLOCK_DATA_ROOT=<data root> PYTHONPATH=src python scripts/run_drawn_move.py <tag> [--receiver D] [--threads N]

Reads its inputs as run_analysis does (run_analysis.read: the frame table, the final labels, the pairs and every two-pass move
built by lowblock.analysis.two_pass), the receiver scores (--receiver: the heads' population) and, per fold, the frozen graph
and the saved completion and V_mix heads. Writes drawn_move.csv (the pairs whose pass 2 is in the heads' population),
drawn_move_all_pairs.csv, drawn_move_support.csv, drawn_move_support_all_pairs.csv, drawn_move_coverage.csv,
drawn_move_pairs.parquet and analysis.json.
"""
import argparse
import json
import time

import numpy as np
import pandas as pd
import torch

import run_analysis as RA
from lowblock import io
from lowblock.analysis import drawn_move

KEY = ["group", "attempt_id"]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("tag")
    ap.add_argument("--receiver", default=f"{io.OUTPUT_PREFIX}receiver")
    ap.add_argument("--threads", type=int, default=4)
    a = ap.parse_args()
    torch.set_num_threads(a.threads)
    t0 = time.time()
    out, der = io.out(f"analysis_{a.tag}"), io.derived()
    F = RA.read("frame_table", KEY + ["frame_shift", "onb", "gap_passer_new", "left_early"])
    pop = pd.concat([pd.DataFrame({c: np.load(f)[c] for c in KEY}) for f in sorted((der / a.receiver).glob("fold_*.npz"))], ignore_index=True).astype({"group": str})
    pairs, moves = RA.two_pass_samples()
    tables, entry, R = drawn_move.release(pairs, moves, F, RA.read("labels", KEY + ["k_f3B"]), pop, RA.folders(), RA.layoff_table())
    entry["minutes"] = round((time.time() - t0) / 60, 1)
    entry["threads"] = torch.get_num_threads()
    out.mkdir(parents=True)
    for name, T in tables.items():
        T.to_csv(out / f"{name}.csv", index=False)
    R.to_parquet(out / "drawn_move_pairs.parquet", index=False)
    (out / "analysis.json").write_text(json.dumps({"drawn move": entry}, indent=1, default=float))
    pd.set_option("display.width", 320, "display.max_columns", 30, "display.max_colwidth", 40)
    print(json.dumps({k: v for k, v in entry.items() if k != "coverage"}, indent=1, default=float))
    for name in ("drawn_move", "drawn_move_all_pairs", "drawn_move_support", "drawn_move_support_all_pairs"):
        print(f"\n{name}\n", tables[name].to_string(index=False))


if __name__ == "__main__":
    main()
