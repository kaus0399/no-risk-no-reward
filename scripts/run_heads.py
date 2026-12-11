"""Fit every head on the frozen graph's embeddings, one leave-one-season-out fold at a time, and write the held-out scores and
the fitted state, receiver and completion heads. CPU.

  LOWBLOCK_DATA_ROOT=<data root> PYTHONPATH=src python scripts/run_heads.py [--emb emb] [--nodes nodes] [--folds ...]

Reads, under derived/: the frame table (each decision's frame shift and data-error measures), the decision table (season,
FILTERED, clean break), the final option labels (k_f3B), the receiver labels, the windows (for the tracking at the decision
frame), the attempts' lay-off history (which decisions may play the lay-off), and per fold the embeddings
<emb>/fold_<season>.npz and the node embeddings <nodes>/fold_<season>.npy, row for row in the same order (what
lowblock.embed.embed_fold returns). They may hold every decision or the kept ones only.
Every head is fitted and scored on the kept decisions (lowblock.decisions.kept); the receiver labels keep their own row order.
Writes under derived/, never overwriting: state.parquet, opt_seed<seed>.parquet, opt_ens.parquet,
propensity.parquet, vmix.parquet (V over the options possible at each decision: lowblock.heads.vmix with
lowblock.heads.possible_options), receiver/fold_<season>.npz, heads/ with fold_<season>.pt (the fitted state,
receiver and completion heads; layout in lowblock.heads) and fits.json (the fit logs), and vmix_heads/fold_<season>.pt
(the fitted option heads of every seed and the propensity, which give V_mix on any frame: lowblock.heads.predict_vmix).
"""
import argparse
import json
import time

import numpy as np
import pandas as pd
import torch

from lowblock import embed, heads, io
from lowblock.analysis import validation as VA
from lowblock.config import DEFAULT, HEAD_FIT
from lowblock.decisions import kept

KEY = heads.KEY


def keys(E):
    return pd.MultiIndex.from_arrays([E["group"].astype(str), E["attempt_id"]])


def fold_inputs(held, emb, keep, D, K):
    """The fold's embeddings (every row), the kept rows, their option labels and their rows of the decision table."""
    E = dict(np.load(io.derived() / emb / f"fold_{held}.npz"))
    m = keys(E).isin(keep)
    Ek = {k: v[m] for k, v in E.items()}
    q = D.reindex(keys(Ek))
    assert q.season.notna().all() and (q.season.astype(str).to_numpy() == Ek["season"].astype(str)).all(), "embeddings and the decision table disagree"
    k = K.reindex(keys(Ek)).to_numpy()
    assert np.isfinite(k).all(), "a kept decision has no option label"
    return E, Ek, k.astype(int), q


def vmix_fold(Ek, k, q, held, seeds):
    """The fold's option heads (a held-out table per seed) and propensity (its table), with the fit logs and the fold's
    saved V_mix heads."""
    tables, logs, saved = {}, {}, {"fold": held, "seeds": list(seeds), "options": []}
    for s in seeds:
        tables[s], logs[f"{held} options seed {s}"], sv = heads.option_heads(Ek, k, q.filtered.to_numpy(bool), q.brk.to_numpy(float), held, s)
        saved["options"].append(sv)
    P, logs[f"{held} propensity"], saved["propensity"] = heads.propensity(Ek, k, held)
    return tables, P, logs, saved


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--emb", default=f"{io.OUTPUT_PREFIX}emb", help="folder under derived/ with fold_<season>.npz")
    ap.add_argument("--nodes", default=f"{io.OUTPUT_PREFIX}nodes", help="folder under derived/ with fold_<season>.npy")
    ap.add_argument("--folds", nargs="+", default=list(DEFAULT.seasons.all))
    a = ap.parse_args()
    torch.set_num_threads(HEAD_FIT.cpu_threads)
    t0 = time.time()
    seeds = DEFAULT.heads.seeds
    out = {n: io.out(n) for n in ["state.parquet", "opt_ens.parquet", "propensity.parquet", "vmix.parquet", "receiver", "heads", "vmix_heads"] + [f"opt_seed{s}.parquet" for s in seeds]}
    F = pd.read_parquet(io.inp("frame_table"), columns=KEY + ["frame_shift", "gap_passer_new", "left_early"])
    keep = pd.MultiIndex.from_frame(F.loc[kept(F), KEY])
    D = pd.read_parquet(io.inp("decisions"), columns=KEY + ["season", "filtered", "brk"]).set_index(KEY)
    K = pd.read_parquet(io.inp("labels"), columns=KEY + ["k_f3B"]).set_index(KEY).k_f3B
    R = pd.read_parquet(io.inp("receiver_labels"), columns=KEY + ["season", "val", "onb", "rec_slot", "tgt_slot", "a_row", "f_row"])
    R = R[pd.MultiIndex.from_frame(R[KEY]).isin(keep)].reset_index(drop=True)
    rkeys = pd.MultiIndex.from_arrays([R.group.astype(str), R.attempt_id])
    r_shift = F.set_index(KEY).frame_shift.reindex(rkeys).to_numpy()
    assert np.isfinite(r_shift).all(), "a receiver row is not in the frame table"
    N0 = embed.decision_frame(R.group.astype(str).to_numpy(), R.attempt_id.to_numpy(), r_shift, io.inp("windows"))
    state, opt, prop, logs = [], {s: [] for s in seeds}, [], {}
    out["receiver"].mkdir(parents=True), out["heads"].mkdir(parents=True), out["vmix_heads"].mkdir(parents=True)
    for held in a.folds:
        E, Ek, k, q = fold_inputs(held, a.emb, keep, D, K)
        nodes = np.load(io.derived() / a.nodes / f"fold_{held}.npy", mmap_mode="r")
        assert len(nodes) == len(E["h"]), "the node embeddings are not row for row with the embeddings"
        O, logs[f"{held} state"], saved_state = heads.state_heads(Ek, q.filtered.to_numpy(bool), q.brk.to_numpy(float), held)
        state.append(O)
        tables, P, lg, saved_vmix = vmix_fold(Ek, k, q, held, seeds)
        logs |= lg
        for s in seeds:
            opt[s].append(tables[s])
        prop.append(P)
        torch.save(saved_vmix, out["vmix_heads"] / f"fold_{held}.pt")
        ei = pd.Series(np.arange(len(E["attempt_id"])), index=keys(E)).reindex(rkeys).to_numpy()
        assert np.isfinite(ei).all(), "a receiver row has no embedding"
        ei = ei.astype(int)
        assert (E["frame_shift"][ei] == r_shift).all() and (E["val"][ei] == R.val.to_numpy()).all(), "embeddings and receiver labels disagree"
        scores, logs[f"{held} receiver"], saved_receiver = heads.receiver_heads(R, N0, E["h"][ei], np.asarray(nodes[ei]), held)
        np.savez(out["receiver"] / f"fold_{held}.npz", **scores)
        torch.save({"fold": held, "state": saved_state, "receiver": saved_receiver}, out["heads"] / f"fold_{held}.pt")
        print(json.dumps({"fold": held, "kept": int(len(k)), "receiver": logs[f"{held} receiver"]["A_held_out"], "minutes": round((time.time() - t0) / 60, 1)}), flush=True)
    pd.concat(state, ignore_index=True).to_parquet(out["state.parquet"], index=False)
    tables = [pd.concat(opt[s], ignore_index=True) for s in seeds]
    for s, t in zip(seeds, tables):
        t.to_parquet(out[f"opt_seed{s}.parquet"], index=False)
    ens = heads.ensemble(tables)
    ens.to_parquet(out["opt_ens.parquet"], index=False)
    P = pd.concat(prop, ignore_index=True)
    P.to_parquet(out["propensity.parquet"], index=False)
    H = VA.layoff_history(pd.read_parquet(io.inp("attempts"), columns=KEY + ["player_id", "prev_between", "since_rec"]))
    lo = pd.Series(VA.layoff_ok(H.prev_between, H.since_rec), index=pd.MultiIndex.from_frame(H[KEY]))
    possible = heads.possible_options(lo.reindex(pd.MultiIndex.from_frame(ens[KEY])).fillna(False).to_numpy(bool))
    heads.vmix(P, ens, possible).to_parquet(out["vmix.parquet"], index=False)
    log = {"emb": a.emb, "nodes": a.nodes, "folds": a.folds, "seeds": list(seeds), "fits": logs, "minutes": round((time.time() - t0) / 60, 1)}
    (out["heads"] / "fits.json").write_text(json.dumps(log, indent=1, default=float))
    print(f"written: {sorted(p.name for p in out.values())}")


if __name__ == "__main__":
    main()
