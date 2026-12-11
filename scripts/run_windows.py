"""The model's inputs from the raw matches, in two stages. CPU; one file per match and table, named as the windows' files are
(the validation matches are picked by that name); a match whose files exist is skipped, so a stage resumes.

  LOWBLOCK_DATA_ROOT=<data root> PYTHONPATH=src python scripts/run_windows.py windows [--workers 3] [--matches N]
  LOWBLOCK_DATA_ROOT=<data root> PYTHONPATH=src python scripts/run_windows.py tables [--workers 3] [--matches N]
  LOWBLOCK_DATA_ROOT=<data root> PYTHONPATH=src python scripts/run_windows.py tiles [--workers 3] [--matches N]

windows   reads the raw tracking and, under derived/: the actions (actions) and the attacks (attacks: opponent and end).
          Writes:
            windows/<file>.npz          every action: attempt_id, N, BZ, live, touch, kin, gk, tau0
                                            (lowblock.tracking.windows, touch)
            attack_context/<file>.parquet   every attack with a window: lowblock.spans.attack_spans' columns
          and, once every match has its file, attack_context.parquet (the matches' tables in file order).
tables    reads the raw tracking, events and lineups and, under derived/: the actions, the decisions (decisions: which
          actions are decisions, FILTERED), each attack's next possession (next_team), the pass-run links (pass_links), the
          shots (shots) and the windows stage's attack context (attack_context). Writes:
            window_labels/<file>.npz    every action: attempt_id, y_lost, y_shot, axg, cshot, cxg, vctx, vsup, vpop
                                            (lowblock.spans.window_labels; lost_att: the attack's next possession is the
                                            opponent's)
            slots/<file>.npz            every decision: attempt_id, slot_pid, slot_role, slot_lat (lowblock.slots), N0
                                            (the window's strike frame), gk
            frames_after/<file>.npz     every decision: attempt_id, XY, B, there, inposs (lowblock.tracking.forward), hit
                                            (clean breaks, lowblock.control.breaks_after), gk
            receiver_labels/<file>.parquet   every decision: group, attempt_id, season, val, filtered, sb_match_id, kind,
                                            completed and lowblock.receivers.labels' columns
          and, once every match has its file, receiver_labels.parquet.
tiles     the graph's training windows (run after tables; needed only to train the graph, scripts/run_train.py). Reads the raw
          tracking and, under derived/: the attack context, each attack's next possession (next_team) and the shots. Writes:
            tiles/<file>.npz            every tile (lowblock.spans.tiles): attempt_id (the tile's number in the match), k,
                                            N, BZ, live, kin, gk, tau0
            tile_labels/<file>.npz      every tile: attempt_id and lowblock.spans.window_labels' arrays
--matches N: the first N matches only.
"""
import argparse
import hashlib
import itertools
import json
import os
import time
from concurrent.futures import FIRST_COMPLETED, ProcessPoolExecutor, wait

import numpy as np
import pandas as pd

from lowblock import control, io, receivers, slots, spans, tracking
from lowblock.train import is_validation

KEY = ["group", "attempt_id"]
ACTION_COLUMNS = ["group", "attempt_id", "season", "sb_match_id", "possession", "period", "team_id", "ev_index", "t0", "t_dec", "kind", "completed"]
OUT = {"windows": ("windows", "attack_context"), "tables": ("window_labels", "slots", "frames_after", "receiver_labels"),
       "tiles": ("tiles", "tile_labels")}
TABLES = ("attack_context", "receiver_labels")                       # one parquet per match, gathered once every match has its own


def file_name(group, season, mid):
    """A match's file name in every per-match folder (the windows' naming), without its extension."""
    return f"{group}_{season}_{hashlib.sha1(f's1|{season}|{mid}'.encode()).hexdigest()[:12]}"        # 's1|': a fixed salt


def with_attacks(A, attacks):
    """The actions A (ACTION_COLUMNS, in their order: a match's file keeps it) with their attack's opponent and end. attacks:
    season, sb_match_id, possession, period, team_id, opp_id, t_end."""
    n = len(A)
    A = A.astype({"season": str}).merge(attacks[spans.KEY + ["opp_id", "t_end"]].astype({"season": str}), on=spans.KEY, how="left", validate="many_to_one")
    assert len(A) == n and A.t_end.notna().all(), "an action has no attack end"
    return A


def with_decisions(A, decisions, links):
    """The actions A with whether each is a decision and FILTERED (decisions: group, attempt_id, filtered) and the run each
    pass was aimed at (links: group, attempt_id, run_pid; -1 none)."""
    A = A.merge(decisions[KEY + ["filtered"]].assign(decision=True), on=KEY, how="left", validate="one_to_one")
    A["decision"], A["filtered"] = A.decision.fillna(False).astype(bool), A.filtered.fillna(False).astype(bool)
    A = A.merge(links[KEY + ["run_pid"]], on=KEY, how="left", validate="one_to_one")
    A["run_pid"] = A.run_pid.fillna(-1).astype("int64")
    return A


def with_lost(context, next_team):
    """The attack context with lost_att (the attack's next possession is the opponent's) as the labels stage's attack table
    gives it (next_team: spans.KEY and lost_att)."""
    n = len(context)
    C = context.merge(next_team[spans.KEY + ["lost_att"]].astype({"season": str}), on=spans.KEY, how="left", validate="one_to_one")
    assert len(C) == n and C.lost_att.notna().all(), "an attack has no next possession"
    return C


def read_actions(stage):
    """The stage's action table from the package's own tables."""
    A = with_attacks(pd.read_parquet(io.inp("actions"), columns=ACTION_COLUMNS), pd.read_parquet(io.inp("attacks")))
    if stage in ("windows", "tiles"):
        return A
    return with_decisions(A, pd.read_parquet(io.inp("decisions"), columns=KEY + ["filtered"]), pd.read_parquet(io.inp("pass_links"), columns=KEY + ["run_pid"]))


def match_windows(q, path):
    """The match's 5 Hz tracking and the windows of its actions q (touch included)."""
    M = tracking.read_match(path)
    per, team, t = q.period.to_numpy().astype(int), q.team_id.to_numpy().astype("int64"), q.t_dec.to_numpy(float)
    k0 = np.full(len(q), -1)
    for p, ix in q.groupby("period").indices.items():
        k0[ix] = tracking.frames_at(M, int(p), t[ix])
    assert (k0 >= 0).all(), "an action's period is not on the tape"
    w = tracking.windows(M, k0, team, per)
    w["touch"] = tracking.touch(M, k0, team)
    return M, k0, w


def windows_files(q, path, fn, extra):
    """The windows stage's files of one match."""
    M, k0, w = match_windows(q, path)
    S = spans.attack_spans(q.assign(tau0=w["tau0"], nok=spans.own_frames(w["touch"], tracking.ball_live(M, k0))))
    return {"windows": {"attempt_id": q.attempt_id.to_numpy("int64"), **{c: w[c] for c in ("N", "BZ", "live", "touch", "kin", "gk", "tau0")}}, "attack_context": S}


def tables_files(q, path, fn, extra):
    """The tables stage's files of one match (extra: its shots and its attacks' context with lost_att)."""
    M, k0, w = match_windows(q, path)
    per, team, t = q.period.to_numpy().astype(int), q.team_id.to_numpy().astype("int64"), q.t_dec.to_numpy(float)
    a = spans.attach(q, extra["context"])
    wl = spans.window_labels(a, w["tau0"], w["live"], extra["shots"])
    d = np.where(q.decision.to_numpy(bool))[0]
    qd = q.iloc[d]
    st = slots.table(M, {c: v[d] for c, v in w.items()}, path, per[d], t[d])
    fw = tracking.forward(M, k0[d], team[d], per[d], q.t_end.to_numpy(float)[d], w["sl"][d])
    actor, recipient = receivers.event_players(path, per[d], qd.ev_index.to_numpy(), qd.t0.to_numpy(float))
    lab = receivers.labels(st["slot_pid"], w["N"][d, 0], actor, recipient, qd.run_pid.to_numpy(), qd.kind.to_numpy(), qd.completed.to_numpy(bool))
    return {"window_labels": {"attempt_id": q.attempt_id.to_numpy("int64"), **wl},
            "slots": {"attempt_id": qd.attempt_id.to_numpy("int64"), **st, "N0": w["N"][d, 0], "gk": w["gk"][d]},
            "frames_after": {"attempt_id": qd.attempt_id.to_numpy("int64"), **{c: fw[c] for c in ("XY", "B", "there", "inposs")},
                             "hit": control.breaks_after(M, fw, team[d], per[d]), "gk": w["gk"][d]},
            "receiver_labels": pd.DataFrame({"group": qd.group.to_numpy(), "attempt_id": qd.attempt_id.to_numpy("int64"), "season": qd.season.to_numpy(), "val": is_validation(fn + ".npz"),
                                             "filtered": qd.filtered.to_numpy(bool), "sb_match_id": qd.sb_match_id.to_numpy("int64"), "kind": qd.kind.to_numpy(),
                                             "completed": qd.completed.to_numpy(bool), **lab})}


def tiles_files(q, path, fn, extra):
    """The tiles stage's files of one match (extra: its shots and its attacks' context with lost_att); q is not read."""
    T = spans.tiles(extra["context"].reset_index(drop=True))
    M = tracking.read_match(path)
    per, team = T.period.to_numpy().astype(int), T.team_id.to_numpy().astype("int64")
    k0 = np.full(len(T), -1)
    for p, ix in T.groupby("period").indices.items():
        k0[ix] = tracking.frames_at(M, int(p), T.t_dec.to_numpy(float)[ix])
    assert (k0 >= 0).all(), "a tile's period is not on the tape"
    w = tracking.windows(M, k0, team, per)
    wl = spans.window_labels(T, w["tau0"], w["live"], extra["shots"])
    ids = np.arange(len(T), dtype="int64")
    return {"tiles": {"attempt_id": ids, "k": T.k.to_numpy("int64"), **{c: w[c] for c in ("N", "BZ", "live", "kin", "gk", "tau0")}},
            "tile_labels": {"attempt_id": ids, **wl}}


STAGES = {"windows": windows_files, "tables": tables_files, "tiles": tiles_files}


def job(a):
    """One match of a stage: its files, written through a temporary name. Returns (actions, decisions)."""
    q = a["q"]
    files = STAGES[a["stage"]](q, a["path"], a["file"], a["extra"])
    for o, path in a["outs"].items():
        tmp = path.with_name(path.name + ".tmp")
        if o in TABLES:
            files[o].to_parquet(tmp, index=False)
        else:
            with open(tmp, "wb") as fh:
                np.savez(fh, **files[o])
        os.replace(tmp, path)
    if a["stage"] == "tiles":
        return len(files["tiles"]["attempt_id"]), 0
    return len(q), int(q.decision.sum()) if "decision" in q else 0


def tables_extra():
    """Per match (season, match id): its shots and its attacks' context with lost_att, for the tables stage."""
    extra = {}
    for k, v in spans.shot_lookup(pd.read_parquet(io.inp("shots"), columns=["season", "sb_match_id", "period", "team_id", "tt", "xg"])).items():
        extra.setdefault(k[:2], {"shots": {}, "context": None})["shots"][k] = v
    C = with_lost(pd.read_parquet(io.inp("attack_context")).astype({"season": str}), pd.read_parquet(io.inp("next_team")))
    for (s, mid), c in C.groupby(["season", "sb_match_id"]):
        extra.setdefault((s, int(mid)), {"shots": {}, "context": None})["context"] = c
    return extra


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("stage", choices=tuple(OUT))
    ap.add_argument("--workers", type=int, default=3)
    ap.add_argument("--matches", type=int, default=None)
    a = ap.parse_args()
    t0 = time.time()
    dirs = {o: io.derived() / f"{io.OUTPUT_PREFIX}{o}" for o in OUT[a.stage]}
    for p in dirs.values():
        p.mkdir(exist_ok=True)
    A = read_actions(a.stage)
    paths = tracking.match_paths(io.data_root())
    extra = tables_extra() if a.stage in ("tables", "tiles") else {}
    J, names = [], []
    for (g, s, mid), q in A.groupby(["group", "season", "sb_match_id"], sort=True):
        fn = file_name(g, s, int(mid))
        names.append(fn)
        outs = {o: dirs[o] / (fn + (".parquet" if o in TABLES else ".npz")) for o in OUT[a.stage]}
        if not all(p.exists() for p in outs.values()):
            J.append({"stage": a.stage, "q": q.reset_index(drop=True), "path": paths[(s, int(mid))], "outs": outs, "file": fn, "extra": extra.get((s, int(mid)), {})})
    n_todo = len(J)                                                       # matches without their files before this run
    J = J[:a.matches]
    n_act, n_dec, done = 0, 0, 0
    todo = iter(J)
    with ProcessPoolExecutor(a.workers) as ex:                            # a few matches a worker in flight: windows are large
        pending = {ex.submit(job, j) for j in itertools.islice(todo, 2 * a.workers)}
        while pending:
            fin, pending = wait(pending, return_when=FIRST_COMPLETED)
            for f in fin:
                na, nd = f.result()
                n_act, n_dec, done = n_act + na, n_dec + nd, done + 1
                pending |= {ex.submit(job, j) for j in itertools.islice(todo, 1)}
                if done % 100 == 0:
                    print(f"{done}/{len(J)} matches, {time.time() - t0:.0f} s", flush=True)
    complete = done == n_todo
    for o in (o for o in TABLES if o in OUT[a.stage]):
        parts = [dirs[o] / (fn + ".parquet") for fn in sorted(names)]
        complete &= all(p.exists() for p in parts)
        if all(p.exists() for p in parts) and not (io.derived() / f"{io.OUTPUT_PREFIX}{o}.parquet").exists():
            pd.concat([pd.read_parquet(p) for p in parts], ignore_index=True).to_parquet(io.out(f"{o}.parquet"), index=False)
    print(json.dumps({"stage": a.stage, "matches": done, "tiles" if a.stage == "tiles" else "actions": n_act, "decisions": n_dec, "all matches done": bool(complete), "minutes": round((time.time() - t0) / 60, 1)}))


if __name__ == "__main__":
    main()
