"""Control frames: the frames of every attack, the graph's reading there with the state heads, the validation against the
kept decisions (Section 3.4) and the build-up curves (Appendix C). CPU.

  LOWBLOCK_DATA_ROOT=<data root> PYTHONPATH=src python scripts/run_control.py [--workers 3] [--matches N]

Reads the raw matches (tracking and events) under the data root and, under derived/: the decisions (decisions: takers,
FILTERED, outcomes, ball place) with their events (actions: ev_index, t0), the attacks (attacks: t_set, t_end; attack_context:
t_ctx; next_team: lost_att), the shots, the frame table, the windows and the option labels, the frozen graphs, the fitted
heads (heads) and their values at the decisions (state). Frames are found with every decision (for the event clock, and to leave out the
strike frames); the decisions compared with, those the ball-only baseline is fitted on (lowblock.baselines, one model a fold)
and those the build-up curves follow are the kept ones. The written frames name the club by its hash (lowblock.analysis.identity).
--matches N: the first N matches only (a smoke run; writes nothing).
Writes control_frames.parquet, control_validation.csv, control_time_to_release.csv, buildup_curves.csv.
"""
import argparse
import itertools
import json
import time
from concurrent.futures import FIRST_COMPLETED, ProcessPoolExecutor, wait

import numpy as np
import pandas as pd

from lowblock import baselines, buildup, control, io, tracking
from lowblock.analysis import bootstrap as B
from lowblock.analysis.identity import hashed
from lowblock.config import HEAD_FIT
from lowblock.decisions import kept

KEY = ["group", "attempt_id"]
ATTACK = ["season", "sb_match_id", "period", "team_id", "possession"]


def read_context():
    """T: every decision with its taker's provider id (sbp), its event's index and time on the tracking clock; P: one row per
    attack (in T's order) with its set and end times, whether the attackers lost it (the next possession is the opponent's) and
    its own-possession start; shots."""
    T = pd.read_parquet(io.inp("decisions"), columns=KEY + ATTACK + ["t_dec", "pid"]).astype({"season": str})
    T["sbp"] = T.pid.astype(float)                                  # the decision table's player is the provider's id
    T = T.merge(pd.read_parquet(io.inp("actions"), columns=KEY + ["ev_index", "t0"]), on=KEY, how="left", validate="one_to_one")
    assert T.ev_index.notna().all() and T.t0.notna().all(), "a decision has no event"
    P = T[ATTACK + ["group"]].drop_duplicates(ATTACK)
    for name, cols in (("attacks", ["t_set", "t_end"]), ("attack_context", ["t_ctx"]), ("next_team", ["lost_att"])):
        P = P.merge(pd.read_parquet(io.inp(name), columns=ATTACK + cols).astype({"season": str}), on=ATTACK, how="left", validate="one_to_one")
    assert P.t_set.notna().all() and P.t_ctx.notna().all() and P.lost_att.notna().all(), "an attack has no set time, own-possession start or next possession"
    Sh = pd.read_parquet(io.inp("shots"), columns=["season", "sb_match_id", "period", "team_id", "tt"]).astype({"season": str})
    shots = {k: np.sort(v.tt.to_numpy(float)) for k, v in Sh.groupby(["season", "sb_match_id", "period", "team_id"])}
    return T, P, shots


def jobs(T, P, shots, limit=None):
    """One job per match, in (season, match) order: its folder, decisions, attacks and shots."""
    paths = tracking.match_paths(io.data_root())
    ms = T[["season", "sb_match_id", "group"]].drop_duplicates().sort_values(["season", "sb_match_id"]).reset_index(drop=True)[:limit]
    Tg, Pg = T.groupby(["season", "sb_match_id"]), P.groupby(["season", "sb_match_id"])
    return [{"season": r.season, "mid": int(r.sb_match_id), "group": r.group, "path": paths[(r.season, int(r.sb_match_id))],
             "Q": Tg.get_group((r.season, r.sb_match_id)).reset_index(drop=True), "P": Pg.get_group((r.season, r.sb_match_id)).reset_index(drop=True),
             "shots": {k[2:]: v for k, v in shots.items() if k[0] == r.season and k[1] == r.sb_match_id}} for r in ms.itertuples()]


def kept_decisions():
    """The kept decisions in the windows' order (the order the baselines are fitted in): keys, attack, strike time, FILTERED,
    outcomes, the ball-only features and whether the match is a validation match."""
    Fr = pd.read_parquet(io.inp("frame_table"), columns=KEY + ["gap_passer_new", "left_early"])
    D = pd.read_parquet(io.inp("decisions"), columns=KEY + ATTACK + ["t_dec", "filtered", "turnover", "brk", "bd", "by", "zone", "since_set"]).astype({"season": str})
    D = D[pd.MultiIndex.from_frame(D[KEY]).isin(pd.MultiIndex.from_frame(Fr.loc[kept(Fr), KEY]))].assign(absy=lambda d: d.by.abs())
    val, place, _ = baselines.read_windows(D, io.inp("windows"), features=False)
    return D.assign(val=val).iloc[np.argsort(place)].reset_index(drop=True)


def job(a):
    F, w = control.match_frames(a["path"], a["Q"], a["P"], a["shots"], a["mid"])
    return a["season"], a["mid"], a["group"], F.assign(season=a["season"], sb_match_id=a["mid"], group=a["group"]), w


def main():
    import torch
    from lowblock import embed, heads, model
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=3)
    ap.add_argument("--matches", type=int, default=None)
    a = ap.parse_args()
    smoke = a.matches is not None
    torch.set_num_threads(HEAD_FIT.cpu_threads)
    t0 = time.time()
    if not smoke:
        out = {n: io.out(n) for n in ("control_frames.parquet", "control_validation.csv", "control_time_to_release.csv", "buildup_curves.csv")}
    T, P, shots = read_context()
    J = jobs(T, P, shots, a.matches)
    D = kept_decisions()
    graphs, state, ball, parts = {}, {}, {}, []
    todo = iter(J)
    with ProcessPoolExecutor(a.workers) as ex:                            # at most two matches a worker in flight: windows are large
        pending = {ex.submit(job, j) for j in itertools.islice(todo, 2 * a.workers)}
        while pending:
            done, pending = wait(pending, return_when=FIRST_COMPLETED)
            for f in done:
                s, mid, g, F, w = f.result()
                if s not in graphs:
                    graphs[s] = model.load(io.graph_path(s))[0]
                    state[s] = heads.load(io.derived() / f"{io.OUTPUT_PREFIX}heads" / f"fold_{s}.pt")["state"]
                    ball[s] = baselines.fit_fold(D, "ball", s)
                _, h, _ = embed.forward(graphs[s], w["N"], w["BZ"], w["gk"], w["kin"], w["vctx"])
                p, b = heads.predict_state(state[s], h), control.ball_only(ball[s], F)
                parts.append(F.assign(p_turn=p["p_turn"], p_break=p["p_break"], ball_lost=b["turn"], ball_break=b["break"]))
                pending |= {ex.submit(job, j) for j in itertools.islice(todo, 1)}
                if len(parts) % 100 == 0:
                    print(f"{len(parts)}/{len(J)} matches, {sum(len(x) for x in parts)} frames, {time.time() - t0:.0f} s", flush=True)
    C = pd.concat(parts, ignore_index=True).sort_values(["season", "sb_match_id", "team_id", "row"]).reset_index(drop=True)
    values = pd.read_parquet(io.derived() / f"{io.OUTPUT_PREFIX}state.parquet", columns=KEY + ["p_turn", "p_break"])
    Dv = D.merge(values, on=KEY, validate="one_to_one")
    um, (_, W) = np.unique(Dv.sb_match_id.to_numpy()), B.match_weights(Dv.sb_match_id, Dv.season)
    R, TR = control.validate(C, Dv, um, W)
    k = pd.read_parquet(io.inp("labels"), columns=KEY + ["k_f3B"]).rename(columns={"k_f3B": "k"})
    F = Dv[Dv.filtered.astype(bool)].merge(k, on=KEY, validate="one_to_one").reset_index(drop=True)
    U = buildup.curves(buildup.instances(F, C), F)
    info = {"matches": len(J), "frames": int(len(C)), "kept decisions": int(len(Dv)), "minutes": round((time.time() - t0) / 60, 1)}
    print(json.dumps(info), flush=True)
    print(R[["outcome", "AUC control", "graph minus ball-only AUC control", "ECE control", "slope decision"]].to_string(index=False))
    if smoke:
        return
    u, inv = np.unique(C.team_id.to_numpy(), return_inverse=True)               # the club as a hash; the spell key holds its id
    C.drop(columns=["team_id", "skey"]).assign(team=hashed(u, "club")[inv]).to_parquet(out["control_frames.parquet"], index=False)
    R.to_csv(out["control_validation.csv"], index=False)
    TR.to_csv(out["control_time_to_release.csv"], index=False)
    U.to_csv(out["buildup_curves.csv"], index=False)


if __name__ == "__main__":
    main()
