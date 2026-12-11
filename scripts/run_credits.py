"""Player credits on the kept decisions (Section 4.3.2; Appendix B.3).

  LOWBLOCK_DATA_ROOT=<data root> PYTHONPATH=src python scripts/run_credits.py outlet
  LOWBLOCK_DATA_ROOT=<data root> PYTHONPATH=src python scripts/run_credits.py shapley [--device cpu|cuda|mps] [--matches N]
  LOWBLOCK_DATA_ROOT=<data root> PYTHONPATH=src python scripts/run_credits.py positioning [--device cpu|cuda|mps] [--matches N]
  LOWBLOCK_DATA_ROOT=<data root> PYTHONPATH=src python scripts/run_credits.py collect

Decisions are the kept FILTERED ones, read at their decision frame: the tracking there (row frame_shift of each decision's
window) gives the man on the ball, the zone and the role-typical places, and the graph reads the window from that row.
Players and teams are replaced by hashes (lowblock.analysis.identity) as soon as the rows are made: nothing is computed
from, or written with, a provider id. The value of a moment is V over the options possible at its decision
(lowblock.heads.predict_vmix: the fold's option heads and propensity, vmix_heads; the lay-off is possible only where its
precondition holds, lowblock.heads.possible_options from the attempts' lay-off history); the attack xG of the positioning
credit is V's chance of a shot times the fold's mean xG when a shot followed (heads), the state heads' conversion of a
shot chance to xG.
  outlet       the rows (decisions x outfield attackers on the pitch) and the safe outlet from the fitted receiver and
               completion heads (receiver), counted on the decisions those heads score (the ball not yet struck at the
               decision frame): per player-season, raw and with role removed, and the persistence of each; five seasons pooled,
               role removed and shrunk -> pitch_rows.parquet, safe_outlet.parquet, safe_outlet_pooled.parquet,
               credits_outlet.json
  shapley      the clean-break credit (V_mix's clean break), on the CPU or a GPU (--device cuda or mps): one part per match in
               shapley_parts/, written as each match finishes; a match whose part exists is skipped, so the stage resumes
               (about 270 forward passes a sampled decision); --matches N: N more matches only
  positioning  the positioning credit (V_mix's lost ball; attack xG from V_mix's shot chance), every season, the same way:
               positioning_parts/ (about 10 forward passes a decision)
  collect      the parts with the rows and the safe outlet's player-seasons -> shapley_seasons.parquet,
               credits_shapley.json (year to year, raw and with role removed; rank correlation with the safe outlet),
               positioning_seasons.parquet, credits_positioning.json (year to year, raw and with role removed)
"""
import argparse
import json
import os
import time

os.environ.setdefault("PYTORCH_ENABLE_MPS_FALLBACK", "1")       # on a GPU (mps), an operation it lacks runs on the CPU; set before torch loads
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from lowblock import credits as CR, embed, heads, io, model, positioning as PO, shapley as SH  # noqa: E402
from lowblock.analysis import validation as VA  # noqa: E402
from lowblock.analysis.identity import hashed  # noqa: E402
from lowblock.config import CREDITS, DEFAULT, HEAD_FIT  # noqa: E402
from lowblock.decisions import kept  # noqa: E402

KEY = ["group", "attempt_id"]


def setup():
    """The decisions (kept flag, frame shift, taker), the slot table with the tracking at the decision frame, and the windows'
    attempt ids per file."""
    D = pd.read_parquet(io.inp("decisions"), columns=KEY + ["season", "filtered", "team_id", "sb_match_id", "period", "possession", "t_dec", "brk", "pid"]).astype({"season": str})
    D["sbp"] = D.pid.fillna(-2).astype("int64")                     # the decision table's player is the provider's id (-2 unknown)
    Fr = pd.read_parquet(io.inp("frame_table"), columns=KEY + ["frame_shift", "gap_passer_new", "left_early"])
    D = D.merge(Fr[KEY + ["frame_shift"]].assign(kept=kept(Fr)), on=KEY, validate="one_to_one")
    H = VA.layoff_history(pd.read_parquet(io.inp("attempts"), columns=KEY + ["player_id", "prev_between", "since_rec"]))
    D = D.merge(H[KEY].assign(layoff_ok=VA.layoff_ok(H.prev_between, H.since_rec)), on=KEY, how="left", validate="one_to_one").fillna({"layoff_ok": False})
    D["filtered"] = D.filtered.astype(bool) & D.kept
    Z = CR.read_slots(io.inp("slots"), D)
    q = D.set_index(KEY).reindex(pd.MultiIndex.from_arrays([Z["group"], Z["attempt_id"]]))
    Z["frame_shift"] = q.frame_shift.to_numpy(int)
    Z["N0"] = embed.decision_frame(Z["group"], Z["attempt_id"], Z["frame_shift"], io.inp("windows"))
    files = {p.name: np.load(p)["attempt_id"] for p in sorted(io.inp("windows").glob("*.npz"))}
    return D, Z, files


def keys_hashed(R):
    """Players and teams as hashes (each distinct id hashed once)."""
    out = {}
    for col, kind in (("player", "player"), ("team", "club")):
        u, inv = np.unique(R[col].to_numpy(), return_inverse=True)
        out[col] = hashed(u, kind)[inv]
    return R.assign(**out)


def receiver_scores(seasons):
    return [np.load(io.derived() / f"{io.OUTPUT_PREFIX}receiver" / f"fold_{s}.npz") for s in seasons]


def outlet():
    t0 = time.time()
    out = {n: io.out(n) for n in ("pitch_rows.parquet", "safe_outlet.parquet", "safe_outlet_pooled.parquet", "credits_outlet.json")}
    D, Z, files = setup()
    R = keys_hashed(pd.concat([CR.pitch_rows(Z, D, files, s, *CR.role_typical(Z, s)) for s in DEFAULT.seasons.all], ignore_index=True))
    sc = receiver_scores(DEFAULT.seasons.all)
    U = CR.safe_outlet(R, sc)
    Pl, shrink = CR.pooled_role_removed(U)
    persist = {"raw": CR.season_persistence(U, "outlet"), "role removed": CR.role_removed_persistence(U, "outlet")}
    U["role_name"] = [CR.role_name(r) for r in U.role]
    scored = pd.MultiIndex.from_arrays([np.concatenate([z["group"] for z in sc]).astype(str), np.concatenate([z["attempt_id"] for z in sc])])
    dec = pd.MultiIndex.from_frame(R[KEY].drop_duplicates())
    R.to_parquet(out["pitch_rows.parquet"], index=False)
    U.drop(columns="var").to_parquet(out["safe_outlet.parquet"], index=False)
    Pl.to_parquet(out["safe_outlet_pooled.parquet"], index=False)
    log = {"rows": int(len(R)), "decisions": int(len(dec)), "decisions scored": int(dec.isin(scored).sum()), "player-seasons": int(len(U)),
           f"player-seasons with {CREDITS.min_decisions}+": int((U.n >= CREDITS.min_decisions).sum()), "persistence": persist, "pooled, role removed and shrunk": shrink,
           "largest pooled values (per 100)": Pl.outlet_role_removed_shrunk.nlargest(5).round(3).tolist(), "minutes": round((time.time() - t0) / 60, 1)}
    out["credits_outlet.json"].write_text(json.dumps(log, indent=1, default=float))
    print(json.dumps({k: log[k] for k in ("rows", "decisions scored", "persistence", "pooled, role removed and shrunk")}, default=float))


def players_of(S, Z, s):
    """Decisions S of season s (group, attempt_id, sbp, team_id, ...) with their man on the ball, players of the game and
    role-typical places at the decision frame, and their windows' files (dict of arrays, in S's order)."""
    zi = pd.Series(np.arange(len(Z["attempt_id"])), index=pd.MultiIndex.from_arrays([Z["group"], Z["attempt_id"]]))
    TA, sgn = CR.role_typical(Z, s)
    ix = zi.loc[list(zip(S.group, S.attempt_id))].to_numpy()
    onb, _ = CR.on_ball(Z["slot_pid"][ix], Z["N0"][ix], S.sbp.to_numpy())
    present, _, game, ta = CR.players(Z["N0"][ix], Z["slot_role"][ix], Z["slot_lat"][ix], Z["gk"][ix], onb, TA, sgn)
    pid = Z["slot_pid"][ix][:, :CR.SLOTS]
    return {"group": S.group.to_numpy(), "attempt_id": S.attempt_id.to_numpy(), "season": np.full(len(S), s), "onb": onb, "game": game, "ta": ta, "slot_pid": pid,
            "role": Z["slot_role"][ix].astype(int)[:, :CR.SLOTS], "onpitch": present & ~Z["gk"][ix].astype(bool)[:, :CR.SLOTS] & (pid >= 0), "team": S.team_id.to_numpy(),
            "frame_shift": Z["frame_shift"][ix], "file": Z["file"][ix], "possible": heads.possible_options(S.layoff_ok.to_numpy(bool))}


def season_sample(D, Z, s):
    """Season s's Shapley sample of the kept FILTERED decisions, with their players (players_of) and weights."""
    S = SH.sample(D[(D.season == s) & D.filtered], s)
    return players_of(S, Z, s) | {"w": S.w.to_numpy(float), "first": S["first"].to_numpy(bool)}


def season_decisions(D, Z, s):
    """Season s's kept FILTERED decisions with their players (players_of)."""
    return players_of(D[(D.season == s) & D.filtered].sort_values(KEY).reset_index(drop=True), Z, s)


def windows_of(Sx, fn, T):
    """The rows of Sx in window file fn and their windows from the decision frame on (N, BZ, gk, kin, vctx)."""
    m = np.where(Sx["file"] == fn)[0]
    z, y = np.load(io.inp("windows") / fn), np.load(io.inp("window_labels") / fn)
    pos = {int(v): j for j, v in enumerate(z["attempt_id"])}
    F = np.array([pos[int(v)] for v in Sx["attempt_id"][m]])
    sh = Sx["frame_shift"][m]
    return m, (embed.shifted(z["N"][F], sh, T), embed.shifted(z["BZ"][F], sh, T), z["gk"][F], embed.shifted(z["kin"][F], sh, T), embed.shifted(y["vctx"][F], sh, T))


def fold_values(s, device):
    """Season s's fold: the frozen graph (on device) and the values the credits read, all from V_mix: its clean break (Shapley) and
    (its lost ball, its shot chance x the fold's mean xG when a shot followed) for positioning."""
    net = model.load(io.graph_path(s), device=device)[0]
    vm = heads.load(io.derived() / f"{io.OUTPUT_PREFIX}vmix_heads" / f"fold_{s}.pt")
    c_xg = heads.load(io.derived() / f"{io.OUTPUT_PREFIX}heads" / f"fold_{s}.pt")["state"]["xg_constant"]

    def brk(h, possible):
        return heads.predict_vmix(vm, h, possible=possible)["p_break"]

    def pos(z, h, possible):
        v = heads.predict_vmix(vm, h, possible=possible)
        return v["p_turn"], v["p_shot"] * c_xg
    return net, brk, pos


def match_rows(net, value, Sx, fn, device="cpu"):
    """The Shapley rows of the sampled decisions in window file fn (provider ids, not yet hashed)."""
    m, w = windows_of(Sx, fn, net.RF + 1)
    return SH.match_values(net, value, *w, {k: v[m] for k, v in Sx.items()}, device=device)


def positioning_rows(net, values, Sx, fn, device="cpu"):
    """The positioning credit of the decisions in window file fn: one row per decision and outfield attacker on the pitch
    (group, attempt_id, slot, pos_xg, pos_lost; NaN where he is not of the game)."""
    m, w = windows_of(Sx, fn, net.RF + 1)
    r = PO.match_values(net, values, *w, Sx["game"][m], Sx["ta"][m], Sx["possible"][m], device=device)
    dd, ss = np.where(Sx["onpitch"][m])
    return pd.DataFrame({"group": Sx["group"][m][dd], "attempt_id": Sx["attempt_id"][m][dd], "slot": ss.astype(np.int8), "pos_xg": r["xg"][dd, ss], "pos_lost": r["lost"][dd, ss]})


def run_parts(stage):
    """The shapley or positioning stage: one part per match, written as it finishes, skipped when it exists."""
    import torch
    ap = argparse.ArgumentParser()
    ap.add_argument("stage")
    ap.add_argument("--device", default="cpu", choices=("cpu", "cuda", "mps"))
    ap.add_argument("--matches", type=int, default=None)
    a = ap.parse_args()
    torch.set_num_threads(HEAD_FIT.cpu_threads)
    t0 = time.time()
    parts = io.derived() / f"{io.OUTPUT_PREFIX}{stage}_parts"
    parts.mkdir(exist_ok=True)
    D, Z, _ = setup()
    done, npass = 0, 0
    for s in (CREDITS.shapley_seasons if stage == "shapley" else DEFAULT.seasons.all):
        Sx = season_sample(D, Z, s) if stage == "shapley" else season_decisions(D, Z, s)
        net, brk, pos = fold_values(s, a.device)
        for fn in sorted(set(Sx["file"].tolist())):
            if (parts / fn.replace(".npz", ".parquet")).exists() or (a.matches is not None and done >= a.matches):
                continue
            if stage == "shapley":
                R = match_rows(net, brk, Sx, fn, a.device)
                n = int(R.drop_duplicates(KEY).n_forward.sum())
                R = keys_hashed(R)
            else:
                R = positioning_rows(net, pos, Sx, fn, a.device)
                m = Sx["file"] == fn
                n = int(m.sum() + Sx["game"][m].sum())
            tmp = parts / fn.replace(".npz", ".tmp")
            R.to_parquet(tmp, index=False)
            tmp.rename(parts / fn.replace(".npz", ".parquet"))
            done, npass = done + 1, npass + n
            if done % 20 == 0:
                print(f"{done} matches, {npass} forward passes, {npass / (time.time() - t0):.0f} a second", flush=True)
    print(json.dumps({"stage": stage, "device": a.device, "matches this run": done, "forward passes": npass, "minutes": round((time.time() - t0) / 60, 1)}))


def collect():
    out = {n: io.out(n) for n in ("shapley_seasons.parquet", "credits_shapley.json", "positioning_seasons.parquet", "credits_positioning.json")}
    read = lambda stage: pd.concat([pd.read_parquet(p) for p in sorted((io.derived() / f"{io.OUTPUT_PREFIX}{stage}_parts").glob("*.parquet"))], ignore_index=True)  # noqa: E731
    R = read("shapley").astype({"season": str})
    Uo = pd.read_parquet(io.derived() / f"{io.OUTPUT_PREFIX}safe_outlet.parquet").astype({"season": str})
    U = CR.clean_break_seasons(R, Uo[Uo.season.isin(CREDITS.shapley_seasons)])
    chk = CR.clean_break_checks(U)
    U.to_parquet(out["shapley_seasons.parquet"], index=False)
    out["credits_shapley.json"].write_text(json.dumps({"rows": int(len(R)), "decisions": int(R.drop_duplicates(KEY).shape[0]), "player-seasons": int(len(U)), **chk}, indent=1, default=float))
    rows = pd.read_parquet(io.derived() / f"{io.OUTPUT_PREFIX}pitch_rows.parquet").astype({"season": str})
    Pp = read("positioning")
    missing = ~pd.MultiIndex.from_frame(rows[KEY].drop_duplicates()).isin(pd.MultiIndex.from_frame(Pp[KEY].drop_duplicates()))
    assert not missing.any(), f"{int(missing.sum())} decisions have no positioning part: run the positioning stage to the end"
    rows = rows.merge(Pp, on=KEY + ["slot"], how="left", validate="one_to_one")
    Up = PO.player_seasons(rows)
    chp = PO.checks(Up)
    Up.to_parquet(out["positioning_seasons.parquet"], index=False)
    out["credits_positioning.json"].write_text(json.dumps({"rows": int(len(rows)), "rows of players of the game": int(rows.pos_xg.notna().sum()), "player-seasons": int(len(Up)), **chp},
                                                          indent=1, default=float))
    print(json.dumps({"shapley": chk, "positioning": chp}, default=float))


if __name__ == "__main__":
    import sys
    STAGES = {"outlet": outlet, "shapley": lambda: run_parts("shapley"), "positioning": lambda: run_parts("positioning"), "collect": collect}
    if len(sys.argv) < 2 or sys.argv[1] not in STAGES:
        print(__doc__)
        sys.exit(0 if len(sys.argv) > 1 and sys.argv[1] in ("-h", "--help") else 2)
    STAGES[sys.argv[1]]()
