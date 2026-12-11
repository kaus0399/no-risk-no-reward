"""What each decision is: option typing, outcome labels, block geometry, realised targets and pass-run links. CPU; prints
aggregates only.

  LOWBLOCK_DATA_ROOT=<data root> PYTHONPATH=src python scripts/run_labels.py types <pop> [--workers 4]
  LOWBLOCK_DATA_ROOT=<data root> PYTHONPATH=src python scripts/run_labels.py labels <pop> [--workers 4]
  LOWBLOCK_DATA_ROOT=<data root> PYTHONPATH=src python scripts/run_labels.py links <pop>

types: reads derived/population_<pop>/ (actions, attacks; run_population.py). Per match the option geometry
(lowblock.options.measure) and the named drop runs (lowblock.runs); per season group (config.population.groups) the typed
attempts (lowblock.options.attempts). Writes derived/types_<pop>/: attempts.parquet,
drops.parquet and patterns.parquet (sb_match_id, period, ev_index, pattern_B per attempt: run_population's --patterns).
labels: reads derived/population_<pop>/ (candidates, attacks, offsets, shots), the typed attempts of types_<pop>/, the
population's decision table derived/decisions_<pop>/decisions.parquet (identity and match context), the attacks'
own-possession start (io.INPUTS attack_context) and, where present, the second event provider's events (IMPECT under the
data root; without them the cross-checked option is the typed one). The decisions are the population's with these patterns
(lowblock.population.decisions). Per match: the outcomes at the strike frame, the block geometry, the attack's end after the
strike, who has the ball next and the counter xG. Writes derived/labels_<pop>/:
  decisions.parquet   one row per decision (lowblock.outcomes.decision_table): the attempt and event keys, the
                      population's identity and match context, the outcomes at the strike and the final option as `option`;
  attacks.parquet     one row per attack of the matches with decisions (season, sb_match_id, period, team_id, possession,
                      opp_id, t_set, t_end): next_team, the team id of the next possession's first qualifying event
                      after the attack ends (-1 when there is none; lowblock.outcomes.next_team), lost_att (next_team is
                      the opponent) and opp_xg20, the opponent's xG in its first possession after the end
                      (lowblock.targets.counter_xg);
  labels.parquet      the keys, the typed option k, the cross-checked option k_v2 and moved, the option after the aim rule
                      k_aim_B, the final option k_f3B (each an index into config.OPTIONS) and the outcomes;
  geometry.parquet    compact, seam0, spacing0, lag0, height0, length0, wide_overload, lap_run;
  targets_td.parquet  net_real, t_end; and info.json.
links: reads derived/population_<pop>/ (candidates, attacks, readout), the patterns of types_<pop>/, the tracking
provider's run files and player maps (RUNS, PLAYER_MAP under the data root; seasons without a file have no links) and, in
the matches with runs, the tracking. Per match our runs on a grid (lowblock.links.grid_runs); the clock shift of each
match half (clock_shifts); the pass decisions' targeted runs (pass_links). Writes derived/links_<pop>/:
pass_links.parquet (the attempt and event keys, run_pid, run_subtype, run_received, run_gap, n_runs), shifts.parquet
(season, sb_match_id, period, shift, lag, paired, overlap_s) and info.json.
"""
import os

for _v in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
    os.environ.setdefault(_v, "1")
import argparse  # noqa: E402
import json  # noqa: E402
import time  # noqa: E402
from concurrent.futures import ProcessPoolExecutor  # noqa: E402

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from lowblock import events, geometry, io, links, options, outcomes, population, runs, targets, tracking  # noqa: E402
from lowblock.config import OPTIONS, POPULATION  # noqa: E402

IMPECT = ("vendor", "impect_events")           # the second event provider's events, one <season>.parquet each (optional)
RUNS = ("vendor", "skillcorner_off_ball_runs")  # the tracking provider's off-ball runs, one <season>.parquet each (optional)
PLAYER_MAP = ("vendor", "_maps", "skillcorner_player_map_{season}.parquet")   # its player ids -> the event provider's, per match
ATTACK = ["season", "sb_match_id", "period", "team_id", "possession"]
LABELS = ["k", "k_v2", "moved", "k_aim_B", "k_f3B"] + outcomes.OUTCOMES


def types_match(job):
    path, A, att = job
    M = tracking.read_match(path)
    return options.measure(M, A), runs.drop_runs(M, att)


def labels_match(job):
    path, D, att, off = job
    M = tracking.read_match(path)
    S = outcomes.at_strike(M, D)
    per, team = D.period.to_numpy(int), D.team_id.to_numpy("int64")
    k0 = np.full(len(D), -1)
    for p in np.unique(per):
        k0[per == p] = tracking.frames_at(M, int(p), D.t_dec.to_numpy(float)[per == p])
    W = tracking.windows(M, k0, team, per)
    G = geometry.at_strike(W, geometry.context(W, S.tau0.to_numpy(float), D.t_ctx.to_numpy(float)))
    end = options.attack_end_s(M, per, D.t_dec.to_numpy(float), D.t_end.to_numpy(float))
    ev = events.on_clock(events.read_events(path), off)
    a = att.assign(next_team_r=outcomes.next_team(ev, att), opp_xg20=targets.counter_xg(ev, att))
    return pd.concat([D[population.KEY].reset_index(drop=True), S.reset_index(drop=True), pd.DataFrame(G), pd.DataFrame({"attack_end_s": end})], axis=1), a


def paths_of(T):
    paths = tracking.match_paths(io.data_root(), sorted(T.season.astype(str).unique()))
    return {mid: p for (_, mid), p in paths.items()}


def types(pop, workers=4, name=None, source=None):
    """The types stage on derived/<source> (default population_<pop>), into derived/<name> (default types_<pop>)."""
    src = io.derived() / f"{io.OUTPUT_PREFIX}{source or 'population_' + pop}"
    out = io.out(name or f"types_{pop}")
    t0 = time.time()
    A = pd.read_parquet(src / "actions.parquet")
    att = pd.read_parquet(src / "attacks.parquet")
    where = paths_of(A)
    by_att = dict(tuple(att.groupby("sb_match_id")))
    jobs = [(where[mid], q, by_att[mid]) for mid, q in A.groupby("sb_match_id")]
    G, Dr = [], []
    with ProcessPoolExecutor(workers) as ex:
        for i, (g, d) in enumerate(ex.map(types_match, jobs, chunksize=1)):
            G.append(g)
            if d is not None:
                Dr.append(d)
            if (i + 1) % 100 == 0:
                print(f"{i + 1}/{len(jobs)} matches, {time.time() - t0:.0f} s", flush=True)
    R = A.merge(pd.concat(G, ignore_index=True), on=options.KEY, how="left", validate="one_to_one")
    drops = pd.concat(Dr, ignore_index=True) if Dr else None
    parts = []
    for _, seasons in POPULATION.groups:
        q = R[R.season.astype(str).isin(seasons)]
        if len(q):
            parts.append(options.attempts(q, None if drops is None else drops[drops.sb_match_id.isin(q.sb_match_id.unique())]))
    E = pd.concat(parts, ignore_index=True)
    out.mkdir(parents=True)
    E.to_parquet(out / "attempts.parquet", index=False)
    E[options.KEY + ["pattern_B"]].to_parquet(out / "patterns.parquet", index=False)
    (drops if drops is not None else pd.DataFrame(columns=["sb_match_id", "team_id", "period", "possession", "slot", "abs_s", "abs_e"])).to_parquet(out / "drops.parquet", index=False)
    info = {"matches": len(jobs), "attempts": int(len(E)), "drop runs": 0 if drops is None else int(len(drops)),
            "patterns": E.pattern_B.value_counts().to_dict(), "minutes": round((time.time() - t0) / 60, 1)}
    (out / "info.json").write_text(json.dumps(info, indent=1))
    print(json.dumps(info, indent=1))


def labels(pop, workers=4, types_name=None, name=None, source=None, identity=None):
    """The labels stage on derived/<source> (default population_<pop>), <types_name> (default types_<pop>) and the
    decision table <identity>/decisions.parquet (default decisions_<pop>), into <name> (default labels_<pop>)."""
    src = io.derived() / f"{io.OUTPUT_PREFIX}{source or 'population_' + pop}"
    typ = io.derived() / f"{io.OUTPUT_PREFIX}{types_name or 'types_' + pop}"
    ident = io.derived() / f"{io.OUTPUT_PREFIX}{identity or 'decisions_' + pop}" / "decisions.parquet"
    assert ident.exists(), f"{ident} is missing: the population's decision table comes first"
    out = io.out(name or f"labels_{pop}")
    t0 = time.time()
    E = pd.read_parquet(typ / "attempts.parquet")
    C = pd.read_parquet(src / "candidates.parquet")
    P = E[options.KEY + ["pattern_B"]]
    D = population.decisions(C, P)[population.ATTEMPT_KEY + ["season"] + population.KEY + ["possession", "team_id", "opp_id", "t_dec", "kind", "pattern_B"]]
    att = pd.read_parquet(src / "attacks.parquet")
    off = pd.read_parquet(src / "offsets.parquet")
    shots = pd.read_parquet(src / "shots.parquet")
    ctx = pd.read_parquet(io.inp("attack_context"), columns=ATTACK + ["t_ctx"]).astype({"season": str})
    D = D.merge(att[ATTACK + ["t_end"]].astype({"season": str}), on=ATTACK, how="left", validate="many_to_one")
    D = D.merge(ctx, on=ATTACK, how="left", validate="many_to_one")
    assert D.t_end.notna().all() and D.t_ctx.notna().all(), "a decision has no attack row"
    where = paths_of(D)
    by_att = dict(tuple(att.groupby("sb_match_id")))
    offs = {mid: dict(zip(q.period.astype(int), q.offset)) for mid, q in off.groupby("sb_match_id")}
    jobs = [(where[mid], q, by_att[mid], offs.get(mid, {})) for mid, q in D.groupby("sb_match_id")]
    S, At = [], []
    with ProcessPoolExecutor(workers) as ex:
        for i, (s, at) in enumerate(ex.map(labels_match, jobs, chunksize=1)):
            S.append(s), At.append(at)
            if (i + 1) % 100 == 0:
                print(f"{i + 1}/{len(jobs)} matches, {time.time() - t0:.0f} s", flush=True)
    D = D.merge(pd.concat(S, ignore_index=True), on=population.KEY, how="left", validate="one_to_one")
    At = pd.concat(At, ignore_index=True).astype({"season": str})
    At["lost_att"] = At.next_team_r == At.opp_id
    D = D.merge(At[ATTACK + ["next_team_r"]], on=ATTACK, how="left", validate="many_to_one")
    D["lost_att"] = D.next_team_r == D.opp_id
    D = pd.concat([D, outcomes.shot_labels(D, shots)], axis=1)
    # the option labels
    D["k"] = options.option_index(D.pattern_B)
    D["completed"] = E.set_index(options.KEY).completed.reindex(pd.MultiIndex.from_frame(D[options.KEY])).to_numpy()
    imp = [io.data_root().joinpath(*IMPECT) / f"{s}.parquet" for s in sorted(D.season.astype(str).unique())]
    imp = [pd.read_parquet(p, columns=["sb_match_id", "sb_team_id", "period_id", "game_time_in_sec", "action_type", "action"]).assign(season=p.stem) for p in imp if p.exists()]
    merged = population.merged(C, P)
    D = D.merge(options.cross_relabel(merged, D, pd.concat(imp, ignore_index=True) if imp else None), on=options.KEY, how="left", validate="one_to_one")
    a_hat = options.deceleration(E)
    D["k_aim_B"] = options.aim_labels(E, D, a_hat)
    v_floor = options.carry_floor(E, D, D.k_aim_B.to_numpy())
    D["k_f3B"] = options.carry_labels(E, D, D.k_aim_B.to_numpy(), v_floor)
    keys = population.ATTEMPT_KEY + population.KEY
    T = targets.realised(D[list(dict.fromkeys(keys + targets.POSSESSION + ["t_dec"]))], At[targets.POSSESSION + ["t_end", "opp_xg20"]], shots)
    table = outcomes.decision_table(pd.read_parquet(ident), D, keys)
    out.mkdir(parents=True)
    table.to_parquet(out / "decisions.parquet", index=False)
    At[ATTACK + ["opp_id", "t_set", "t_end", "next_team_r", "lost_att", "opp_xg20"]].rename(columns={"next_team_r": "next_team"}).to_parquet(out / "attacks.parquet", index=False)
    D[keys + LABELS].to_parquet(out / "labels.parquet", index=False)
    D[keys + ["compact", "seam0", "spacing0", "lag0", "height0", "length0", "wide_overload", "lap_run"]].to_parquet(out / "geometry.parquet", index=False)
    T[keys + ["net_real", "t_end"]].to_parquet(out / "targets_td.parquet", index=False)
    info = {"decisions": int(len(D)), "impect seasons": [p.stem for p in (io.data_root().joinpath(*IMPECT) / f"{s}.parquet" for s in sorted(D.season.astype(str).unique())) if p.exists()],
            "deceleration a m/s^2": a_hat, "v_floor m/s": v_floor, "moved to a cross": int(D.moved.sum()),
            "decisions in matches without the second provider's pass events": int(D.no_pass_events.sum()),
            "labels changed": {"typed -> cross-checked": int((D.k != D.k_v2).sum()), "cross-checked -> after the aim rule": int((D.k_v2 != D.k_aim_B).sum()),
                               "after the aim rule -> final": int((D.k_aim_B != D.k_f3B).sum())},
            "final options": {o: int((D.k_f3B == j).sum()) for j, o in enumerate(OPTIONS)}, "FILTERED": int(D.filtered.sum()), "compact": int(D.compact.sum()),
            "minutes": round((time.time() - t0) / 60, 1)}
    (out / "info.json").write_text(json.dumps(info, indent=1, default=float))
    print(json.dumps(info, indent=1, default=float))


def links_match(job):
    path, att, rd = job
    return links.grid_runs(tracking.read_match(path), att, rd)


def link_table(pop, workers=4, types_name=None, name=None, source=None):
    """The links stage: our runs and the clock shift of each match half (lowblock.links.grid_runs, clock_shifts), then the
    pass decisions (the population's with the types' patterns) linked to their targeted runs."""
    src = io.derived() / f"{io.OUTPUT_PREFIX}{source or 'population_' + pop}"
    typ = io.derived() / f"{io.OUTPUT_PREFIX}{types_name or 'types_' + pop}"
    out = io.out(name or f"links_{pop}")
    t0 = time.time()
    C = pd.read_parquet(src / "candidates.parquet")
    D = population.decisions(C, pd.read_parquet(typ / "patterns.parquet"))
    D = D[D.kind == "pass"].copy()
    D["pid"] = np.where(D.actor_on_tape, D.player_id.astype(float), np.nan)        # the actor on the tape (the population's pid)
    seasons = [s for s in sorted(C.season.astype(str).unique()) if (io.data_root().joinpath(*RUNS) / f"{s}.parquet").exists()]
    R = pd.concat([pd.read_parquet(io.data_root().joinpath(*RUNS) / f"{s}.parquet", columns=links.RUN_COLUMNS).assign(season=s) for s in seasons], ignore_index=True) \
        if seasons else pd.DataFrame(columns=links.RUN_COLUMNS + ["season"])
    R = R[R.sb_match_id.isin(C.sb_match_id.unique())]
    maps = pd.concat([pd.read_parquet(io.data_root().joinpath(*PLAYER_MAP[:-1]) / PLAYER_MAP[-1].format(season=s), columns=["sb_match_id", "sc_player_id", "sb_player_id"]).assign(season=s)
                      for s in seasons], ignore_index=True) if seasons else pd.DataFrame(columns=["season", "sb_match_id", "sc_player_id", "sb_player_id"])
    # our runs in the matches with the provider's runs, and the clock shift of each half
    att = pd.read_parquet(src / "attacks.parquet")
    att = att[att.season.astype(str).isin(seasons) & att.sb_match_id.isin(R.sb_match_id.unique())]
    rd = pd.read_parquet(src / "readout.parquet", columns=["sb_match_id", "team_id", "possession", "period", "k", "period_start"])
    rd = rd[rd.sb_match_id.isin(att.sb_match_id.unique())]
    where = paths_of(att)
    by_rd = dict(tuple(rd.groupby("sb_match_id")))
    mids = sorted(att.sb_match_id.unique())
    by_att = dict(tuple(att.groupby("sb_match_id")))
    season_of = {m: str(q.season.iloc[0]) for m, q in by_att.items()}
    ours = []
    with ProcessPoolExecutor(workers) as ex:
        for i, (m, U) in enumerate(zip(mids, ex.map(links_match, [(where[m], by_att[m], by_rd[m]) for m in mids], chunksize=1))):
            ours.append(U.assign(season=season_of[m], sb_match_id=m))
            if (i + 1) % 100 == 0:
                print(f"{i + 1}/{len(mids)} matches, {time.time() - t0:.0f} s", flush=True)
    ours = pd.concat(ours, ignore_index=True) if ours else pd.DataFrame(columns=["season", "sb_match_id", "period", "player", "t0", "t1"])
    shifts = links.clock_shifts(R, ours) if len(R) else pd.DataFrame(columns=["season", "sb_match_id", "period", "shift", "lag", "paired", "overlap_s"])
    keys = population.ATTEMPT_KEY + population.KEY
    L = links.pass_links(D[keys + ["season", "t_dec", "pid"]], links.place_runs(R, shifts), maps)
    out.mkdir(parents=True)
    L[keys + ["run_pid", "run_subtype", "run_received", "run_gap", "n_runs"]].to_parquet(out / "pass_links.parquet", index=False)
    shifts.to_parquet(out / "shifts.parquet", index=False)
    info = {"pass decisions": int(len(L)), "seasons with the provider's runs": seasons, "linked": int((L.run_pid >= 0).sum()),
            "our runs": int(len(ours)), "match halves with a shift": int(len(shifts)), "of which the season median": int((~shifts.paired.astype(bool)).sum()),
            "minutes": round((time.time() - t0) / 60, 1)}
    (out / "info.json").write_text(json.dumps(info, indent=1))
    print(json.dumps(info, indent=1))


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="stage", required=True)
    for stage in ("types", "labels", "links"):
        s = sub.add_parser(stage)
        s.add_argument("pop")
        s.add_argument("--workers", type=int, default=4)
    a = ap.parse_args()
    if a.stage == "links":
        link_table(a.pop, a.workers)
    else:
        types(a.pop, a.workers) if a.stage == "types" else labels(a.pop, a.workers)


if __name__ == "__main__":
    main()
