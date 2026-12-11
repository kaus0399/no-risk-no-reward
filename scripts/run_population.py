"""The decision population from the raw data, in two steps. CPU; prints aggregates only.

  LOWBLOCK_DATA_ROOT=<data root> PYTHONPATH=src python scripts/run_population.py build <tag> [--seasons S ...]
      [--matches ID ...] [--limit N] [--workers 4]
  LOWBLOCK_DATA_ROOT=<data root> PYTHONPATH=src python scripts/run_population.py decide <tag> --patterns F

build: per match (lowblock.tracking, low_block, events, sync, population, frame, context) the clock offsets, the attacks, the
decision readout, the actions, the frame measures of the candidates, the shots and the lineup roles; then the attempt key over
the run's matches and the candidates. --matches: these provider match ids only; --limit: the first N matches per season.
Writes the folder io.out("population_<tag>") under derived/ (never overwriting): offsets, attacks, readout, actions,
candidates, measures, shots, roles (.parquet) and info.json.
decide: reads that folder and F (a table under derived/ with sb_match_id, period, ev_index and pattern_B for every candidate:
the option typing's patterns, scripts/run_labels.py types), and the teams' strength and fixture order from every match of
the folder's seasons (team stats and metadata only). Writes the folder io.out("decisions_<tag>"): decisions (identity, timing
and context columns), frame_table, and merged (every action left after carry absorption and the dribble merge: the windows'
actions; lowblock.population's columns, with completed = a pass with no outcome, True for every other type) (.parquet), and
info.json; when a candidate has no pattern, missing_patterns instead.
"""
import os

for _v in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
    os.environ.setdefault(_v, "1")
import argparse  # noqa: E402
import json  # noqa: E402
import time  # noqa: E402
from concurrent.futures import ProcessPoolExecutor  # noqa: E402

import pandas as pd  # noqa: E402

from lowblock import context, events, frame, io, low_block, population, sync, tracking  # noqa: E402
from lowblock.config import DEFAULT  # noqa: E402


def one(job):
    """Everything the population needs from one match."""
    path, season = job
    M = tracking.read_match(path)
    feed = low_block.read_feed(path)
    ev0 = events.read_events(path)
    off, dist = sync.offsets(M, feed["ball25"], ev0, feed["width"])
    ev = events.on_clock(ev0, off)
    att = low_block.attacks(M, feed, ev)
    rd = low_block.periods(low_block.readout(M, att))
    A = population.actions(M, feed, ev, att, rd, season)
    mid = {"season": season, "sb_match_id": feed["sb_match_id"]}
    return {"offsets": pd.DataFrame([{**mid, "period": p, "offset": o, "median_m": dist[p]} for p, o in off.items()]),
            "attacks": att.assign(**mid), "readout": rd.assign(**mid), "actions": A,
            "measures": frame.measures(M, population.candidates(A)), "shots": events.shots(ev, feed["sb_match_id"], season),
            "roles": context.lineup_roles(path, ev0).assign(sb_match_id=feed["sb_match_id"])}


def build(a):
    out = io.out(f"population_{a.tag}")
    t0 = time.time()
    paths = tracking.match_paths(io.data_root(), a.seasons)
    jobs = []
    for s in a.seasons:
        ps = [p for (ss, m), p in paths.items() if ss == s and (not a.matches or m in a.matches)]
        jobs += [(p, s) for p in (ps[: a.limit] if a.limit else ps)]
    parts = {k: [] for k in ("offsets", "attacks", "readout", "actions", "measures", "shots", "roles")}
    with ProcessPoolExecutor(a.workers) as ex:
        for i, r in enumerate(ex.map(one, jobs, chunksize=1)):
            for k in parts:
                parts[k].append(r[k])
            if (i + 1) % 50 == 0:
                print(f"{i + 1}/{len(jobs)} matches, {time.time() - t0:.0f} s", flush=True)
    T = {k: pd.concat(v, ignore_index=True) for k, v in parts.items()}
    T["actions"] = population.attempt_ids(T["actions"])
    T["candidates"] = population.candidates(T["actions"])
    out.mkdir(parents=True)
    for k, v in T.items():
        v.to_parquet(out / f"{k}.parquet", index=False)
    info = {"matches": len(jobs), "seasons": sorted({s for _, s in jobs}), "attacks": T["attacks"].groupby("season").size().to_dict(),
            "candidates": T["candidates"].groupby("season").size().to_dict(), "shots": int(len(T["shots"])), "minutes": round((time.time() - t0) / 60, 1)}
    (out / "info.json").write_text(json.dumps(info, indent=1, default=str))
    print(json.dumps(info, indent=1, default=str))


def decide(a):
    src, out = io.derived() / f"{io.OUTPUT_PREFIX}population_{a.tag}", io.out(f"decisions_{a.tag}")
    C, M_, R = (pd.read_parquet(src / f"{k}.parquet") for k in ("candidates", "measures", "roles"))
    C["season"] = C.season.astype(str)
    P = pd.read_parquet(io.derived() / a.patterns, columns=population.KEY + ["pattern_B"])
    T, info = {}, {"population": src.name, "patterns": a.patterns}
    miss = ~pd.MultiIndex.from_frame(C[population.KEY]).isin(pd.MultiIndex.from_frame(P[population.KEY]))
    if miss.any():
        T["missing_patterns"] = C.loc[miss, ["season"] + population.KEY]
        info["candidates without a pattern"] = T["missing_patterns"].groupby("season").size().to_dict()
    else:
        paths = tracking.match_paths(io.data_root(), sorted(C.season.unique()))
        rows = [context.team_rows(p, s) for (s, _), p in paths.items()]            # match-folder order: the strength sums run in it
        S, F = context.strength(pd.concat([r[0] for r in rows], ignore_index=True)), context.fixture_order(pd.concat([r[1] for r in rows], ignore_index=True))
        V = population.merged(C, P)
        D = context.add(population.identity(population.decisions(C, P)), S, F, R)
        T["decisions"], T["frame_table"] = D, frame.table(D, M_)
        T["merged"] = V[population.ATTEMPT_KEY + ["season"] + population.KEY + ["possession", "team_id", "opp_id", "t_set", "t_end", "t0", "t_dec",
                                                                              "tau_dec", "since_set", "kind", "completed", "player_id", "pattern_B"]]
        info["decisions"] = D.groupby("season").size().to_dict()
    out.mkdir(parents=True)
    for k, v in T.items():
        v.to_parquet(out / f"{k}.parquet", index=False)
    (out / "info.json").write_text(json.dumps(info, indent=1, default=str))
    print(json.dumps(info, indent=1, default=str))


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="step", required=True)
    b = sub.add_parser("build")
    b.add_argument("tag")
    b.add_argument("--seasons", nargs="+", default=list(DEFAULT.seasons.all))
    b.add_argument("--matches", nargs="+", type=int, help="provider match ids (a partial run)")
    b.add_argument("--limit", type=int, help="first N matches per season (a smoke run)")
    b.add_argument("--workers", type=int, default=4)
    d = sub.add_parser("decide")
    d.add_argument("tag")
    d.add_argument("--patterns", required=True, help="table under derived/ with sb_match_id, period, ev_index, pattern_B per candidate")
    a = ap.parse_args()
    (build if a.step == "build" else decide)(a)


if __name__ == "__main__":
    main()
