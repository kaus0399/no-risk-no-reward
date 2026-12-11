"""Run the team analyses alone (teams, the risk-and-reward line, Table B3's persistence rows) and write them under
derived/analysis_<tag>/, never overwriting. CPU; prints aggregates.

  LOWBLOCK_DATA_ROOT=<data root> PYTHONPATH=src python scripts/run_teams.py <tag> [--options F] [--values F] [--receiver D]

Reads what scripts/run_analysis.py reads to build the decision table. Team take-up uses the one 'on' sample
(lowblock.prices.on: FILTERED decisions against a compact block). Writes teams.csv, persistence.csv, on_cuts.csv and
analysis.json (the line, the pooled on moments and take-up). Clubs and players appear as hashes only.
"""
import argparse
import json

import run_analysis

from lowblock import io
from lowblock import prices as P
from lowblock.analysis import persistence, players, teams


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("tag")
    ap.add_argument("--options", default=f"{io.OUTPUT_PREFIX}opt_ens.parquet")
    ap.add_argument("--values", default=f"{io.OUTPUT_PREFIX}vmix.parquet")
    ap.add_argument("--receiver", default=f"{io.OUTPUT_PREFIX}receiver")
    a = ap.parse_args()
    out = io.out(f"analysis_{a.tag}")
    X, _ = run_analysis.load(a)
    on, cuts = P.on(X)
    U = teams.team_seasons(X, on)
    fit, T = teams.risk_reward(U)
    _, _, US = players.risk_reward(X)
    tables = {"teams": T, "persistence": persistence.table_b3(U, US, teams.odd_even(X)), "on_cuts": cuts}
    single = {"teams: risk and reward": fit, "on moments (compact, FILTERED)": P.on_moments(X, on, P.on_sample(X))}
    out.mkdir(parents=True)
    for name, t in tables.items():
        t.to_csv(out / f"{name}.csv", index=False)
    (out / "analysis.json").write_text(json.dumps(single, indent=1, default=float))
    print(json.dumps(single, indent=1, default=float))
    print(tables["persistence"].to_string(index=False))


if __name__ == "__main__":
    main()
