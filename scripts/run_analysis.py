"""Run the analysis layer and write its tables under derived/analysis_<tag>/ (never overwriting). CPU; prints aggregates.

  LOWBLOCK_DATA_ROOT=<data root> PYTHONPATH=src python scripts/run_analysis.py <tag> [--options F] [--values F] [--receiver D]
      [--baseline-decisions kept|all]

Reads the named inputs (lowblock.io.INPUTS, of the run set by LOWBLOCK_RUN; a missing one stops the run, naming the stage
that writes it) and the model's held-out tables under derived/: the option values Q (--options), V = V_mix (--values) and
the receiver head's scores (--receiver, one fold_<season>.npz per season, which also mark the receiver and completion heads'
population). The model's tables must come from the same decision set as the inputs (table.build's asserts stop the run
otherwise). Writes: what a clean break is
worth, validation (Table 1, receiver, V against Q, the in-behind rating against what happened), prices (pooled, by zone, carry
against recycle, the priced cells, the 'on' cuts and moments), release timing, Section 4.1.4, teams, players, patterns
(Table 2, by club), persistence, the drawn-move check, and analysis.json with the single numbers. Clubs and players appear as
hashes only.
Table 1 sets V beside three baselines (lowblock.baselines: ball-only, context, hand-built tracking features), fitted here on
the kept decisions or on all decisions (--baseline-decisions), in the windows' order (match files by name, rows as saved);
their held-out values are written to baselines.parquet. The drawn-move check (lowblock.analysis.drawn_move) values the
two-pass pairs with the fold graphs and saved heads at each decision's decision frame: the result on the pairs whose pass 2
lies in the heads' population, every pair beside it, the propensity on the frames, and the coverage of the pairs and of every
two-pass move. CPU: about an hour, most of it the drawn-move check.
"""
import argparse
import json

import numpy as np
import pandas as pd

from lowblock import baselines as BL
from lowblock import decisions, io
from lowblock import prices as P
from lowblock.analysis import bootstrap as B
from lowblock.analysis import drawn_move, outcomes, patience, patterns, players, release, table, teams
from lowblock.analysis import two_pass as TP
from lowblock.analysis import persistence as PS
from lowblock.analysis import validation as VA
from lowblock.config import DEFAULT, OPTIONS

# the stage that writes each input read here (lowblock.io.INPUTS)
STAGE = {"shots": "population build (run_population.py build)", "attempts": "option typing (run_labels.py types)",
         "frame_table": "population decide (run_population.py decide)", "decisions": "labels (run_labels.py labels)", "labels": "labels (run_labels.py labels)",
         "geometry": "labels (run_labels.py labels)", "targets_td": "labels (run_labels.py labels)", "windows": "windows (run_windows.py windows)",
         "frames_after": "windows (run_windows.py tables)", "slots": "windows (run_windows.py tables)", "receiver_labels": "windows (run_windows.py tables)",
         "window_labels": "windows (run_windows.py tables)"}
BASELINE_LABELS = {"ball-only": "ball", "context": "ctx", "hand-built": "hand"}


def path(name):
    """Where an input is read (lowblock.io.inp); stops, naming the stage that writes it, when it is missing."""
    p = io.inp(name)
    if not p.exists():
        raise FileNotFoundError(f"input '{name}' is missing ({p.name} under derived/): run the {STAGE[name]} stage for run '{io.run_tag()}' first")
    return p


def read(name, columns=None):
    """An input table (lowblock.io.inp), read as its stage wrote it."""
    return pd.read_parquet(path(name), columns=columns)


def layoff_table():
    """Each attempt's lay-off rule: group, attempt_id, prev_between and since_rec with both ids present
    (validation.layoff_history), and layoff_ok (validation.layoff_ok: whether the lay-off is possible)."""
    H = VA.layoff_history(read("attempts", table.KEY + ["player_id", "prev_between", "since_rec"]))
    return H.assign(layoff_ok=VA.layoff_ok(H.prev_between, H.since_rec))


def load(a):
    """The decision table (one row per kept decision: keys, context, the final option label, outcomes, block geometry, realised
    possession value, lay-off history and the model's values V and Q) and the receiver head's scores on those decisions."""
    der = io.derived()
    X = table.build(read("decisions"), read("frame_table", table.KEY + ["gap_passer_new", "left_early"]), read("geometry", table.KEY + table.GEOMETRY),
                    read("targets_td", table.KEY + ["net_real", "t_end"]), layoff_table(),
                    pd.read_parquet(der / a.values), pd.read_parquet(der / a.options))
    rec = pd.concat([pd.DataFrame({c: np.load(der / a.receiver / f"fold_{s}.npz")[c] for c in ("group", "attempt_id", "a_row", "a_top1", "a_top3")}) for s in DEFAULT.seasons.all],
                    ignore_index=True).astype({"group": str})
    Pr = pd.read_parquet(der / a.propensity, columns=table.KEY + [f"p_{j}" for j in range(len(OPTIONS))]).astype({"group": str})
    n = len(X)
    X = X.merge(Pr, on=table.KEY, how="left", validate="one_to_one")
    assert len(X) == n and X[[f"p_{j}" for j in range(len(OPTIONS))]].notna().all().all(), "a decision has no propensity"
    return X, rec.merge(X[table.KEY], on=table.KEY)


def folders():
    return {name: path(name) for name in ("windows", "window_labels", "frames_after")}


def two_pass_samples():
    """The drawn-move pairs and every two-pass move (lowblock.analysis.two_pass), from the decisions, the event data of the
    attempts, the receiver labels and the per-match slot, window and after-strike files."""
    D = read("decisions").astype({"season": str})
    L = read("receiver_labels")
    S = TP.read_slots(path("slots"), frames=True)
    A = read("attempts", table.KEY + ["sb_match_id", "period", "ev_index", "player_id", "recipient_id", "t0", "t1", "b1d", "b1y"])
    moves = TP.moves(D, L, pd.DataFrame(np.stack(S.slot_pid.to_numpy()), index=pd.MultiIndex.from_frame(S[table.KEY])), A)
    return TP.pairs(D, A, L, S, path("frames_after"), path("windows")), moves


def baseline_values(decision_set):
    """The three baselines' held-out values on the decision set ('kept' or 'all'), the models seeing the decisions in the
    windows' order."""
    D = read("decisions").astype({"season": str}).drop(columns=["option"])
    D = D.merge(read("frame_table", table.KEY + ["frame_shift", "onb", "gap_passer_new", "left_early"]), on=table.KEY, validate="one_to_one")
    D = D.merge(read("geometry", table.KEY + ["seam0", "spacing0", "lag0"]), on=table.KEY, validate="one_to_one")
    if decision_set == "kept":
        D = D[decisions.kept(D)].reset_index(drop=True)
    val, place, F = BL.read_windows(D, path("windows"))
    D = pd.concat([D.assign(absy=D.by.abs(), val=val), F], axis=1).iloc[np.argsort(place)].reset_index(drop=True)
    out, log = D[table.KEY].copy(), {}
    for name in BL.MODELS:
        O, log[name] = BL.out_of_fold(D, name)
        out = pd.concat([out, O], axis=1)
    return out, log


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("tag")
    ap.add_argument("--options", default=f"{io.OUTPUT_PREFIX}opt_ens.parquet")
    ap.add_argument("--values", default=f"{io.OUTPUT_PREFIX}vmix.parquet")
    ap.add_argument("--receiver", default=f"{io.OUTPUT_PREFIX}receiver")
    ap.add_argument("--propensity", default=f"{io.OUTPUT_PREFIX}propensity.parquet")
    ap.add_argument("--baseline-decisions", choices=("kept", "all"), default="kept")
    a = ap.parse_args()
    out = io.out(f"analysis_{a.tag}")
    X, rec = load(a)
    bv, blog = baseline_values(a.baseline_decisions)
    X = X.merge(bv, on=table.KEY, how="left", validate="one_to_one")
    f, compact, sea = X.filtered.to_numpy(bool), X.compact.to_numpy(bool), X.season.to_numpy()
    mc, W = B.match_weights(X.sb_match_id, sea)
    tables, single = {}, {"data": {"decisions": int(len(X)), "FILTERED": int(f.sum()), "compact FILTERED": int((f & compact).sum()), "seasons": list(DEFAULT.seasons.all),
                                   "options": a.options, "values": a.values, "receiver": a.receiver, "baselines fitted on": a.baseline_decisions}}
    # what a clean break is worth (Section 3.1) and validation (Section 3.4, Appendix E)
    single["what a clean break is worth"] = outcomes.clean_break_worth(X, read("shots").astype({"season": str}), mc, W)
    tables["table1"] = VA.table1(X, BASELINE_LABELS)
    priced, tables["priced_cells"] = P.priced_cells(X.zone, X.k, sea)
    single["V against Q of the option played"] = VA.v_against_played(X, mc, W)
    tables["in_behind_reliability"], single["in behind rating against what happened"] = VA.played_reliability(X, OPTIONS.index("in behind"), mc, W)
    single["receiver head"] = VA.receiver_accuracy(rec)
    single["V outside the options' Q range"] = VA.v_outside_q(X, VA.open_options(X.zone, priced, X.layoff_ok))
    # prices and 'on' moments (Sections 4.1.1, 4.1.2)
    tables["prices"], tables["zone_prices"] = P.pooled_prices(X, priced), P.zone_prices(X, priced)          # in support (Figure 4)
    tables["zone_prices_every_decision"] = P.zone_prices(X, priced, in_support=False)                          # Appendix F
    tables["carry_against_recycle"] = P.raw_against_price(X, OPTIONS.index("carry"))
    on, tables["on_cuts"] = P.on(X)                                        # the one 'on' sample: compact, FILTERED
    single["on moments (compact, FILTERED)"] = P.on_moments(X, on, P.on_sample(X))
    tables["release"] = release.by_option(X, mc, W, compact)                    # Section 4.1.3, compact block
    # Section 4.1.4: V's clean-break chance on FILTERED decisions, realised possession net xG
    v = np.where(f, X.p_break.to_numpy(float), np.nan)
    tables["section_414"], tables["section_414_cuts"] = patience.forcing_by_group(X, v, X.net_real.to_numpy(float), mc, W)
    # teams (Section 4.3.1) and players (Section 4.3.2)
    U = teams.team_seasons(X, on)
    single["teams: risk and reward"], tables["teams"] = teams.risk_reward(U)
    E, single["players: risk and reward"], US = players.risk_reward(X)
    tables["players"] = E
    # patterns (Section 4.2)
    tables["table2"] = patterns.table2(X, on, mc, W)
    tables["club_patterns"], single["patterns per 100 decisions"] = patterns.by_club(X, mc, W)
    # persistence (Appendix B.4)
    tables["persistence"] = PS.table_b3(U, US, teams.odd_even(X))
    # the drawn-move check (Section 4.4.2), the saved heads at the decision frames
    F = read("frame_table", table.KEY + ["frame_shift", "onb", "gap_passer_new", "left_early"])
    pairs, moves = two_pass_samples()
    dm, single["drawn move"], D = drawn_move.release(pairs, moves, F, read("labels", table.KEY + ["k_f3B"]), rec, folders(), layoff_table())
    tables |= dm
    out.mkdir(parents=True)
    for name, T in tables.items():
        T.to_csv(out / f"{name}.csv", index=False)
    (out / "analysis.json").write_text(json.dumps(single, indent=1, default=float))
    bv.to_parquet(out / "baselines.parquet", index=False)
    D.to_parquet(out / "drawn_move_pairs.parquet", index=False)
    (out / "baselines.json").write_text(json.dumps(blog, indent=1))
    pd.set_option("display.width", 250, "display.max_columns", 30, "display.max_colwidth", 60)
    print(json.dumps(single, indent=1, default=float))
    for name in ("table1", "prices", "release", "section_414", "table2", "persistence", "drawn_move", "drawn_move_all_pairs", "drawn_move_support", "drawn_move_coverage"):
        print(f"\n{name}\n", tables[name].to_string(index=False))


if __name__ == "__main__":
    main()
