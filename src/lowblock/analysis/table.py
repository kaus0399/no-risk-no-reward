"""The decision table every analysis reads: one row per kept decision, with its outcomes, label, block geometry, realised
possession value and the model's values.

Kept decisions drop the data errors (lowblock.decisions.kept): the passer more than `passer_far_m` from the ball at the
decision frame, and flagged step-backs (the ball left earlier than the earliest frame allowed). The model's tables must hold
exactly the kept decisions, with the same option labels.
"""
from lowblock.analysis.validation import layoff_ok
from lowblock.config import DEFAULT, OPTIONS
from lowblock.decisions import kept

KEY = ["group", "attempt_id"]
GEOMETRY = ["compact", "seam0", "spacing0", "lag0", "wide_overload", "lap_run"]
V = ["p_turn", "p_break", "p_shot"]
Q = [f"{h}_{a}" for a in range(len(OPTIONS)) for h in ("pt", "ps", "pb", "xg")]


def build(decisions, frame_table, geometry, targets, layoff, values, options, cfg=DEFAULT):
    """decisions: the combined decision table, one row per decision (keys, season, match, team, time, zone, outcomes,
    decision-maker and the final option label `option`); frame_table: the data-error measures; geometry: the block at the
    strike; targets: the realised possession net xG (net_real) and the possession's end (t_end); layoff: the lay-off
    precondition (prev_between, since_rec); values: V (p_turn, p_break, p_shot); options: Q (pt_a, ps_a, pb_a, xg_a), whose
    label column k must equal the final label. The returned table holds the final label as k."""
    K = frame_table.loc[kept(frame_table, cfg), KEY].reset_index(drop=True)
    assert len(values) == len(K) and len(options) == len(K), "the model's tables must hold exactly the kept decisions"
    X = decisions.rename(columns={"option": "k"}).astype({"season": str}).merge(K, on=KEY)
    X = X.merge(geometry[KEY + GEOMETRY], on=KEY, validate="one_to_one").merge(targets[KEY + ["net_real", "t_end"]], on=KEY, validate="one_to_one")
    L = layoff[KEY].assign(layoff_ok=layoff_ok(layoff.prev_between, layoff.since_rec))
    X = X.merge(L, on=KEY, how="left", validate="one_to_one").fillna({"layoff_ok": False})
    X = X.merge(values[KEY + V], on=KEY, validate="one_to_one")
    X = X.merge(options[KEY + ["k"] + Q].rename(columns={"k": "k_options"}), on=KEY, validate="one_to_one")
    assert len(X) == len(K), "the model's tables do not hold every kept decision"
    assert (X.k == X.k_options).all(), "the option heads were fitted on other labels"
    return X.drop(columns="k_options").assign(layoff_ok=lambda d: d.layoff_ok.astype(bool), compact=lambda d: d.compact.astype(bool))
