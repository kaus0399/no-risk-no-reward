"""The decision set: which decisions every head and every analysis uses.

A decision of the frame table is kept unless it is a data error (config.data_errors):
  - the passer more than passer_far_m from the ball at the decision frame (the frame table's gap_passer_new): his slot or
    the tracking is wrong;
  - a flagged step-back (the frame table's left_early): the ball was still leaving the passer at the earliest frame allowed
    (config.step_back.max_rows), so the moment before it left is not in the window.
A decision whose gap is missing is kept.
"""
from lowblock.config import DEFAULT


def kept(frame_table, cfg=DEFAULT):
    """Boolean mask over the frame table's rows, in its order: True for a decision that is kept (not a data error)."""
    drop = (frame_table.gap_passer_new > cfg.data_errors.passer_far_m) | frame_table.left_early.astype(bool)
    return ~drop.to_numpy()
