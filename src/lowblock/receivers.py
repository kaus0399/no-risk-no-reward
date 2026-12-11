"""The receiver labels (lowblock.heads' receiver and completion heads): at each decision, at the strike frame (the slot
table's N0), the passer's slot, the slot that received the ball and the slot the pass was aimed at.

  onb        the passer's slot: the actor's own slot among the attacking slots (own_found), else the attacking slot nearest
             the ball
  candidates the attacking slots on the tape, the passer's left out (n_cand)
  rec_slot   the recipient's slot among the candidates (the event's recipient; -1 none)
  tgt_slot   the slot of the off-ball run the pass was aimed at (the pass-run link; tgt_from_run for a failed pass), else the
             recipient's
  a_row      a completed pass or cross whose recipient is a candidate (who receives)
  f_row      a failed pass or cross whose target is a candidate (completion's failed passes)
  keep       the ball not yet struck at the strike frame: its acceleration (ball_acc) below receiver.max_ball_acc

The actor and the recipient are read from the decision's event in the match's event file, found by (period, provider index).
An event file can give the same (period, index) to two different events (different times, types and players); there the
event nearest the decision's own event time is taken (event_players). The decisions' stable keys stay unique.
"""
import numpy as np
import pandas as pd

from lowblock.config import DEFAULT
from lowblock.events import event_seconds

SLOTS = 11
PASSES = ("pass", "cross")


def labels(slot_pid, N0, actor, recipient, run_player, kind, completed, cfg=DEFAULT):
    """slot_pid [n, 22] (provider ids, -1 empty), N0 [n, 23, 6] the tracking at the strike frame; actor, recipient,
    run_player [n] provider ids (-1 or less: none); kind, completed [n]. A dict of [n] arrays (see the module notes)."""
    sp = np.asarray(slot_pid)[:, :SLOTS]
    actor, recipient, run_player = (np.asarray(x, "int64") for x in (actor, recipient, run_player))
    there = np.isfinite(N0[:, 1:1 + SLOTS, 0])
    dist = np.where(there, np.hypot(N0[:, 1:1 + SLOTS, 0] - N0[:, :1, 0], N0[:, 1:1 + SLOTS, 1] - N0[:, :1, 1]), np.inf)
    own = (sp == actor[:, None]) & (actor >= 0)[:, None]
    onb = np.where(own.any(1), own.argmax(1), dist.argmin(1))
    cand = there & (np.arange(SLOTS)[None, :] != onb[:, None])
    rec = (sp == recipient[:, None]) & (recipient >= 0)[:, None] & cand
    run = (sp == run_player[:, None]) & (run_player >= 0)[:, None] & cand
    rec_slot, run_slot = np.where(rec.any(1), rec.argmax(1), -1), np.where(run.any(1), run.argmax(1), -1)
    ispass, comp = np.isin(np.asarray(kind).astype(str), PASSES), np.asarray(completed, bool)
    tgt_slot = np.where(run_slot >= 0, run_slot, rec_slot)
    acc = np.hypot(N0[:, 0, 4].astype(float), N0[:, 0, 5].astype(float))
    return {"onb": onb.astype(np.int8), "own_found": own.any(1), "n_cand": cand.sum(1).astype(np.int8), "rec_slot": rec_slot.astype(np.int8), "tgt_slot": tgt_slot.astype(np.int8),
            "tgt_from_run": (run_slot >= 0) & ~comp & ispass, "a_row": ispass & comp & (rec_slot >= 0), "f_row": ispass & ~comp & (tgt_slot >= 0),
            "keep": acc < cfg.receiver.max_ball_acc, "ball_acc": acc.astype(np.float32)}


def event_players(path, period, ev_index, t0):
    """The actor and the pass recipient (provider ids, -1 none) of each decision's event: the event at (period, provider
    index ev_index) in the match's event file; where the file gives that (period, index) to more than one event (a few files
    do), the one whose time is nearest the decision's event time t0 (seconds into the period)."""
    E = pd.read_csv(path / "statsbomb" / "events.csv", usecols=["period", "index", "timestamp", "player_id", "pass_recipient_id"], low_memory=False)
    E["t"] = event_seconds(E.timestamp)
    q = pd.DataFrame({"period": np.asarray(period, "int64"), "index": np.asarray(ev_index, "int64"), "t0": np.asarray(t0, float), "row": np.arange(len(t0))})
    m = q.merge(E, on=["period", "index"], how="left")
    m["gap"] = (m.t - m.t0).abs()
    m = m.sort_values(["row", "gap"], kind="stable").drop_duplicates("row")
    return m.player_id.fillna(-1).astype(float).astype("int64").to_numpy(), m.pass_recipient_id.fillna(-1).astype(float).astype("int64").to_numpy()
