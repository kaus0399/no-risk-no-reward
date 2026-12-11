"""Two-pass moves and the drawn-move pairs: the samples the drawn-move check (lowblock.analysis.drawn_move) reads.

A two-pass move is a completed pass followed, as the possession's next decision, by a pass from the player who received it,
with nobody else on the ball in between.

Every two-pass move: two consecutive decisions of one possession (same match, period, team and possession; the next decision
in time), the first a pass or cross completed to a recipient identified in its window (a_row), the second a pass or cross,
any outcome, made by that recipient (the same provider id in his slot of the first window and in the passer's slot of the
second), and his next action: every action of the event data between the two (a pass, carry, take-on or shot) is his own
(the recipient id of pass 1; an action without a known actor counts as someone else's). No time limit.

The pairs: the two-pass moves whose second decision comes at most 4 s after the first (decision times), made by the first
pass's recipient as the event data name him, whose second receiver is known (the recipient of a completed pass, else the named target of a failed
one) and on the tape at pass 1's strike, whose pass 1 has its end point and pass 2 its event duration, and whose second
receiver is on the tape, with a velocity, when pass 2 arrives (pass 2's strike plus its event duration).

The pairs count consecutive decisions only, without the next-action rule of the moves: within 4 s another player is on the
ball in between in about one pair in ten thousand.
"""
from pathlib import Path

import numpy as np
import pandas as pd

from lowblock.config import ANALYSIS, DEFAULT

KEY = ["group", "attempt_id"]
POSSESSION = ["group", "season", "sb_match_id", "team_id", "period", "possession"]
PASSES = ("pass", "cross")


def _sorted(decisions, labels):
    """Decisions with their receiver labels, by possession and time; the next decision of the same possession beside each."""
    X = decisions.merge(labels, on=KEY, validate="one_to_one").sort_values(POSSESSION + ["t_dec", "attempt_id"]).reset_index(drop=True)
    nx = X.shift(-1)
    same = (X[POSSESSION].to_numpy() == nx[POSSESSION].to_numpy()).all(1)
    return X, nx, same


def read_slots(folder, frames=False):
    """One row per decision of the per-match slot files: group (the file name's first part), attempt_id, file, slot_pid
    (the provider id in each attacking slot) and, with frames, N0 (the tracking at the strike)."""
    rows = []
    for f in sorted(Path(folder).glob("*.npz")):
        z = np.load(f)
        d = {"group": f.name.split("_")[0], "attempt_id": z["attempt_id"], "file": f.name, "slot_pid": list(z["slot_pid"])}
        if frames:
            d["N0"] = list(z["N0"])
        rows.append(pd.DataFrame(d))
    return pd.concat(rows, ignore_index=True)


def moves(decisions, labels, slot_pid, actions):
    """One row per two-pass move: a completed pass and the next decision of the possession, a pass by its recipient that is his
    next action. decisions: group, attempt_id, season, sb_match_id, team_id, period, possession, t_dec; labels:
    group, attempt_id, kind, a_row, rec_slot, onb (the receiver labels); slot_pid: the provider id in each attacking slot
    [n, 11+], indexed by (group, attempt_id); actions: every action of the possessions in the event data (group, attempt_id,
    sb_match_id, period, ev_index, player_id, recipient_id). Returns group, a1, a2, season, sb_match_id and gap (s)."""
    X, _, same = _sorted(decisions[KEY + POSSESSION[1:] + ["t_dec"]], labels[KEY + ["kind", "a_row", "rec_slot", "onb"]])
    passes = X.kind.isin(PASSES).to_numpy()
    rows = np.where(same & passes & X.a_row.to_numpy(bool) & np.r_[passes[1:], False])[0]
    ids = slot_pid.reindex(pd.MultiIndex.from_frame(X[KEY])).to_numpy(float)
    rec = ids[rows, X.rec_slot.to_numpy(int)[rows]]
    passer = ids[rows + 1, X.onb.to_numpy(int)[rows + 1]]
    r = rows[np.isfinite(rec) & (rec == passer)]
    r = r[~someone_else_between(X.group.to_numpy()[r], X.attempt_id.to_numpy()[r], X.attempt_id.to_numpy()[r + 1], actions)]
    return pd.DataFrame({"group": X.group.to_numpy()[r], "a1": X.attempt_id.to_numpy()[r], "a2": X.attempt_id.to_numpy()[r + 1], "season": X.season.to_numpy()[r],
                         "sb_match_id": X.sb_match_id.to_numpy()[r], "gap": X.t_dec.to_numpy()[r + 1] - X.t_dec.to_numpy()[r]})


def someone_else_between(group, a1, a2, actions):
    """Per (a1, a2): whether an action of the event data lies between the two (same match and period, by ev_index) whose actor
    is not the recipient of a1 (a missing id is never the recipient)."""
    A = actions[KEY + ["sb_match_id", "period", "ev_index", "player_id", "recipient_id"]].sort_values(["group", "sb_match_id", "period", "ev_index"]).reset_index(drop=True)
    pos = pd.Series(np.arange(len(A)), index=pd.MultiIndex.from_frame(A[KEY]))
    p1 = pos.reindex(pd.MultiIndex.from_arrays([group, a1])).to_numpy(int)
    p2 = pos.reindex(pd.MultiIndex.from_arrays([group, a2])).to_numpy(int)
    n = np.maximum(p2 - p1 - 1, 0)
    move = np.repeat(np.arange(len(p1)), n)
    rows = np.repeat(p1 + 1, n) + np.arange(n.sum()) - np.repeat(np.cumsum(n) - n, n)
    actor, rec = A.player_id.to_numpy(float)[rows], A.recipient_id.to_numpy(float)[p1][move]
    other = ~((actor == rec) & (actor >= 0))                                 # a missing id (NaN or -1) is never the recipient
    return np.bincount(move, weights=other, minlength=len(p1)) > 0


def pairs(decisions, events, labels, slots, frames_after, windows, cfg=DEFAULT):
    """One row per drawn-move pair: a two-pass move within 4 s whose second receiver is on the tape at pass 1's strike and
    when pass 2 arrives.
    decisions: group, attempt_id, season, sb_match_id, team_id, period, possession, t_dec, filtered,
    brk; events: group, attempt_id, player_id, recipient_id, t0, t1, b1d, b1y (the action's event data); labels: group,
    attempt_id, kind, a_row, f_row, rec_slot, tgt_slot, onb, filtered; slots: one row per decision with group, attempt_id,
    file (its match file), slot_pid [11+] and N0 (the tracking at the strike, [23, 6]) as object columns; frames_after and
    windows: the per-match folders. Returns one row per pair: group, season, sb_match_id, file, gap, a1, a2, onb1, r1, j, s2,
    b1d, b1y, dur1, completed2, filtered2, brk2, one_two, kind1, kind2; by season, match file and pass 1's row in its window
    file (the order the drawn-move check reads them in)."""
    gap_max, last, dt = max(ANALYSIS.drawn_gaps_s), cfg.frames.after - 1, cfg.frames.dt
    D = decisions[KEY + POSSESSION[1:] + ["t_dec", "filtered", "brk"]].merge(events[KEY + ["player_id", "recipient_id", "t0", "t1", "b1d", "b1y"]], on=KEY, validate="one_to_one")
    X, nx, same = _sorted(D, labels[KEY + ["kind", "a_row", "f_row", "rec_slot", "tgt_slot", "onb"]].rename(columns={"kind": "kind_l"}))
    S = slots.set_index(KEY).reindex(pd.MultiIndex.from_frame(X[KEY]))
    sp, N0, file = np.stack(S.slot_pid.to_numpy()).astype(float), np.stack(S.N0.to_numpy()), S.file.to_numpy()
    n = len(X)
    nxt = np.minimum(np.arange(n) + 1, n - 1)
    a_row, f_row, kind = X.a_row.to_numpy(bool), X.f_row.to_numpy(bool), X.kind_l.to_numpy()
    rec, tgt, onb = X.rec_slot.to_numpy(int), X.tgt_slot.to_numpy(int), X.onb.to_numpy(int)
    gap = np.where(same, nx.t_dec.to_numpy(float) - X.t_dec.to_numpy(float), np.nan)
    his = same & a_row & np.isin(kind[nxt], PASSES) & (nx.player_id.to_numpy(float) == X.recipient_id.to_numpy(float)) & (gap > 0) & (gap <= gap_max)
    known = a_row[nxt] | f_row[nxt]
    s2 = np.where(a_row[nxt], rec[nxt], tgt[nxt])
    p_r1, p_r2 = sp[np.arange(n), np.clip(rec, 0, 10)], sp[nxt, np.clip(s2, 0, 10)]
    same_first = sp[nxt, onb[nxt]] == p_r1
    hit = (sp[:, :11] == p_r2[:, None]) & np.isfinite(N0[:, 1:12, 0])
    dur2 = np.where(same, nx.t1.to_numpy(float) - nx.t0.to_numpy(float), np.nan)
    base = his & known & same_first & hit.any(1) & np.isfinite(X.b1d.to_numpy(float)) & np.isfinite(X.b1y.to_numpy(float)) & np.isfinite(dur2)
    k2 = np.clip(np.rint(np.nan_to_num(dur2) / dt), 0, last).astype(int)
    got, wrow = np.zeros(n, bool), np.full(n, -1)
    for fn in np.unique(file[base]):
        r = np.where(base & (file == fn))[0]
        f9, z = np.load(frames_after / fn), np.load(windows / fn)
        q9 = pd.Series(np.arange(len(f9["attempt_id"])), index=f9["attempt_id"]).loc[X.attempt_id.to_numpy()[nxt[r]]].to_numpy()
        zrow = pd.Series(np.arange(len(z["attempt_id"])), index=z["attempt_id"])
        qz, wrow[r] = zrow.loc[X.attempt_id.to_numpy()[nxt[r]]].to_numpy(), zrow.loc[X.attempt_id.to_numpy()[r]].to_numpy()
        k, s = k2[r], s2[r]
        XY, there = f9["XY"], f9["there"]
        pos = np.where(there[q9, k][:, None], XY[q9, k, s], np.nan)
        prev = (k >= 1) & there[q9, np.clip(k - 1, 0, last)]
        vel = np.where((k == 0)[:, None], z["N"][qz, 0, 1 + s, 2:4], np.where(prev[:, None], (XY[q9, k, s] - XY[q9, np.clip(k - 1, 0, last), s]) / dt, np.nan))
        got[r] = np.isfinite(pos).all(1) & np.isfinite(vel).all(1)
    r = np.where(base & got)[0]
    q = nxt[r]
    filt2 = labels.set_index(KEY).filtered.reindex(pd.MultiIndex.from_frame(X[KEY])).to_numpy(bool)[q]
    return pd.DataFrame({"group": X.group.to_numpy()[r], "season": X.season.to_numpy()[r], "sb_match_id": X.sb_match_id.to_numpy()[r], "file": file[r], "gap": gap[r],
                         "a1": X.attempt_id.to_numpy()[r], "a2": X.attempt_id.to_numpy()[q], "onb1": onb[r], "r1": rec[r], "j": hit.argmax(1)[r], "s2": s2[r],
                         "b1d": X.b1d.to_numpy(float)[r], "b1y": X.b1y.to_numpy(float)[r], "dur1": X.t1.to_numpy(float)[r] - X.t0.to_numpy(float)[r],
                         "completed2": a_row[q], "filtered2": filt2, "brk2": np.where(filt2, X.brk.to_numpy(float)[q], np.nan), "one_two": p_r2[r] == sp[r, onb[r]],
                         "kind1": kind[r], "kind2": kind[q], "wrow": wrow[r]}).sort_values(["season", "file", "wrow"], kind="stable").drop(columns="wrow").reset_index(drop=True)
