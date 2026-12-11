"""The decision frame and the data-error measures (config.step_back; read by lowblock.decisions.kept).

The strike frame is the frame nearest the decision time t_dec (window row 0 of lowblock.tracking.windows; row r is r model
frames earlier, in the same period and on the tape). Positions are the windows' (depth and lateral in the attacking team's
frame, at single precision; a row not on the tape, or an empty slot, is missing).
  - onb, the passer's slot: the decision's actor among the attacking slots at the strike frame (the first eleven attacking
    players on the tape, in provider-id order), else the attacking slot nearest the ball there.
  - The decision frame of a pass or cross steps back from row 0 one row at a time, at most max_rows, while the ball is leaving
    the passer: the ball-to-passer distance grows into the row by more than leave_speed_ms over the model frame before it (a
    missing rate is never leaving). frame_shift = the rows stepped back; left_early = still leaving at row max_rows (the ball
    left before the earliest frame allowed). Carries, take-ons and shots keep row 0 and are never flagged.
  - gap_passer_new: the ball-to-passer distance at the decision frame.
"""
import numpy as np

from lowblock.config import DEFAULT, EVENTS
from lowblock.population import ATTEMPT_KEY, KEY
from lowblock.tracking import attack_sign, step, take


def measures(M, rows, cfg=DEFAULT, ev_cfg=EVENTS):
    """rows: actions of one match (population.actions) with row_dec, team_id, period, player_id, kind. Returns their KEY with
    onb, frame_shift, left_early and gap_passer_new."""
    sb, n = cfg.step_back, len(rows)
    k0 = rows.row_dec.to_numpy()
    team = rows.team_id.to_numpy()
    P, bxy, fr, per, half = M["P"], M["bxy"], M["fr"], M["per"], M["half"]
    sl = take(np.isfinite(P[k0][..., 0]) & (M["team_of"][None, :] == team[:, None]), (cfg.frames.nodes - 1) // 2)
    sg = np.array([attack_sign(M, a, p) for a, p in zip(team, rows.period)])
    back = np.arange(sb.max_rows + 2)
    Kx = k0[:, None] - back[None, :]
    Kc = np.clip(Kx, 0, None)
    there = (Kx >= 0) & (fr[Kc] == fr[k0][:, None] - step(cfg) * back[None, :]) & (per[Kc] == per[k0][:, None])

    def place(xy):
        out = np.stack([half - xy[..., 0] * sg[:, None], xy[..., 1] * sg[:, None]], -1)
        out[~there] = np.nan
        return out.astype(np.float32)
    ball = place(bxy[Kc])                                                    # [n, rows, 2]
    mates = np.take_along_axis(P[Kc[:, 0]], np.clip(sl, 0, None)[:, :, None], 1)
    mates[sl < 0] = np.nan
    m0 = np.stack([half - mates[..., 0] * sg[:, None], mates[..., 1] * sg[:, None]], -1).astype(np.float32)
    dist = np.where(np.isfinite(m0[..., 0]), np.hypot(m0[..., 0] - ball[:, :1, 0], m0[..., 1] - ball[:, :1, 1]), np.inf)
    own = (sl >= 0) & (M["pids"][np.clip(sl, 0, None)] == rows.player_id.to_numpy()[:, None])
    onb = np.where(own.any(1), own.argmax(1), dist.argmin(1))
    col = sl[np.arange(n), onb]
    q = P[Kc, np.clip(col, 0, None)[:, None]]
    q[col < 0] = np.nan
    passer = place(q)
    g = np.hypot(ball[..., 0] - passer[..., 0], ball[..., 1] - passer[..., 1]).astype(np.float64)
    rate = (g[:, :-1] - g[:, 1:]) / cfg.frames.dt
    leave = np.isfinite(rate) & (rate > sb.leave_speed_ms)
    s = np.zeros(n, np.int8)
    for r in range(sb.max_rows):
        s[(s == r) & leave[:, r]] = r + 1
    flagged = (s == sb.max_rows) & leave[:, sb.max_rows]
    pc = rows.kind.isin(["pass", ev_cfg.cross_kind]).to_numpy()
    s = np.where(pc, s, 0).astype(np.int8)
    out = rows[KEY].reset_index(drop=True)
    out["onb"], out["frame_shift"], out["left_early"] = onb.astype(np.int8), s, pc & flagged
    out["gap_passer_new"] = g[np.arange(n), s]
    return out


def table(D, M_):
    """The frame table: one row per decision (D: population.identity) with its measures (M_: measures of the candidates)."""
    T = D[ATTEMPT_KEY + KEY + ["kind"]].merge(M_, on=KEY, how="left", validate="one_to_one")
    if T.frame_shift.isna().any():
        raise ValueError("a decision has no frame measures")
    return T
