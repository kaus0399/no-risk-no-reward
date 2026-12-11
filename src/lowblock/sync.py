"""Event clock to tracking clock, per match period (config.sync).

The event provider times every event from the start of its period on its own clock; the tracking clock
(lowblock.tracking.period_clock) differs from it by a roughly constant amount per period. Per period the offset o
(tracking time = event time + o) is the one that best lines up where passes start with the tracked ball:
  - every o from search_s[0] to search_s[1] in steps of step_s is tried;
  - each pass with a start location is matched to the live ball frame of the 25 Hz feed nearest in time to its event time
    + o, in the same period; the start location is put in metres by the passing team's attacking direction;
  - the offset with the smallest median pass-to-ball distance wins (the first tried, i.e. the smallest offset, on a tie),
    rounded to 0.01 s.
A period with fewer than min_live_frames live ball frames gets no offset: its events keep their own clock (offset 0,
lowblock.events.on_clock).
"""
import numpy as np

from lowblock.config import DEFAULT, TYPING
from lowblock.tracking import period_clock


def to_metres(x, y, length, width, attacks_positive, grid=TYPING.grid):
    """Event coordinates (grid length x width, the acting team attacking +x) -> tracking metres from the centre spot."""
    gx, gy = grid
    X = np.asarray(x, float) / gx * length - length / 2
    Y = width / 2 - np.asarray(y, float) / gy * width
    return (X, Y) if attacks_positive else (-X, -Y)


def offsets(M, ball, events, width, cfg=DEFAULT):
    """({period: offset in s}, {period: median pass-to-ball distance in m}).
    M: lowblock.tracking.read_match (home team, attacking direction per period, half length); ball: the 25 Hz ball rows
    (period, game_clock, live, x, y; lowblock.low_block.read_feed); events: lowblock.events.read_events (event clock t)."""
    length = 2 * M["half"]
    b = ball.copy()
    b["t"] = period_clock(b)
    b = b[b.live].sort_values("t")
    passes = events[(events.type_name == "Pass") & events.location_x.notna()]
    trial = np.arange(cfg.sync.search_s[0], cfg.sync.search_s[1] + 1e-9, cfg.sync.step_s)
    off, dist = {}, {}
    for period, p in passes.groupby("period"):
        bp = b[b.period == period]
        if len(bp) < cfg.sync.min_live_frames:
            continue
        is_home = (p.team_id == M["home"]).to_numpy()
        ex, ey = np.empty(len(p)), np.empty(len(p))
        for flag in (True, False):
            m = is_home == flag
            ex[m], ey[m] = to_metres(p.location_x[m], p.location_y[m], length, width, M["dirp"][int(period)] == flag)
        t, bx, by, te = bp.t.to_numpy(), bp.x.to_numpy(), bp.y.to_numpy(), p.t.to_numpy()
        best = None
        for o in trial:
            q = te + o
            i = np.clip(np.searchsorted(t, q), 1, len(t) - 1)
            i = np.where(np.abs(t[i - 1] - q) < np.abs(t[i] - q), i - 1, i)
            d = np.median(np.hypot(bx[i] - ex, by[i] - ey))
            if best is None or d < best[1]:
                best = (o, d)
        off[int(period)], dist[int(period)] = round(best[0], 2), round(best[1], 2)
    return off, dist
