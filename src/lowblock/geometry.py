"""The block at the strike frame (compact: Appendix A.1; its shape: Appendix A.6) and two mechanism flags of the coached
patterns (Appendix A.4), read from the graph's windows
(lowblock.tracking.windows at the strike frame: positions in single precision, slots as at the strike, goalkeepers flagged).

Block (block_shape; BlockShape): block players are the defending outfield players on the tape strictly deeper than the ball
(nearer their goal); the back line is the block players within band_m of the deepest defending outfield player's depth.
  seam0     the largest lateral gap between adjacent back-line players (two or more);
  lag0      |ball lateral - the back line's mean lateral| (one or more);
  spacing0  the midfield line's mean depth - the back line's: the other block players, nearest their goal first, up to the
            first depth gap of gap_m or more (all of them when there is none); two or more others and one or more in the back
            line;
  height0   the highest block player's depth; length0 = height0 - the back line's mean depth;
  compact   height0 <= compact_height_m and length0 <= compact_length_m.
Mechanisms (mechanisms), over the frames of the window_s before the strike in the team's own possession (the windows' context
flag, which must hold at the strike):
  wide_overload  at the strike the ball is wider than the box's half width and the attackers within overload_m of it
                 (goalkeepers count) are at least the defenders within it, and at least two;
  lap_run        a team-mate not on the ball (the man on the ball: the attacker nearest it, within Graph.carrier_radius_m)
                 at run_kmh or faster and within run_lateral_m of the ball laterally for run_frames or more frames in a row,
                 within which he is first level with or behind the ball and later beyond it, deeper than at that earlier frame.
"""
import numpy as np

from lowblock.config import BLOCK_SHAPE, CONTROL, DEFAULT, GRAPH


def block_shape(dd, dy, bd, by, bs=BLOCK_SHAPE):
    """dd, dy [m, 11]: depth and lateral of the defending outfield players (NaN = goalkeeper or off the tape); bd, by [m]:
    the ball. Returns seam, spacing, lag, height, length [m] (NaN = missing)."""
    dd, dy, bd, by = np.asarray(dd, float), np.asarray(dy, float), np.asarray(bd, float), np.asarray(by, float)
    out = np.isfinite(dd) & np.isfinite(dy)
    with np.errstate(invalid="ignore"):
        block = out & (dd < bd[:, None])
        deepest = np.where(out, dd, np.inf).min(1)
        back = block & (dd <= deepest[:, None] + bs.band_m)
        n_block, n_back = block.sum(1), back.sum(1)
        ys = np.sort(np.where(back, dy, np.inf), 1)
        dif = np.where(np.isfinite(ys[:, 1:]), ys[:, 1:] - ys[:, :-1], -np.inf)
        seam = np.where(n_back >= 2, dif.max(1), np.nan)
        nb1 = np.maximum(n_back, 1)
        back_y = np.where(back, dy, 0.0).sum(1) / nb1
        back_d = np.where(n_back >= 1, np.where(back, dd, 0.0).sum(1) / nb1, np.nan)
        lag = np.where(n_back >= 1, np.abs(by - back_y), np.nan)
        rest = block & ~back
        n_rest = rest.sum(1)
        ds = np.sort(np.where(rest, dd, np.inf), 1)
        gd = np.where(np.isfinite(ds[:, 1:]), ds[:, 1:] - ds[:, :-1], -np.inf)
        gmax, gi = gd.max(1), gd.argmax(1)
        n_mid = np.where(gmax >= bs.gap_m, gi + 1, n_rest)
        take = np.arange(dd.shape[1])[None, :] < n_mid[:, None]
        mid_d = np.where(take & np.isfinite(ds), ds, 0.0).sum(1) / np.maximum(n_mid, 1)
        spacing = np.where((n_rest >= 2) & (n_back >= 1), mid_d - back_d, np.nan)
        height = np.where(n_block >= 1, np.where(block, dd, -np.inf).max(1), np.nan)
        length = height - back_d
    return seam, spacing, lag, height, length


def compact(height, length, bs=BLOCK_SHAPE):
    with np.errstate(invalid="ignore"):
        return np.isfinite(height) & np.isfinite(length) & (height <= bs.compact_height_m) & (length <= bs.compact_length_m)


def mechanisms(N, vctx, cfg=DEFAULT, bs=BLOCK_SHAPE):
    """wide_overload and lap_run from the windows' N [n, >= frames, 23, >= 4] (row 0 = the strike; depth, lateral and their
    velocities) and context flags vctx [n, >= frames]."""
    nf = int(round(bs.window_s / cfg.frames.dt))
    N, v = N[:, :nf + 1].astype(np.float64), vctx[:, :nf + 1]
    n = len(N)
    bd, by = N[:, :, 0, 0], N[:, :, 0, 1]
    ok = v & np.isfinite(by)
    assert ok[:, 0].all(), "the strike frame is not in possession"
    with np.errstate(invalid="ignore"):
        d0, y0 = N[:, 0, :, 0], N[:, 0, :, 1]
        dist0 = np.hypot(d0[:, 1:] - d0[:, :1], y0[:, 1:] - y0[:, :1])
        na, nd = (dist0[:, :11] <= bs.overload_m).sum(1), (dist0[:, 11:] <= bs.overload_m).sum(1)
        wide = (np.abs(y0[:, 0]) > cfg.outcomes.box_half_width_m) & (na >= nd) & (na >= 2)
        A = N[:, :, 1:12]
        ad, ay = A[..., 0], A[..., 1]
        db = np.hypot(ad - bd[..., None], ay - by[..., None])
        dbf = np.where(np.isfinite(db), db, np.inf)
        carrier = (dbf == dbf.min(-1, keepdims=True)) & (dbf <= GRAPH.carrier_radius_m)
        fast = ok[..., None] & np.isfinite(ad) & (np.hypot(A[..., 2], A[..., 3]) >= bs.run_kmh / 3.6) & (np.abs(ay - by[..., None]) <= bs.run_lateral_m) & ~carrier
        behind, beyond = fast & (ad >= bd[..., None]), fast & (ad < bd[..., None])
    length = np.zeros((n, 11), int)
    far = np.full((n, 11), -np.inf)
    crossed = np.zeros((n, 11), bool)
    lap = np.zeros((n, 11), bool)
    for f in range(nf, -1, -1):
        on = fast[:, f]
        length = np.where(on, length + 1, 0)
        far = np.where(on, far, -np.inf)
        crossed = crossed & on
        far = np.where(behind[:, f], np.maximum(far, ad[:, f]), far)
        with np.errstate(invalid="ignore"):
            crossed |= beyond[:, f] & (far > ad[:, f])
        lap |= crossed & (length >= bs.run_frames)
    return wide, lap.any(1)


def at_strike(W, vctx, cfg=DEFAULT):
    """The geometry columns of decisions from their windows W (lowblock.tracking.windows at the strike frame) and context
    flags vctx [n, 101]: seam0, spacing0, lag0, height0, length0, compact, wide_overload, lap_run."""
    N, gk = W["N"].astype(np.float64), W["gk"].astype(bool)
    dd = np.where(gk[:, 11:], np.nan, N[:, 0, 12:, 0])
    dy = np.where(gk[:, 11:], np.nan, N[:, 0, 12:, 1])
    seam, spacing, lag, height, length = block_shape(dd, dy, N[:, 0, 0, 0], N[:, 0, 0, 1])
    wide, lap = mechanisms(W["N"], vctx, cfg)
    return {"seam0": seam, "spacing0": spacing, "lag0": lag, "height0": height, "length0": length, "compact": compact(height, length),
            "wide_overload": wide, "lap_run": lap}


def context(W, tau0, t_ctx, cfg=DEFAULT):
    """The windows' context flags [n, 101]: the frame is on the tape and unbroken back from the strike, and not before the
    attack's own-possession start t_ctx (- Control.time_tol_s)."""
    tauF = tau0[:, None] - np.arange(W["live"].shape[1])[None, :] * cfg.frames.dt
    return (np.cumprod(W["live"], 1) > 0) & (tauF >= t_ctx[:, None] - CONTROL.time_tol_s)
