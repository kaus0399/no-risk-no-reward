"""Off-ball runs named 'drop': a pass to a player making one is typed to_drop (lowblock.options).

Per attack, the frames read run from the set (back to pre_s earlier while the attacking team has the ball: the look-back stops
at a feed gap over pre_gap_frames provider frames or after pre_miss_frames frames in a row without it, and starts at its
first frame with it) to the frame nearest the start of the attack's last whole second + 1 s (t_set + ceil(t_end - t_set)),
same period; attacks with fewer than min_frames frames have no runs. Positions are in the attacking team's frame. Teams and
goalkeepers are the tracking reader's (lowblock.tracking.read_match), and so is the team in possession per frame (the
tracking feed's flag).
Per frame: the deepest three = mean depth of the three deepest outfield defenders; the midfield line = lowblock.options.lines
of the outfield defenders nearer the goal centre than the ball; the man on the ball = the nearest attacker (goalkeepers
count) within carrier_m. Speeds: central differences over 0.4 s (one-sided 0.2 s at the ends).
A run of an attacking outfield player: frames at speed_ms[0] or faster in a row, with fast_frames of them at speed_ms[1] or
faster, min_move_m or more between its first and last place, within on_ball_m of the ball in at most on_ball_share of its
frames. Its names, each at the first frame its rule holds (the frames since the run's start):
  near_post / far_post: within post_depth_m of the goal line and post_lateral_m to the ball's side / the other side (the
    ball's side at each frame), not so at the run's start, the ball outside six_half_width_m of the axis;
  overlap / underlap: with another player on the ball at that frame, the runner was more than lap_m[0] behind him at an
    earlier frame, is now level with or ahead of him, has gained lap_m[1] since his start and is within lap_m[2] of him
    laterally; overlap: on his side and wider than him by lap_m[0] and than the box; underlap: inside him by lap_m[0] with
    the man on the ball wider than the box;
  in_behind: starts more than behind_m[0] in front of the deepest three, gains behind_m[1], and is within behind_m[0] of them;
  drop: starts within drop_m[0] in front of the midfield line and not more than drop_m[0] behind the deepest three, has
    dropped drop_m[1] towards his own goal, closed drop_m[2] on the ball, with a man on the ball other than him, running
    within drop_angle_deg of the direction to the ball.
A run's name is the first it holds in DropRuns.names; drop runs are returned with their first and last frame's clock
(abs_s, abs_e, as the set time + seconds since the set).
"""
import numpy as np
import pandas as pd

from lowblock import tracking
from lowblock.config import DEFAULT, DROP_RUNS
from lowblock.options import lines


def _first(m):
    w = np.flatnonzero(m)
    return int(w[0]) if len(w) else -1


def _runs_of(sp, dr=DROP_RUNS):
    """(start, end) frame indices of the runs on one player's speed series (NaN = absent)."""
    ok = np.nan_to_num(sp, nan=0.0) >= dr.speed_ms[0]
    d = np.diff(np.r_[0, ok.astype(np.int8), 0])
    return [(s, e) for s, e in zip(np.where(d == 1)[0], np.where(d == -1)[0] - 1)
            if (np.nan_to_num(sp[s:e + 1]) >= dr.speed_ms[1]).sum() >= dr.fast_frames]


def drop_runs(M, attacks, cfg=DEFAULT, dr=DROP_RUNS):
    """The match's runs named drop: sb_match_id, team_id, period, possession, slot (player column), abs_s, abs_e.
    attacks: the match's attacks (sb_match_id, team_id, opp_id, period, possession, t_set, t_end)."""
    half, fr, per, tclk, bxy, P = M["half"], M["fr"], M["per"], M["tclk"], M["bxy"], M["P"]
    team_of, gk_of, poss = M["team_of"], M["gk_of"], M["poss"]
    box_w = cfg.outcomes.box_half_width_m
    out = []
    for a in attacks.itertuples(index=False):
        A, B, p = int(a.team_id), int(a.opp_id), int(a.period)
        n_steps = np.ceil(a.t_end - a.t_set)
        if n_steps < 1:
            continue
        t_last = a.t_set + (n_steps - 1)
        f_set, f_last = (int(tracking.frames_at(M, p, [t])[0]) for t in (a.t_set, t_last + 1.0))
        if f_set < 0 or f_last < f_set:
            continue
        lo = int(tracking.frames_at(M, p, [a.t_set - dr.pre_s])[0])
        f_lo, miss = f_set, 0
        for g in range(f_set - 1, lo - 1, -1):
            if per[g] != p or fr[g + 1] - fr[g] > dr.pre_gap_frames:
                break
            miss = miss + 1 if poss[g] != A else 0
            if miss >= dr.pre_miss_frames:
                break
            f_lo = g
        while f_lo < f_set and poss[f_lo] != A:
            f_lo += 1
        ix = np.arange(f_lo, f_last + 1)
        ix = ix[per[ix] == p]
        nf = len(ix)
        if nf < dr.min_frames:
            continue
        sg = tracking.attack_sign(M, A, p)
        D, Y = half - P[ix, :, 0] * sg, P[ix, :, 1] * sg
        bD, bY = half - bxy[ix, 0] * sg, bxy[ix, 1] * sg
        tt = tclk[ix] - a.t_set
        aslots = np.where(team_of == A)[0]
        aout = np.where((team_of == A) & ~gk_of)[0]
        dout = np.where((team_of == B) & ~gk_of)[0]
        dD = D[:, dout]
        with np.errstate(all="ignore"):
            deep3 = np.nanmean(np.sort(np.where(np.isnan(dD), np.inf, dD), 1)[:, :3], 1)
        deep3[~np.isfinite(deep3)] = np.nan
        mm = np.full(nf, np.nan)
        gsm = np.hypot(dD, Y[:, dout]) < np.hypot(bD, bY)[:, None]
        for j in range(nf):
            if np.isnan(bD[j]):
                continue
            ln = lines(dD[j][gsm[j] & ~np.isnan(dD[j])])
            if ln is not None:
                mm[j] = ln[1]
        da = np.hypot(D[:, aslots] - bD[:, None], Y[:, aslots] - bY[:, None])
        da_f = np.where(np.isnan(da), np.inf, da)
        c_i = np.argmin(da_f, 1)
        c_slot = np.where(da_f[np.arange(nf), c_i] <= dr.carrier_m, aslots[c_i], -1)
        Da, Ya = D[:, aout], Y[:, aout]
        vD, vY = np.full_like(Da, np.nan), np.full_like(Ya, np.nan)
        dt = cfg.frames.dt
        if nf >= 3:
            vD[1:-1], vY[1:-1] = (Da[2:] - Da[:-2]) / (2 * dt), (Ya[2:] - Ya[:-2]) / (2 * dt)
        vD[0], vY[0] = (Da[1] - Da[0]) / dt, (Ya[1] - Ya[0]) / dt
        vD[-1], vY[-1] = (Da[-1] - Da[-2]) / dt, (Ya[-1] - Ya[-2]) / dt
        SP = np.hypot(vD, vY)
        sgnb = np.sign(np.where(np.isnan(bY), 0.0, bY))
        sgnb[sgnb == 0] = 1.0
        for pi_, slot in enumerate(aout):
            for s, e in _runs_of(SP[:, pi_], dr):
                Dr, Yr = Da[s:e + 1, pi_], Ya[s:e + 1, pi_]
                if np.hypot(Dr[-1] - Dr[0], Yr[-1] - Yr[0]) < dr.min_move_m:
                    continue
                dball = np.hypot(Dr - bD[s:e + 1], Yr - bY[s:e + 1])
                if np.nanmean(np.nan_to_num(dball, nan=99.0) <= dr.on_ball_m) > dr.on_ball_share:
                    continue
                q = _names(Dr, Yr, dball, D[s:e + 1], Y[s:e + 1], deep3[s:e + 1], mm[s:e + 1], bD[s:e + 1], bY[s:e + 1], sgnb[s:e + 1],
                           c_slot[s:e + 1], slot, vD[s:e + 1, pi_], vY[s:e + 1, pi_], box_w, dr)
                if next((nm for nm in dr.names if q[nm] >= 0), None) == "drop":
                    out.append({"sb_match_id": int(a.sb_match_id), "team_id": A, "period": p, "possession": int(a.possession), "slot": int(slot),
                                "abs_s": a.t_set + float(tt[s]), "abs_e": a.t_set + float(tt[e])})
    return pd.DataFrame(out, columns=["sb_match_id", "team_id", "period", "possession", "slot", "abs_s", "abs_e"])


def _names(Dr, Yr, dball, D, Y, dl, mmr, bDr, bYr, sb, cs, slot, vDr, vYr, box_w, dr=DROP_RUNS):
    """First frame of the run at which each named rule holds (-1 = never)."""
    L = len(Dr)
    q = {}
    with np.errstate(invalid="ignore"):
        q["in_behind"] = _first((Dr[0] > dl[0] + dr.behind_m[0]) & (Dr[0] - Dr >= dr.behind_m[1]) & (Dr <= dl + dr.behind_m[0]))
        ov, un = np.zeros(L, bool), np.zeros(L, bool)
        for c in np.unique(cs[(cs >= 0) & (cs != slot)]):
            Dc, Yc = D[:, c], Y[:, c]
            was = np.maximum.accumulate(np.nan_to_num(Dr > Dc + dr.lap_m[0]).astype(bool))
            was = np.r_[False, was[:-1]]
            base = (cs == c) & was & (Dr <= Dc) & (Dr[0] - Dr >= dr.lap_m[1]) & (np.abs(Yr - Yc) <= dr.lap_m[2])
            ov |= base & (np.sign(Yr) == np.sign(Yc)) & (np.abs(Yr) > np.abs(Yc) + dr.lap_m[0]) & (np.abs(Yr) > box_w)
            un |= base & (np.abs(Yr) < np.abs(Yc) - dr.lap_m[0]) & (np.abs(Yc) > box_w)
        q["overlap"], q["underlap"] = _first(ov), _first(un)
        tb = np.c_[bDr - Dr, bYr - Yr]
        cosang = (vDr * tb[:, 0] + vYr * tb[:, 1]) / (np.hypot(vDr, vYr) * np.hypot(tb[:, 0], tb[:, 1]) + 1e-9)
        q["drop"] = _first((Dr[0] <= mmr[0] + dr.drop_m[0]) & (Dr[0] >= dl[0] - dr.drop_m[0]) & (Dr - Dr[0] >= dr.drop_m[1])
                           & (dball[0] - dball >= dr.drop_m[2]) & (cs >= 0) & (cs != slot) & (cosang >= np.cos(np.radians(dr.drop_angle_deg))))
        y0, y1 = dr.post_lateral_m
        zone, zone0 = Dr <= dr.post_depth_m, Dr[0] <= dr.post_depth_m
        near = zone & (Yr * sb >= y0) & (Yr * sb <= y1)
        far = zone & (Yr * sb <= -y0) & (Yr * sb >= -y1)
        near0 = zone0 & (Yr[0] * sb >= y0) & (Yr[0] * sb <= y1)
        far0 = zone0 & (Yr[0] * sb <= -y0) & (Yr[0] * sb >= -y1)
        bw = np.abs(bYr) > dr.six_half_width_m
        q["near_post"], q["far_post"] = _first(near & ~near0 & bw), _first(far & ~far0 & bw)
    return q
