"""Control frames: does the model's reading hold away from the decisions (Section 3.4)?

A control frame is a 5 Hz frame of an attack against a set low block, while the block is still low, on which an attacker has
the ball under control between receiving it and releasing it. match_frames() finds them from the match's tracking and its
event feed:
  - the event clock is put on the tracking clock, per period: the decisions' own link between an event and its strike gives a
    base offset, refined by the decision-takers' own passes, carries, shots and dribbles within clock_window_s of it;
  - a holding interval is a run of one player's consecutive on-ball events; it ends at his first pass or shot (timed at his
    own decision's strike when one is within release_snap_s) or at the next event of another player;
  - a frame is a control frame when it lies in a holding interval, is not a decision's strike frame, and its holder is the
    attacking outfield player nearest the ball, within radius_m of it and nearer than any opponent, with the ball at
    ball_height_m or lower and moving with him (relative speed under rel_speed_ms);
  - control frames that follow each other on the tape inside one holding interval form a spell, scored on a 0.4 s grid from
    its first frame.
Labels at a control frame, by the decisions' own rules: the ball lost within 5 s (the attack is lost within the horizon and
no shot of ours follows) and a clean break within 5 s on the tape (an attacker on the ball and nearer than any opponent, the
ball low, in the box or beyond the block's line). The graph reads each control frame's window like a decision's (embed) and
the state heads give its values; the ball-only baseline reads the frame's own ball place and time since the block set
(ball_only). validate() compares the values' ranking and calibration on control frames with those on the decisions, and
with the ball-only baseline on the same frames.
"""
import warnings

import numpy as np
import pandas as pd

from lowblock import baselines, tracking
from lowblock.config import ANALYSIS, CONTROL, DEFAULT, GRAPH
from lowblock.pitch import in_box, zone_of

ON_BALL = {"Ball Receipt*", "Carry", "Pass", "Shot", "Dribble", "Miscontrol", "Dispossessed", "Ball Recovery", "Clearance", "Interception", "Block", "Goal Keeper",
           "Duel", "50/50", "Error", "Shield"}
RELEASE = {"Pass", "Shot"}
CLOCK_EVENTS = ("Pass", "Carry", "Shot", "Dribble")
EPS_S = 1e-6                                               # float tolerance on clock comparisons
P_CLIP = 1e-7                                              # probabilities kept inside [1e-7, 1 - 1e-7] before a logit
OUTCOMES = (("ball lost", "lost5", "p_turn", "ball_lost", "turnover", "p_turn", False),
            ("clean break", "brk5", "p_break", "ball_break", "brk", "p_break", True))


def read_events(path):
    """The match's event feed: index, period, ts (seconds from the start of the period), type_name, team_id, player_id."""
    E = pd.read_csv(path / "statsbomb" / "events.csv", usecols=["index", "period", "timestamp", "type_name", "team_id", "player_id"], low_memory=False)
    E["ts"] = pd.to_timedelta(E.timestamp).dt.total_seconds()
    return E


def event_clock(E, Q, cc=CONTROL):
    """{period: seconds to add to an event's time to put it on the tracking clock}. Base: the median gap between the
    decisions' strikes and their linked events (t0 minus the event's time); then, for each decision, the gap to the nearest
    pass, carry, shot or dribble of its own player; the median of the gaps within clock_window_s of the base, or the base
    itself with fewer than clock_min_pairs of them."""
    tsix = E.drop_duplicates("index").set_index("index").ts
    cand = E.dropna(subset=["player_id", "team_id"])
    cand = cand[cand.type_name.isin(CLOCK_EVENTS)]
    off = {}
    for p, q in Q.groupby("period"):
        dd = q.t0.to_numpy(float) - tsix.reindex(q.ev_index.to_numpy()).to_numpy(float)
        dd = dd[np.isfinite(dd)]
        base = float(np.median(dd)) if len(dd) else 0.0
        c = cand[cand.period == p]
        o = []
        for t_, pl in zip(q.t_dec.to_numpy(float), q.sbp.to_numpy()):
            x = c.ts.to_numpy(float)[c.player_id.to_numpy() == pl]
            if len(x):
                d = t_ - x[np.argmin(np.abs(x + base - t_))]
                if abs(d - base) <= cc.clock_window_s:
                    o.append(d)
        off[int(p)] = float(np.median(o)) if len(o) >= cc.clock_min_pairs else base
    return off


def holding_intervals(ev, Q, pids, cc=CONTROL):
    """ev: on-ball events on the tracking clock (period, t, index, player_id, team_id, type_name), in time order. One row per
    holding interval: period, team, player, col (his column in the tracking, -1 if not tracked), start, end, released."""
    out = []
    for p, e in ev.groupby("period"):
        rows = list(zip(e.t.to_numpy(float), e.player_id.to_numpy("int64"), e.team_id.to_numpy("int64"), e.type_name.to_numpy()))
        dp = Q[Q.period == p]
        i = 0
        while i < len(rows):
            start, pl, tm, _ = rows[i]
            j, rel = i, False
            while True:
                if rows[j][3] in RELEASE and rows[j][1] == pl:
                    end, rel, nxt = rows[j][0], True, j + 1
                    break
                if j + 1 < len(rows) and rows[j + 1][1] == pl:
                    j += 1
                    continue
                end, nxt = (rows[j + 1][0] if j + 1 < len(rows) else np.inf), j + 1
                break
            if rel:                                                       # timed at his own decision's strike
                c = dp[(dp.sbp == pl) & (np.abs(dp.t_dec - end) <= cc.release_snap_s)]
                if len(c):
                    end = float(c.t_dec.iloc[np.argmin(np.abs(c.t_dec.to_numpy() - end))])
            col = int(np.searchsorted(pids, pl))
            out.append((int(p), int(tm), int(pl), col if (col < len(pids) and pids[col] == pl) else -1, float(start), float(end), rel))
            i = nxt
    return pd.DataFrame(out, columns=["period", "team", "player", "col", "start", "end", "released"])


def _geometry(M, rows, team, sg):
    """Per frame: the nearest attacking outfield player to the ball (distance na, column cp), the nearest opponent (no), the
    ball's depth, lateral place and height, and the block's line (mean depth of its deepest outfield defenders)."""
    P, b, bz = M["P"][rows], M["bxy"][rows], M["bz"][rows]
    isA = M["team_of"] == team
    with np.errstate(invalid="ignore"), warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        dist = np.hypot(P[..., 0] - b[:, None, 0], P[..., 1] - b[:, None, 1])
        da = np.where((isA & ~M["gk_of"])[None, :] & np.isfinite(dist), dist, np.inf)
        do = np.where((~isA)[None, :] & np.isfinite(dist), dist, np.inf)
        dd = np.where(((~isA) & ~M["gk_of"])[None, :], M["half"] - P[..., 0] * sg, np.nan)
        line = np.nanmean(np.sort(dd, 1)[:, :GRAPH.line_defenders], 1)
    return {"na": da.min(1), "cp": da.argmin(1), "no": do.min(1), "bd": M["half"] - b[:, 0] * sg, "by": b[:, 1] * sg, "bz": bz, "line": line, "bfin": np.isfinite(b).all(1)}


def _relative_speed(M, rows, cols, cfg=DEFAULT):
    """|ball velocity - player velocity| at each frame (backward difference over one frame; forward if the frame before is not
    on the tape; NaN if neither)."""
    n, st = len(M["fr"]), tracking.step(cfg)
    out = np.full(len(rows), np.nan)
    for sgn in (-1, 1):
        nb = rows + sgn
        nbc = np.clip(nb, 0, n - 1)
        ok = (nb >= 0) & (nb < n) & (M["fr"][nbc] == M["fr"][rows] + sgn * st) & (M["per"][nbc] == M["per"][rows]) & np.isnan(out)
        vb = (M["bxy"][rows] - M["bxy"][nbc]) * (-sgn) / cfg.frames.dt
        vp = (M["P"][rows, cols] - M["P"][nbc, cols]) * (-sgn) / cfg.frames.dt
        r = np.hypot(vb[:, 0] - vp[:, 0], vb[:, 1] - vp[:, 1])
        out = np.where(ok & np.isfinite(r), r, out)
    return out


def break_at(M, rows, team, sg, cfg=DEFAULT, cc=CONTROL):
    """Whether each frame (rows [m] of M, attacking team (team [m]) with attacking sign sg [m]) is a clean break: an attacker
    within break_radius_m of the ball and nearer than any opponent, the ball at break_ball_height_m or lower, in the box or
    beyond the block's line (the mean depth of its line_defenders deepest outfield defenders)."""
    P, B, bz = M["P"][rows], M["bxy"][rows], M["bz"][rows]
    isA = M["team_of"][None, :] == np.asarray(team)[:, None]
    sg = np.asarray(sg, float)
    with np.errstate(invalid="ignore"), warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        dist = np.hypot(P[..., 0] - B[:, None, 0], P[..., 1] - B[:, None, 1])
        na, no = np.nanmin(np.where(isA, dist, np.inf), 1), np.nanmin(np.where(~isA, dist, np.inf), 1)
        dd = np.where(~isA & ~M["gk_of"][None, :], M["half"] - P[..., 0] * sg[:, None], np.nan)
        line = np.nanmean(np.sort(dd, 1)[:, :GRAPH.line_defenders], 1)
        bd, by = M["half"] - B[:, 0] * sg, B[:, 1] * sg
        return np.isfinite(bd) & (na <= cc.break_radius_m) & (na < no) & (bz <= cc.break_ball_height_m) & (in_box(bd, by, cfg) | (bd < line))


def tape_break(M, period, team, k, t_end, cfg=DEFAULT, cc=CONTROL):
    """A clean break (break_at) on any of the frames after frame k within the horizon (and the attack)."""
    nfr = int(round(cfg.outcomes.horizon_s / cfg.frames.dt))
    ks = k + 1 + np.arange(nfr)
    kk = np.clip(ks, 0, len(M["fr"]) - 1)
    there = (ks < len(M["fr"])) & (M["fr"][kk] == M["fr"][k] + tracking.step(cfg) * (1 + np.arange(nfr))) & (M["per"][kk] == period) & (M["tclk"][kk] <= t_end + cc.time_tol_s)
    hit = break_at(M, kk, np.full(nfr, team), np.full(nfr, tracking.attack_sign(M, team, period)), cfg, cc)
    return bool((hit & there).any())


def breaks_after(M, fw, team, per, cfg=DEFAULT, cc=CONTROL):
    """Clean breaks (break_at) on the frames after anchors (fw: tracking.forward of attacking teams team [n] in periods per
    [n]): [n, 101]; never at the anchor itself, off the tape or after the attack's end."""
    sg = np.array([tracking.attack_sign(M, a, p) for a, p in zip(team, per)])
    hit = np.zeros(fw["rows"].shape, bool)
    for f in range(1, hit.shape[1]):
        hit[:, f] = break_at(M, fw["rows"][:, f], team, sg, cfg, cc) & fw["there"][:, f] & fw["inposs"][:, f]
    return hit


def labels(M, F, shots, cfg=DEFAULT, cc=CONTROL):
    """Ball lost within the horizon and clean break within the horizon at each frame of F (row, period, team_id, tau, t_end,
    lost_att); shots: {(period, team): sorted shot times on the tracking clock}."""
    lost, brk = np.zeros(len(F), bool), np.zeros(len(F), bool)
    for i, (k, p, A, ta, te, la) in enumerate(zip(F.row, F.period, F.team_id, F.tau, F.t_end, F.lost_att)):
        sh = shots.get((int(p), int(A)), np.empty(0))
        shot = bool(((sh >= ta - cc.shot_lead_s) & (sh <= te + cfg.outcomes.possession_tail_s)).any())
        lost[i] = bool(la) and (te - ta <= cfg.outcomes.horizon_s) and not shot
        brk[i] = tape_break(M, int(p), int(A), int(k), float(te), cfg, cc)
    return lost, brk


def match_frames(path, Q, P, shots, mid, cfg=DEFAULT, cc=CONTROL):
    """The control frames of one match and their windows.

    Q: the match's decisions (period, team_id, t_dec, sbp the taker's provider id, t0 his event on the tracking clock,
    ev_index the event's index in the feed), with a default index; P: its attacks (period, team_id, possession, t_set, t_end,
    lost_att, t_ctx) in table order; shots: {(period, team): shot times}; mid: the match id (spell keys). Returns (frames,
    windows): one row per scored frame (period, team_id, possession, skey, row, tau, bd, by, since_set, already,
    time_to_release_s, ended_by_release, t_ctx, lost5, brk5), and the graph's windows at those frames (N, BZ, gk, kin, vctx).
    """
    M = tracking.read_match(path, cfg)
    pids, st = M["pids"], tracking.step(cfg)
    E = read_events(path)
    off = event_clock(E, Q, cc)
    E = E.dropna(subset=["player_id", "team_id"])
    E["t"] = E.ts + E.period.map(off).fillna(0.0)
    HI = holding_intervals(E[E.type_name.isin(ON_BALL)].sort_values(["period", "t", "index"]), Q, pids, cc)
    kd = np.full(len(Q), -1)
    for p, ix in Q.groupby("period").indices.items():
        kd[ix] = tracking.frames_at(M, int(p), Q.t_dec.to_numpy(float)[ix])
    assert (kd >= 0).all(), "a decision's strike is not on the tape"
    dec_rows = set(kd.tolist())
    out = []
    for pz in P.itertuples():
        p, A = int(pz.period), int(pz.team_id)
        sg = tracking.attack_sign(M, A, p)
        rows = M["pidx"].get(p, np.empty(0, int))
        rk = rows[(M["tclk"][rows] >= pz.t_set - EPS_S) & (M["tclk"][rows] <= pz.t_end + cc.time_tol_s)]
        if not len(rk):
            continue
        g = _geometry(M, rk, A, sg)
        low = g["line"] <= cfg.low_block.deep3_max_m
        tt = M["tclk"][rk]
        hi = HI[(HI.period == p) & (HI.team == A) & (HI.end > pz.t_set) & (HI.start < pz.t_end + cc.time_tol_s)]
        owner = np.full(len(rk), -1)
        for h_i, h in enumerate(hi.itertuples()):
            owner[(tt >= h.start - EPS_S) & (tt < h.end - EPS_S) & (owner < 0)] = h_i
        isdec = np.array([r_ in dec_rows for r_ in rk])
        colP = np.where(owner >= 0, hi.col.to_numpy()[np.clip(owner, 0, None)] if len(hi) else -1, -1)
        rv = _relative_speed(M, rk, np.where(colP >= 0, colP, g["cp"]), cfg)
        with np.errstate(invalid="ignore"):
            near = g["bfin"] & (g["na"] <= cc.radius_m)
            okc = near & (g["na"] < g["no"]) & (g["cp"] == colP) & (g["bz"] <= cc.ball_height_m) & (rv <= cc.rel_speed_ms)
        idx = np.where(low & (owner >= 0) & ~isdec & okc & (colP >= 0))[0]
        if not len(idx):
            continue
        sid = np.cumsum(np.r_[True, (np.diff(M["fr"][rk[idx]]) != st) | (np.diff(owner[idx]) != 0)]) - 1
        for sp in np.unique(sid):
            ii = idx[sid == sp]
            h = hi.iloc[owner[ii[0]]]
            for k in ii[::cc.grid_frames]:
                out.append({"period": p, "team_id": A, "possession": int(pz.possession), "skey": f"{mid}|{p}_{A}_{int(pz.possession)}_{sp}", "row": int(rk[k]), "tau": float(tt[k]),
                            "bd": float(g["bd"][k]), "by": float(g["by"][k]), "since_set": float(tt[k] - pz.t_set),
                            "already": bool(in_box(g["bd"][k], g["by"][k], cfg) or g["bd"][k] < g["line"][k]), "time_to_release_s": float(h.end - tt[k]) if np.isfinite(h.end) else np.nan,
                            "ended_by_release": bool(h.released), "t_end": float(pz.t_end), "lost_att": bool(pz.lost_att), "t_ctx": float(pz.t_ctx)})
    F = pd.DataFrame(out, columns=["period", "team_id", "possession", "skey", "row", "tau", "bd", "by", "since_set", "already", "time_to_release_s",
                                   "ended_by_release", "t_end", "lost_att", "t_ctx"])
    F["lost5"], F["brk5"] = labels(M, F, shots, cfg, cc)
    w = tracking.windows(M, F.row.to_numpy("int64"), F.team_id.to_numpy("int64"), F.period.to_numpy(), cfg)
    tauF = w["tau0"][:, None] - np.arange(cfg.frames.window)[None, :] * cfg.frames.dt
    vctx = (np.cumprod(w["live"], 1) > 0) & (tauF >= F.t_ctx.to_numpy(float)[:, None] - cc.time_tol_s)
    return F.drop(columns=["t_end", "lost_att"]), {"N": w["N"], "BZ": w["BZ"], "gk": w["gk"], "kin": w["kin"], "vctx": vctx}


def ball_only(models, F):
    """The ball-only baseline at frames F (bd, by, since_set): {outcome: P} from one fold's models (baselines.fit_fold) on the
    frame's own ball depth, lateral place, |lateral|, zone and time since the block set."""
    bd, by = F.bd.to_numpy(float), F.by.to_numpy(float)
    X = pd.DataFrame({"bd": bd, "by": by, "absy": np.abs(by), "zone": zone_of(bd, by).astype(np.int64), "since_set": F.since_set.to_numpy(float)})[baselines.BALL]
    return {o: baselines.score(m, t, X) for o, (m, t) in models.items()}


# ------------------------------------------------------------------ validation (whole matches resampled within season)
def wauc(y, s, w=None):
    """AUC with weights (ties count half)."""
    y, s = np.asarray(y, float), np.asarray(s, float)
    w = np.ones(len(y)) if w is None else np.asarray(w, float)
    u, inv = np.unique(s, return_inverse=True)
    pos, neg = np.bincount(inv, w * y, len(u)), np.bincount(inv, w * (1 - y), len(u))
    P, N = pos.sum(), neg.sum()
    return float((pos * (np.cumsum(neg) - neg + 0.5 * neg)).sum() / (P * N)) if P > 0 and N > 0 else np.nan


def auc_boot(y, s, mc, W):
    """The AUC and the AUC in each resample (match weights W[:, mc])."""
    y = np.asarray(y, float)
    u, inv = np.unique(np.asarray(s, float), return_inverse=True)
    out = np.empty(len(W))
    for b in range(len(W)):
        w = W[b, mc]
        pos, neg = np.bincount(inv, w * y, len(u)), np.bincount(inv, w * (1 - y), len(u))
        P, N = pos.sum(), neg.sum()
        out[b] = (pos * (np.cumsum(neg) - neg + 0.5 * neg)).sum() / (P * N) if P > 0 and N > 0 else np.nan
    return wauc(y, s), out


def ece_boot(y, p, mc, W, nb=ANALYSIS.ece_bins):
    """Calibration error over nb equal-count bins of the prediction, and in each resample (the bins stay the full sample's)."""
    y, p = np.asarray(y, float), np.asarray(p, float)
    q = np.quantile(p, np.linspace(0, 1, nb + 1))
    b = np.clip(np.searchsorted(q, p, side="right") - 1, 0, nb - 1)
    pt = float(np.abs(np.bincount(b, p, nb) - np.bincount(b, y, nb)).sum() / len(p))
    out = np.empty(len(W))
    for k in range(len(W)):
        w = W[k, mc]
        out[k] = np.abs(np.bincount(b, w * p, nb) - np.bincount(b, w * y, nb)).sum() / w.sum()
    return pt, out


def slope(y, p, cc=CONTROL):
    """Calibration slope: logistic regression of the label on the logit of the prediction, with an intercept (Newton steps)."""
    z = np.log(np.clip(p, P_CLIP, 1 - P_CLIP) / (1 - np.clip(p, P_CLIP, 1 - P_CLIP)))
    X = np.c_[np.ones(len(z)), z]
    b = np.zeros(2)
    for _ in range(cc.slope_max_iter):
        m = 1 / (1 + np.exp(-X @ b))
        step = np.linalg.solve(X.T @ (X * (m * (1 - m))[:, None]), X.T @ (y - m))
        b += step
        if np.abs(step).max() < cc.slope_tol:
            break
    return float(b[1])


def iv(pt, bs, nd=4):
    """[point, 2.5th, 97.5th percentile of the resamples], rounded."""
    lo, hi = np.nanpercentile(bs, [2.5, 97.5])
    return [round(float(pt), nd), round(float(lo), nd), round(float(hi), nd)]


def ttr_labels(cc=CONTROL):
    b = cc.ttr_bins
    return [f"under {b[1]:g} s"] + [f"{lo:g} to {hi:g} s" for lo, hi in zip(b[1:-2], b[2:-1])] + [f"over {b[-2]:g} s"]


def validate(C, D, um, W, cc=CONTROL):
    """C: the control frames (lost5, brk5, already, p_turn, p_break, ball_lost, ball_break, time_to_release_s,
    ended_by_release, sb_match_id); D: the decisions (turnover, brk, filtered, p_turn, p_break, sb_match_id); um: the sorted
    match ids that W's columns stand for; W [resamples, matches]. The clean break is read on FILTERED frames (no break already
    on) and decisions. Returns (control v decision table, time-to-release table)."""
    mc_of = lambda df: np.searchsorted(um, df.sb_match_id.to_numpy())      # noqa: E731
    f = D.filtered.to_numpy(bool)
    m_, e_ = cc.auc_margin, cc.ece_bar
    rows, ttr_rows = [], []
    labs = ttr_labels(cc)
    for oc, y_c, p_c, b_c, y_d, p_d, filt in OUTCOMES:
        c = C[~C.already.to_numpy(bool)] if filt else C
        d = D[f] if filt else D
        yc, pc, bc, mcc = c[y_c].to_numpy(float), c[p_c].to_numpy(float), c[b_c].to_numpy(float), mc_of(c)
        yd, pdv, mcd = d[y_d].to_numpy(float), d[p_d].to_numpy(float), mc_of(d)
        ac, acb = auc_boot(yc, pc, mcc, W)
        ad, adb = auc_boot(yd, pdv, mcd, W)
        ab, abb = auc_boot(yc, bc, mcc, W)
        ec, ecb = ece_boot(yc, pc, mcc, W)
        ed, edb = ece_boot(yd, pdv, mcd, W)
        a_ok, b_ok, c_ok = ac >= ad - m_, ec <= e_, (ac - ab) > 0 and np.nanpercentile(acb - abb, 2.5) > 0
        v = "VALID" if (a_ok and b_ok and c_ok) else ("RANKS ONLY (levels off on control frames)" if (a_ok and not b_ok) else
                                                      ("NOT VALID (players add nothing over the ball's position on these frames)" if (a_ok and b_ok) else "NOT VALID"))
        rows.append({"outcome": oc, "control frames": int(len(c)), "control rate %": round(100 * float(yc.mean()), 2), "decision frames": int(len(d)),
                     "decision rate %": round(100 * float(yd.mean()), 2),
                     "AUC control": iv(ac, acb), "AUC decision": iv(ad, adb), "AUC control minus decision": iv(ac - ad, acb - adb), "ECE control": iv(ec, ecb), "ECE decision": iv(ed, edb),
                     "slope control": round(slope(yc, pc, cc), 3), "slope decision": round(slope(yd, pdv, cc), 3), "mean predicted control %": round(100 * float(pc.mean()), 2),
                     "mean predicted decision %": round(100 * float(pdv.mean()), 2), "ball-only AUC control": iv(ab, abb), "graph minus ball-only AUC control": iv(ac - ab, acb - abb),
                     f"(a') AUC control >= AUC decision - {m_:g}": bool(a_ok), f"(b') ECE control <= {e_:g}": bool(b_ok),
                     "(c) graph above ball-only on control frames, interval excluding 0": bool(c_ok), "verdict": v})
        c = c[c.time_to_release_s.notna()]
        bins = pd.cut(c.time_to_release_s, list(cc.ttr_bins), labels=labs, right=False)
        for lab in labs:
            x = c[bins == lab]
            yc, pc, bc, mcc = x[y_c].to_numpy(float), x[p_c].to_numpy(float), x[b_c].to_numpy(float), mc_of(x)
            ac, acb = auc_boot(yc, pc, mcc, W)
            ab, abb = auc_boot(yc, bc, mcc, W)
            ec, ecb = ece_boot(yc, pc, mcc, W)
            gb_ok = (ac - ab) > 0 and np.nanpercentile(acb - abb, 2.5) > 0
            ttr_rows.append({"outcome": oc, "time to release": lab, "frames": int(len(x)), "share of frames %": round(100 * len(x) / len(c), 1),
                             "frames timed to an ending event other than his release": int((~x.ended_by_release.to_numpy(bool)).sum()), "rate %": round(100 * float(yc.mean()), 2),
                             "AUC": iv(ac, acb), "ECE": iv(ec, ecb), "ball-only AUC": iv(ab, abb), "graph minus ball-only AUC": iv(ac - ab, acb - abb),
                             "graph above ball-only (interval excluding 0)": bool(gb_ok), f"ECE {e_:g} or less": bool(ec <= e_), "BIN PASSES": bool(gb_ok and ec <= e_)})
    return pd.DataFrame(rows), pd.DataFrame(ttr_rows)
