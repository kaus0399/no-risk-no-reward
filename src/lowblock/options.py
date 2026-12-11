"""What each decision is: the option it played, typed by an ordered rule list from the block at the action's start.

Inputs are the population's actions (lowblock.population.actions: every pass, carry, take-on, shot, miscontrol and
dispossession of the attacking team in an attack's possession, keyed by sb_match_id, period, ev_index; their times,
provider fields, ball and actor positions and the pass's tracked release are read, never recomputed) and the match tracking
(lowblock.tracking.read_match). d = metres from the goal line attacked, y = lateral metres, in the attacking team's frame.

Geometry per action (measure). Teams and goalkeepers are the tracking reader's (lowblock.tracking.read_match: a goalkeeper
is labelled Goalkeeper in more than half of his labelled frames, an unlabelled player takes his longest lineup stint's
position).
  - Lines at the start (has_lines, back_d, mid_d): the defending outfield players on the tape and nearer the goal centre
    than the ball; with 2 x Typing.min_line or more of them, sorted by depth, they split at the largest depth gap that leaves
    min_line players on each side, and back_d and mid_d are the two groups' mean depths. No lines without the ball.
  - Banks (back8s, mid8s at the start; back8r, mid8r and the lateral range ylo8r, yhi8r at the reception t_rec): the same
    split of the defending team's Typing.bank_players deepest outfield players on the tape.
  - A pass with a tracked release (the population's k_rel; none = blocked): the exit over Aim.window_s from it. Blocked if
    a frame is missing, the ball moves under Aim.blocked_move_m, or its two 0.2 s steps (each Typing.segment_min_m or more)
    turn more than Aim.blocked_turn_deg; else dir_ok, v0 = distance / window, u = direction, z04 = the ball's height at the
    window's end. The intended receiver (tgt_slot, its point int_d, int_y): team-mates other than the passer, each moved
    from his place at the release at his velocity over the window before it (missing = 0, capped at Aim.runner_vmax_ms),
    reached by a ball travelling at v0 at the first time in Aim.runner_tau_s, at least Aim.runner_min_dist_m out and within
    Aim.runner_cone_deg of u; the one nearest the line of u.
  - A carry: the carrier's displacement over its first second (Typing.carry_frames; the ball's if he is not on the tape),
    c1_dd, c1_dy, and the projected end start + Typing.carry_horizon_s x that displacement (proj_d, proj_y).

Patterns (attempts, classify; on the in-attack passes, carries, take-ons and shots). End A is the intended end (a pass's receiver
point, a carry's projection); end B is where the ball went (a completed pass's tracked end, a failed pass's provider end,
the carry's projection; |y| of a failed pass from the provider). With m = Aim.line_margin_m: the reference lines are the
lines at the start when the ball starts m or more in front of the midfield line, else the banks (backref, midref). The
first rule that holds, in order: shot_range (a shot outside the provider's box), shot_in_box, cut_back, cross_deep (a
lofted cross from more than the box's depth), cross_byline (lofted cross), low_cross, take_on, unclear (no end), combination
(a one-two or third man, decided on end A from the possession's completed passes before it), over_top / behind_ground (a
lofted / ground pass starting m in front of backref and ending m behind it), lofted_in / pocket / outside (a pass from in
front of the midfield line ending between midref - m and backref + m; pocket within the box's width, outside beyond it),
carry_in (ends m beyond the midfield line), carry_box (from between the banks to m behind the back bank or into the box),
lay_off (the actor received between the banks within Typing.set_s and the pass ends m in front of the midfield bank),
to_drop (the receiver is in a named drop run of the same period, lowblock.runs), near_line (aimed past the midfield
line), switch (Typing.switch_m across), keep. Typing.names gives a pattern its option
(config.OPTIONS); patterns without a name are no option. The between-the-lines history (prev_between, since_rec) reads every
action of the possession, also before the block set.

Labels of the decisions (lowblock.population.decisions). Each is an index into config.OPTIONS:
  - the typed option (column k): the option of the decision's pattern_B.
  - the cross-checked option (cross_relabel, column k_v2; needs the second event provider's events): a failed pass not
    tagged a cross whose own event at that provider is LOW_CROSS / HIGH_CROSS becomes a low / lofted cross. Its own event:
    per match half, the clock shift in ImpectCross.lags_s that pairs the most actions within pair_s (the earliest on ties),
    then the nearest PASS of the team within tolerance_s. Without those events it is the typed option.
  - the option after the aim rule (aim_labels, column k_aim_B): a failed pass whose cross-checked option is recycle, not a
    cross, not moved to a cross, with dir_ok, is labelled in behind when the rule list types it in behind with its aim end in
    place of end B. The aim end: the intended receiver's point if within the ball's reach (its stop or landing distance +
    Aim.runner_reach_m from the ball at the event), else the stop point b0 + u v0^2 / 2a (ground; a = deceleration: the
    median of 2 (v0 T - D) / T^2 over completed ground passes received Aim.decel_t_s after the event) or the first landing
    b0 + u v0 2 vz / g (provider height High Pass, vz = (z04 + g w^2 / 2) / w > 0, w = Aim.window_s); depth floored at 0.
    Every other decision keeps its cross-checked option.
  - the final option (carry_labels, column k_f3B): a stopped carry heading forward is typed again with its end at start +
    horizon_s x max(first-second speed, v_floor) along its first-second direction (depth floored at 0) and takes the option
    that end gives, when it gives one. A stopped carry heading forward: a carry decision lasting under Carries.short_s whose
    attack ends within StoppedCarries.after_s + frame_s of its end (the first frame after the strike past the attack's end +
    Control.time_tol_s), whose ball is lost (turnover), with c1_dd < 0. v_floor: the median first-second speed of the carry
    decisions typed carry that lasted floor_s or more. Every other decision keeps its option after the aim rule.
"""
import numpy as np
import pandas as pd

from lowblock import tracking
from lowblock.config import CONTROL, DEFAULT, IMPECT_CROSS, OPTIONS, STOPPED_CARRIES, TYPING

PATTERN_OPTION = {p: OPTIONS.index(o) for p, o in TYPING.names}
KEY = ["sb_match_id", "period", "ev_index"]
MEASURED = ["back_d", "mid_d", "back8s", "mid8s", "back8r", "mid8r", "ylo8r", "yhi8r", "tgt_slot", "int_d", "int_y", "v0", "u_d",
            "u_y", "z04", "blocked", "dir_ok", "c1_dd", "c1_dy", "proj_d", "proj_y"]
IN_BEHIND, RECYCLE, CARRY = OPTIONS.index("in behind"), OPTIONS.index("recycle"), OPTIONS.index("carry")


def option_index(pattern):
    """config.OPTIONS index of each pattern's option; -1 for a pattern without one."""
    return pd.Series(pattern).map(PATTERN_OPTION).fillna(-1).astype(int).to_numpy()


# ------------------------------------------------------------------ geometry per match
def lines(depth, cfg=TYPING):
    """Split players at the largest depth gap with at least min_line on each side: (back mean depth, midfield mean depth,
    back mask) or None with fewer than 2 x min_line."""
    n = len(depth)
    if n < 2 * cfg.min_line:
        return None
    o = np.argsort(depth)
    gaps = np.diff(depth[o])
    ks = np.arange(cfg.min_line - 1, n - cfg.min_line)
    k = ks[np.argmax(gaps[ks])]
    back = np.zeros(n, bool)
    back[o[:k + 1]] = True
    return float(depth[back].mean()), float(depth[~back].mean()), back


def _banks(Pk, dset, half, cfg=TYPING):
    """The banks of the defending set dset's deepest bank_players outfield players at one frame (Pk: places x the sign)."""
    q = dset[~np.isnan(Pk[dset, 0])]
    if len(q) < cfg.bank_players:
        return None
    q8 = q[np.argsort(half - Pk[q, 0])[:cfg.bank_players]]
    ln = lines(half - Pk[q8, 0], cfg)
    if ln is None:
        return None
    return ln[0], ln[1], float(np.nanmin(Pk[q8, 1])), float(np.nanmax(Pk[q8, 1]))


def _start_lines(Pk, b0, dset, half, cfg=TYPING):
    """Lines of the defending set's players goal-side of the ball (nearer the goal centre (half, 0) than the ball)."""
    gpt = np.array([half, 0.0])
    dd = np.linalg.norm(Pk[dset] - gpt, axis=1)
    q = dset[(dd < np.linalg.norm(b0 - gpt)) & ~np.isnan(Pk[dset, 0])]
    if len(q) < 2 * cfg.min_line:
        return None
    return lines(half - Pk[q, 0], cfg)


def arrival(w, v, v0):
    """Smallest positive tau with |w + v tau| = v0 tau (w: the player minus the ball at the release, v: his velocity)."""
    a = float(v @ v - v0 * v0)
    b = 2.0 * float(w @ v)
    c = float(w @ w)
    if abs(a) < 1e-9:
        return -c / b if b < 0 else np.nan
    disc = b * b - 4 * a * c
    if disc < 0:
        return np.nan
    r = np.array([(-b - np.sqrt(disc)) / (2 * a), (-b + np.sqrt(disc)) / (2 * a)])
    r = r[r > 0]
    return float(r.min()) if len(r) else np.nan


def measure(M, A, cfg=DEFAULT, ty=TYPING):
    """The option geometry (MEASURED, has_lines) of one match's actions A (population.actions rows), aligned with A."""
    half, fr, per, bxy, bz, P = M["half"], M["fr"], M["per"], M["bxy"], M["bz"], M["P"]
    team_of, gk_of = M["team_of"], M["gk_of"]
    nF, st, dt, ac = len(fr), tracking.step(cfg), cfg.frames.dt, cfg.aim
    w = int(round(ac.window_s / dt))
    n = len(A)
    O = {c: np.full(n, np.nan) for c in MEASURED}
    has_lines = np.zeros(n, bool)
    period, team, opp = A.period.to_numpy(int), A.team_id.to_numpy("int64"), A.opp_id.to_numpy("int64")
    k0, k_rel, kr8 = A.k0.to_numpy(int), A.k_rel.to_numpy(int), np.full(n, -1)
    for p, ix in A.groupby("period").indices.items():
        kr8[ix] = tracking.frames_at(M, int(p), A.t_rec.to_numpy(float)[ix])

    def step(k, s):
        j = k + s
        return j if 0 <= j < nF and per[j] == per[k] and fr[j] - fr[k] == st * s else -1

    def deg(c):
        return float(np.degrees(np.arccos(np.clip(c, -1.0, 1.0))))

    typ, pslot = A.type.to_numpy(), A.pslot.to_numpy(int)
    released = A.in_attack.to_numpy(bool) & np.isin(typ, ["Pass", "Carry"])
    for i in range(n):
        k = k0[i]
        if k < 0:
            continue
        sg = tracking.attack_sign(M, team[i], period[i])
        out_b = np.where((team_of == opp[i]) & ~gk_of)[0]
        Pk, b0 = P[k] * sg, bxy[k] * sg
        for tag, kk in (("s", k), ("r", kr8[i])):
            b8 = _banks(P[kk] * sg, out_b, half, ty)
            if b8 is not None:
                O[f"back8{tag}"][i], O[f"mid8{tag}"][i] = b8[0], b8[1]
                if tag == "r":
                    O["ylo8r"][i], O["yhi8r"][i] = b8[2], b8[3]
        if not np.isnan(b0).any():
            ln = _start_lines(Pk, b0, out_b, half, ty)
            if ln is not None:
                has_lines[i], O["back_d"][i], O["mid_d"][i] = True, ln[0], ln[1]
        if not released[i]:
            continue
        ps = pslot[i]
        if typ[i] == "Pass":
            O["blocked"][i], O["dir_ok"][i] = 1.0, 0.0
            kr = k_rel[i]
            if kr < 0:
                continue
            b0r = bxy[kr] * sg
            k1, k2 = step(kr, 1), step(kr, w)
            if k2 < 0 or np.isnan(b0r).any() or np.isnan(bxy[k2]).any():
                continue
            b2 = bxy[k2] * sg
            disp = b2 - b0r
            dist = float(np.hypot(*disp))
            O["z04"][i] = float(bz[k2])
            turn = np.nan
            if k1 >= 0 and not np.isnan(bxy[k1]).any():
                w1, w2 = bxy[k1] * sg - b0r, b2 - bxy[k1] * sg
                n1, n2 = np.hypot(*w1), np.hypot(*w2)
                if n1 >= ty.segment_min_m and n2 >= ty.segment_min_m:
                    turn = deg(float(w1 @ w2) / (n1 * n2))
            if dist < ac.blocked_move_m or (np.isfinite(turn) and turn > ac.blocked_turn_deg):
                continue
            u = disp / dist
            v0 = dist / (dt * w)
            O["blocked"][i], O["dir_ok"][i], O["v0"][i], O["u_d"][i], O["u_y"][i] = 0.0, 1.0, v0, float(-u[0]), float(u[1])
            kb = step(kr, -w)
            Pr = P[kr] * sg
            Vk = (Pr - P[kb] * sg) / (dt * w) if kb >= 0 else np.zeros_like(Pr)
            Vk = np.where(np.isnan(Vk), 0.0, Vk)
            sp = np.hypot(Vk[:, 0], Vk[:, 1])
            Vk = Vk * np.minimum(1.0, ac.runner_vmax_ms / np.maximum(sp, 1e-9))[:, None]
            best = (np.inf, -1, None)
            for j in np.where(team_of == team[i])[0]:
                if j == ps or np.isnan(Pr[j, 0]):
                    continue
                tau = arrival(Pr[j] - b0r, Vk[j], v0)
                if not np.isfinite(tau) or tau < ac.runner_tau_s[0] or tau > ac.runner_tau_s[1]:
                    continue
                wv = Pr[j] - b0r + Vk[j] * tau
                dw = float(np.hypot(*wv))
                if dw < ac.runner_min_dist_m or deg(float(wv @ u) / dw) > ac.runner_cone_deg:
                    continue
                perp = abs(float(u[0] * wv[1] - u[1] * wv[0]))
                if perp < best[0]:
                    best = (perp, j, wv)
            if best[1] >= 0:
                e = b0r + best[2]
                O["tgt_slot"][i], O["int_d"][i], O["int_y"][i] = best[1], float(half - e[0]), float(e[1])
        else:
            k5 = step(k, ty.carry_frames)
            dd = None
            if k5 >= 0 and ps >= 0:
                a0, a1 = P[k, ps] * sg, P[k5, ps] * sg
                if not (np.isnan(a0).any() or np.isnan(a1).any()):
                    dd = a1 - a0
            if dd is None and k5 >= 0 and not (np.isnan(bxy[k]).any() or np.isnan(bxy[k5]).any()):
                dd = bxy[k5] * sg - b0
            if dd is not None and not np.isnan(b0).any():
                e = b0 + ty.carry_horizon_s * dd
                O["c1_dd"][i], O["c1_dy"][i], O["proj_d"][i], O["proj_y"][i] = float(-dd[0]), float(dd[1]), float(half - e[0]), float(e[1])
    G = A[KEY].copy()
    for c in MEASURED:
        G[c] = O[c]
    G["has_lines"] = has_lines
    return G


# ------------------------------------------------------------------ the rule list
def _ids(R):
    """The actor's and the recipient's provider ids, -1 where missing."""
    return R.assign(player=R.player_id.fillna(-1).astype("int64"), recipient=R.recipient_id.fillna(-1).astype("int64"))


def _same(a, b):
    """Two ids name the same player: equal and known (a missing id is -1 or NaN)."""
    return (a == b) & (a >= 0)


def history(R, ty=TYPING):
    """prev_between / since_rec of every pass, carry, take-on and shot: the actor received a completed pass between the banks
    at the reception (inside their lateral range +- bank_pad_m and the box's width) within between_s before his action, in
    the same possession. A reception counts only when the actor's id is known and equals the recipient's. R: every action of the possessions, in sb_match_id, period, possession, t0, ev_index order."""
    R = _ids(R)
    comp = (R.type.eq("Pass") & R.completed.astype(bool)).to_numpy()
    rec_between = comp & ((R.b1d < R.mid8r) & (R.b1d >= R.back8r) & (R.b1y >= R.ylo8r - ty.bank_pad_m) & (R.b1y <= R.yhi8r + ty.bank_pad_m)
                          & (R.b1y.abs() <= DEFAULT.outcomes.box_half_width_m)).to_numpy()
    key = ["sb_match_id", "period", "possession"]
    Pp = R.loc[comp, key + ["recipient", "t_rec"]].assign(rec_between=rec_between[comp]).rename(columns={"recipient": "player", "t_rec": "t_prev_rec"})
    Pp = Pp[Pp.player >= 0].sort_values("t_prev_rec")
    A = R[R.type.isin(list(ty.kinds)) & (R.player >= 0)]
    Aq = A[key + ["player", "t0"]].reset_index().sort_values("t0")
    m = pd.merge_asof(Aq, Pp, left_on="t0", right_on="t_prev_rec", by=key + ["player"], direction="backward", tolerance=ty.between_s).set_index("index")
    pb, sr = np.zeros(len(R), bool), np.full(len(R), np.nan)
    ix = R.index.get_indexer(m.index)
    pb[ix] = m.rec_between.fillna(False).astype(bool).to_numpy()
    sr[ix] = (m.t0 - m.t_prev_rec).to_numpy()
    return pb, sr


def ends(E, ty=TYPING):
    """End A (intended) and end B (where the ball went): (eA_d, eA_y, |eA_y|, eB_d, eB_y, |eB_y|)."""
    is_pass, is_carry = E.type.eq("Pass"), E.type.eq("Carry")
    comp = E.completed.astype(bool)
    gl, gw = ty.grid
    sb_end_d = (gl - E.sb_ex) * E.Lp / gl
    sb_end_ay = (E.sb_ey - gw / 2).abs() * E.Wp / gw
    eA_d = np.where(is_pass, E.int_d, np.where(is_carry, E.proj_d, np.nan))
    eA_y = np.where(is_pass, E.int_y, np.where(is_carry, E.proj_y, np.nan))
    eB_d = np.where(is_pass, np.where(comp, E.b1d, sb_end_d), eA_d)
    eB_ay = np.where(is_pass, np.where(comp, E.b1y.abs(), sb_end_ay), np.abs(eA_y))
    eB_y = np.where(is_pass, E.b1y, eA_y)
    return eA_d, eA_y, np.abs(eA_y), eB_d, eB_y, eB_ay


def combination(E, end_d, has_end, cfg=DEFAULT, ty=TYPING):
    """One-two or third man, decided by this pass's end and target; the possession's earlier completed passes are history.
    Two ids name the same player only when both are present."""
    m_ = cfg.aim.line_margin_m
    E = _ids(E)
    is_pass = E.type.eq("Pass").to_numpy()
    comp = E.completed.astype(bool).to_numpy()
    key = ["season", "sb_match_id", "period", "possession"]
    H = E[is_pass & comp][key + ["t0", "t_rec", "player", "recipient", "pslot", "p0d", "b0d", "b1d"]].copy()
    H["gain"] = H.b0d - H.b1d
    g = H.groupby(key)
    for c in ["t_rec", "player", "recipient", "gain", "t0"]:
        H[f"{c}_2"] = g[c].shift(1)
    H = H.rename(columns={"t0": "h_t0", "t_rec": "h_trec", "player": "h_ph", "recipient": "h_rh", "pslot": "h_pslot", "p0d": "h_p0d",
                          "gain": "h_gain", "t_rec_2": "h2_trec", "player_2": "h2_ph", "recipient_2": "h2_rh", "gain_2": "h2_gain",
                          "t0_2": "h2_t0"}).drop(columns=["b0d", "b1d"])
    Q = E[is_pass][key + ["t0", "player", "tgt_slot", "b0d", "has_lines", "mid_d", "back_d", "back8s", "mid8s"]].copy()
    Q["_i"] = np.where(is_pass)[0]
    Q["end_d"] = end_d[is_pass]
    Q["has_tgt"] = has_end[is_pass]
    m = pd.merge_asof(Q.sort_values("t0"), H.sort_values("h_t0"), left_on="t0", right_on="h_t0", by=key, allow_exact_matches=False, direction="backward")
    gain = m.b0d - m.end_d
    hl = m.has_lines.astype(bool)
    front = hl & (m.b0d >= m.mid_d + m_)
    backref = np.where(front, m.back_d, m.back8s)
    into = hl & (m.b0d > m.mid_d) & (m.end_d < m.mid_d)
    behind = m.end_d <= backref - m_
    one_two = _same(m.h_rh, m.player) & ~_same(m.h_ph, m.player) & (m.t0 - m.h_trec <= ty.combination_s) & m.has_tgt & \
        (m.tgt_slot == m.h_pslot) & (m.end_d <= m.h_p0d - ty.one_two_m) & (gain >= 0)
    third = _same(m.h_rh, m.player) & _same(m.h2_rh, m.h_ph) & ~_same(m.h2_ph, m.player) & (m.h2_gain >= ty.forward_m) & \
        (m.h_gain <= 0) & (m.h_t0 - m.h2_trec <= ty.set_s) & (m.t0 - m.h_trec <= ty.combination_s) & m.has_tgt & \
        ((gain >= ty.forward_m) | into | behind)
    out = np.zeros(len(E), bool)
    out[m._i.to_numpy()] = (one_two | third).fillna(False).to_numpy(bool)
    return out


def to_drop(E, drops, ty=TYPING):
    """Passes whose intended receiver is in a named drop run (lowblock.runs) of the same match, team and period when the pass
    is struck, +- drop_tolerance_s."""
    out = np.zeros(len(E), bool)
    if drops is None or not len(drops):
        return out
    q = E[E.type.eq("Pass") & E.tgt_slot.notna()][["sb_match_id", "team_id", "period", "tgt_slot", "t0"]].reset_index()
    q["tgt_slot"] = q.tgt_slot.astype(int)
    q = q.merge(drops[["sb_match_id", "team_id", "period", "slot", "abs_s", "abs_e"]].astype({"period": "int64"}), left_on=["sb_match_id", "team_id", "period", "tgt_slot"],
                right_on=["sb_match_id", "team_id", "period", "slot"])
    q = q[(q.t0 >= q.abs_s - ty.drop_tolerance_s) & (q.t0 <= q.abs_e + ty.drop_tolerance_s)]
    out[q["index"].unique()] = True
    return out


def rules(E, end_d, end_y, end_ay, has_end, combo, drop, cfg=DEFAULT, ty=TYPING):
    """The ordered rule list (module docstring): one pattern per row of the attempt table E."""
    m_, box_d, box_w = cfg.aim.line_margin_m, cfg.outcomes.box_depth_m, cfg.outcomes.box_half_width_m
    gl, _ = ty.grid
    bx, by0, by1 = ty.grid_box
    hl = E.has_lines.astype(bool).to_numpy()
    is_pass, is_carry = E.type.eq("Pass").to_numpy(), E.type.eq("Carry").to_numpy()
    lofted = E.height.eq("High Pass").to_numpy()
    cross = E.cross.astype(bool).to_numpy()
    in_box_sb = ((E.sb_x >= bx) & (E.sb_y >= by0) & (E.sb_y <= by1)).to_numpy()
    start_d_sb = ((gl - E.sb_x) * E.Lp / gl).to_numpy()
    b0d, b0y = E.b0d.to_numpy(), E.b0y.to_numpy()
    mid_d, back_d = E.mid_d.to_numpy(), E.back_d.to_numpy()
    mid8, back8 = E.mid8s.to_numpy(), E.back8s.to_numpy()
    with np.errstate(invalid="ignore"):
        front_mid = hl & (b0d >= mid_d + m_)
        backref = np.where(front_mid, back_d, back8)
        midref = np.where(front_mid, mid_d, mid8)
        start_ok_behind = b0d >= backref + m_
        end_behind = end_d <= backref - m_
        end_between = (end_d <= midref - m_) & (end_d >= backref + m_)
        in_box_end = (end_d <= box_d) & (end_ay <= box_w)
        st_between8 = (b0d <= mid8 - m_) & (b0d > back8)
        aimed_past_mid = hl & (b0d > mid_d) & (end_d < mid_d)
        lat = np.abs(end_y - b0y)
    pb = E.prev_between.astype(bool).to_numpy()
    sr = E.since_rec.to_numpy(float)
    shot = E.type.eq("Shot").to_numpy()
    pc = is_pass | is_carry
    with np.errstate(invalid="ignore"):
        conds = [
            ("shot_range", shot & ~in_box_sb),
            ("shot_in_box", shot),
            ("cut_back", is_pass & cross & E.cut_back.astype(bool).to_numpy()),
            ("cross_deep", is_pass & cross & lofted & (start_d_sb > box_d)),
            ("cross_byline", is_pass & cross & lofted),
            ("low_cross", is_pass & cross),
            ("take_on", E.type.eq("Dribble").to_numpy()),
            ("unclear", pc & ~has_end),
            ("combination", combo),
            ("over_top", is_pass & lofted & start_ok_behind & end_behind),
            ("behind_ground", is_pass & ~lofted & start_ok_behind & end_behind),
            ("lofted_in", is_pass & lofted & front_mid & end_between),
            ("pocket", is_pass & ~lofted & front_mid & end_between & (end_ay <= box_w)),
            ("outside", is_pass & ~lofted & front_mid & end_between & (end_ay > box_w)),
            ("carry_in", is_carry & front_mid & (end_d <= mid_d - m_)),
            ("carry_box", is_carry & st_between8 & ((end_d <= back8 - m_) | in_box_end)),
            ("lay_off", is_pass & pb & (sr <= ty.set_s) & (end_d >= mid8 + m_)),
            ("to_drop", is_pass & drop),
            ("near_line", pc & aimed_past_mid),
            ("switch", is_pass & (lat >= ty.switch_m)),
        ]
    pat = np.full(len(E), "keep", dtype=object)
    done = np.zeros(len(E), bool)
    for nm, c in conds:
        c = np.asarray(c, bool) & ~done
        pat[c] = nm
        done |= c
    return pat


def attempts(R, drops=None, cfg=DEFAULT, ty=TYPING):
    """The typed attempt table: every in-attack pass, carry, take-on and shot of R (all the possessions' actions with the
    measured geometry), in season, match, period, possession, t0, event order, with its history, ends, combination and
    drop flags and pattern_A / pattern_B. drops: lowblock.runs.drop_runs rows (none = no pass is typed to_drop)."""
    R = R.sort_values(["sb_match_id", "period", "possession", "t0", "ev_index"]).reset_index(drop=True)
    R["prev_between"], R["since_rec"] = history(R, ty)
    E = R[R.in_attack.astype(bool) & R.type.isin(list(ty.kinds))]
    E = E.sort_values(["season", "sb_match_id", "period", "possession", "t0", "ev_index"]).reset_index(drop=True)
    eA_d, eA_y, eA_ay, eB_d, eB_y, eB_ay = ends(E, ty)
    hasA, hasB = np.isfinite(eA_d) & np.isfinite(eA_y), np.isfinite(eB_d) & np.isfinite(eB_y)
    E["combo"], E["dropping"] = combination(E, eA_d, hasA, cfg, ty), to_drop(E, drops, ty)
    E["pattern_A"] = rules(E, eA_d, eA_y, eA_ay, hasA, E["combo"].to_numpy(), E["dropping"].to_numpy(), cfg, ty)
    E["pattern_B"] = rules(E, eB_d, eB_y, eB_ay, hasB, E["combo"].to_numpy(), E["dropping"].to_numpy(), cfg, ty)
    E["eB_d"], E["eB_y"], E["eB_ay"], E["hasB"] = eB_d, eB_y, eB_ay, hasB
    return E


def classify(R, drops=None, cfg=DEFAULT, ty=TYPING):
    """pattern_A and pattern_B (the rule list on end A and on end B) of every in-attack pass, carry, take-on and shot of R,
    keyed by KEY. pattern_B is what the population's absorption, dribble merge and nine-option filter read."""
    return attempts(R, drops, cfg, ty)[KEY + ["pattern_A", "pattern_B"]]


def _retype(E, end_d, end_y, end_ay, has_end, rows, cfg=DEFAULT, ty=TYPING):
    """The option of each row in `rows` typed with the given end (every other row keeps end B): -1 where no name."""
    d, y, ay, h = E.eB_d.to_numpy(float).copy(), E.eB_y.to_numpy(float).copy(), E.eB_ay.to_numpy(float).copy(), E.hasB.to_numpy(bool).copy()
    d[rows], y[rows], ay[rows], h[rows] = end_d[rows], end_y[rows], end_ay[rows], has_end[rows]
    return option_index(rules(E, d, y, ay, h, E["combo"].to_numpy(), E["dropping"].to_numpy(), cfg, ty))


# ------------------------------------------------------------------ the labels of the decisions
def cross_relabel(merged, decisions, impect, ic=IMPECT_CROSS):
    """The cross-checked option (k_v2), moved and no_pass_events of the decisions. merged: the population's actions after
    absorption and the dribble merge (season, sb_match_id, period, team_id, t_dec, kind, KEY); decisions: KEY, kind,
    completed, k (the typed option); impect: the second event provider's events (season, sb_match_id, sb_team_id, period_id,
    game_time_in_sec, action_type, action) or None. The clock shift of a match half: the lag in ImpectCross.lags_s that pairs
    the most actions within pair_s; ties go to the earliest lag."""
    D = decisions.copy()
    if impect is None or not len(impect):
        return D[KEY].assign(k_v2=D.k.astype(int).to_numpy(), moved=False, no_pass_events=True)
    kind = dict(ic.kinds)
    have = set(impect.sb_match_id[impect.action_type == "PASS"].unique().tolist())
    I = impect[impect.period_id.isin(ic.periods) & impect.action_type.isin(sorted(set(kind.values())))].copy()
    I["t"] = I.game_time_in_sec - np.where(I.period_id.eq(2), ic.second_half_s, 0.0)
    I = I.rename(columns={"period_id": "period", "sb_team_id": "team_id"})
    A = merged.assign(ik=merged.kind.map(kind))
    kI = {k: v for k, v in I.groupby(["season", "sb_match_id", "period"])}
    lags = np.arange(ic.lags_s[0], ic.lags_s[1] + 0.01, ic.lags_s[2])
    parts = []
    for k, a in A.groupby(["season", "sb_match_id", "period"]):
        z = kI.get(k)
        if z is None:
            continue
        best, bn = 0.0, -1
        grp = [(aa.t_dec.to_numpy(), np.sort(z.t[(z.team_id == tm) & (z.action_type == ik)].to_numpy())) for (tm, ik), aa in a.groupby(["team_id", "ik"])]
        for lag in lags:
            cnt = 0
            for q0, zz in grp:
                if len(zz):
                    q = q0 + lag
                    j = np.clip(np.searchsorted(zz, q), 1, len(zz) - 1) if len(zz) > 1 else np.zeros(len(q), int)
                    cnt += (np.minimum(np.abs(zz[j] - q), np.abs(zz[0] - q) if len(zz) == 1 else np.abs(zz[j - 1] - q)) < ic.pair_s).sum()
            if cnt > bn:
                best, bn = lag, cnt
        for tm, aa in a[a.ik == "PASS"].groupby("team_id"):
            zz = z[(z.team_id == tm) & (z.action_type == "PASS")].sort_values("t")
            if zz.empty:
                continue
            aa = aa.assign(q=aa.t_dec + best).sort_values("q")
            parts.append(pd.merge_asof(aa[KEY + ["q"]], zz[["t", "action"]].assign(tt=zz.t), left_on="q", right_on="t", direction="nearest", tolerance=ic.tolerance_s))
    M = pd.concat(parts, ignore_index=True)[KEY + ["tt", "action"]] if parts else pd.DataFrame(columns=KEY + ["tt", "action"])
    D = D.merge(M, on=KEY, how="left", validate="one_to_one")
    cross = {a: OPTIONS.index(o) for a, o in ic.crosses}
    D["moved"] = ((D.kind == "pass") & ~D.completed.astype(bool) & D.tt.notna() & D.action.isin(list(cross))).to_numpy()
    D["k_v2"] = np.where(D.moved, D.action.map(cross).fillna(-1), D.k).astype(int)
    D["no_pass_events"] = ~D.sb_match_id.isin(have)
    return D[KEY + ["k_v2", "moved", "no_pass_events"]]


def deceleration(E, cfg=DEFAULT):
    """a: the median of 2 (v0 T - D) / T^2 over the completed ground passes of the attempt table E (not crosses, direction
    read, received Aim.decel_t_s after the event; D from the ball at the event to the tracked end)."""
    ok = (E.type.eq("Pass") & E.completed.astype(bool) & ~E.height.eq("High Pass") & ~E.cross.astype(bool) & ~E.blocked.fillna(1.0).astype(bool)
          & E.dir_ok.fillna(0.0).astype(bool)).to_numpy()
    T = (E.t_rec - E.t0).to_numpy(float)
    Dd = np.hypot((E.b1d - E.b0d).to_numpy(float), (E.b1y - E.b0y).to_numpy(float))
    v0 = E.v0.to_numpy(float)
    lo, hi = cfg.aim.decel_t_s
    m = ok & np.isfinite(T) & (T >= lo) & (T <= hi) & np.isfinite(Dd) & np.isfinite(v0)
    return float(np.median(2 * (v0[m] * T[m] - Dd[m]) / T[m] ** 2))


def _rows_of(E, D):
    """Row of each decision (KEY) in the attempt table E."""
    ix = pd.Series(np.arange(len(E)), index=pd.MultiIndex.from_frame(E[KEY])).reindex(pd.MultiIndex.from_frame(D[KEY])).to_numpy()
    assert np.isfinite(ix).all(), "a decision is not in the attempt table"
    return ix.astype(int)


def aim_labels(E, D, a_hat, cfg=DEFAULT):
    """The option after the aim rule (module notes) of the decisions D (KEY, k_v2, moved), from the attempt table E
    (attempts) and the deceleration a_hat: in behind for a failed pass whose cross-checked option is recycle and whose aim
    end the rule list types in behind; the cross-checked option for every other decision."""
    ac = cfg.aim
    ids = _rows_of(E, D)
    n = len(E)
    isdec, moved = np.zeros(n, bool), np.zeros(n, bool)
    isdec[ids], moved[ids] = True, D.moved.to_numpy(bool)
    failed = (E.type.eq("Pass") & ~E.completed.astype(bool) & ~E.cross.astype(bool)).to_numpy()
    scope = isdec & failed & ~moved
    v0, ud, uy = E.v0.to_numpy(float), E.u_d.to_numpy(float), E.u_y.to_numpy(float)
    known = scope & ~E.blocked.fillna(1.0).astype(bool).to_numpy() & E.dir_ok.fillna(0.0).astype(bool).to_numpy() & np.isfinite(v0) & np.isfinite(ud) & np.isfinite(uy)
    b0d, b0y = E.b0d.to_numpy(float), E.b0y.to_numpy(float)
    lofted = E.height.eq("High Pass").to_numpy()
    vz0 = (E.z04.to_numpy(float) + 0.5 * ac.gravity * ac.window_s ** 2) / ac.window_s
    with np.errstate(invalid="ignore"):
        fly = lofted & np.isfinite(vz0) & (vz0 > 0)
        dist = np.where(fly, v0 * 2 * vz0 / ac.gravity, v0 ** 2 / (2 * a_hat))
        rd, ry = E.int_d.to_numpy(float), E.int_y.to_numpy(float)
        runner = np.isfinite(rd) & np.isfinite(ry) & (np.hypot(rd - b0d, ry - b0y) <= dist + ac.runner_reach_m)
    ad = np.maximum(np.where(runner, rd, b0d + ud * dist), 0.0)
    ay = np.where(runner, ry, b0y + uy * dist)
    opt = _retype(E, ad, ay, np.abs(ay), np.isfinite(ad) & np.isfinite(ay), known, cfg)
    kv2 = D.k_v2.to_numpy(int)
    return np.where(known[ids] & (opt[ids] == IN_BEHIND) & (kv2 == RECYCLE), IN_BEHIND, kv2).astype(int)


def carry_floor(E, D, base, sc=STOPPED_CARRIES):
    """v_floor: the median first-second speed of the carry decisions typed carry in `base` (the option after the aim rule,
    which for a carry is its typed option) that lasted floor_s or more."""
    ids = _rows_of(E, D)
    c = (D.kind == "carry").to_numpy()
    dur = (E.t_rec - E.t0).to_numpy(float)[ids]
    sp = np.hypot(E.c1_dd.to_numpy(float), E.c1_dy.to_numpy(float))[ids]
    m = c & (base == CARRY) & (dur >= sc.floor_s) & np.isfinite(sp)
    return float(np.median(sp[m]))


def carry_labels(E, D, base, v_floor, cfg=DEFAULT, sc=STOPPED_CARRIES):
    """The final option (module notes) of the decisions D (KEY, kind, turnover, attack_end_s: seconds from the strike to the
    first frame past the attack's end, inf if none in look_frames): a stopped carry heading forward takes the option of its
    end projected at max(first-second speed, v_floor) when that end gives one; every other decision keeps `base` (the
    option after the aim rule)."""
    ids = _rows_of(E, D)
    n = len(E)
    isdec = np.zeros(n, bool)
    isdec[ids] = True
    te_, lost = np.full(n, np.nan), np.zeros(n, bool)
    c = (D.kind == "carry").to_numpy()
    te_[ids[c]] = D.attack_end_s.to_numpy(float)[c]
    lost[ids] = D.turnover.to_numpy(float) == 1
    dur = (E.t_rec - E.t0).to_numpy(float)
    c1d, c1y = E.c1_dd.to_numpy(float), E.c1_dy.to_numpy(float)
    sp = np.hypot(c1d, c1y)
    with np.errstate(invalid="ignore"):
        short = isdec & E.type.eq("Carry").to_numpy() & np.isfinite(dur) & (dur < cfg.carries.short_s)
        stopped = short & (te_ <= dur + sc.after_s + sc.frame_s) & lost
        fwd = stopped & np.isfinite(c1d) & (c1d < 0) & np.isfinite(c1y) & (sp > 0)
    reach = sc.horizon_s * np.maximum(sp, v_floor)
    unit = np.where(sp > 0, sp, 1)
    with np.errstate(invalid="ignore"):
        nd = np.maximum(E.b0d.to_numpy(float) + reach * c1d / unit, 0.0)
        ny = E.b0y.to_numpy(float) + reach * c1y / unit
    opt = _retype(E, nd, ny, np.abs(ny), np.isfinite(nd) & np.isfinite(ny), fwd, cfg)
    return np.where(fwd[ids] & (opt[ids] >= 0), opt[ids], base).astype(int)


def attack_end_s(M, period, t_dec, t_end, sc=STOPPED_CARRIES):
    """Seconds from each strike frame to the first frame of the same period (0..look_frames, clipped at the feed's last frame)
    whose clock is past the attack's end + Control.time_tol_s; inf if none."""
    k0 = np.full(len(t_dec), -1)
    for p in np.unique(period):
        ix = np.where(period == p)[0]
        k0[ix] = tracking.frames_at(M, int(p), t_dec[ix])
    assert (k0 >= 0).all(), "a strike frame is missing"
    Kc = np.clip(k0[:, None] + np.arange(sc.look_frames + 1)[None, :], None, len(M["fr"]) - 1)
    over = ~(M["tclk"][Kc] <= t_end[:, None] + CONTROL.time_tol_s) & (M["per"][Kc] == M["per"][k0][:, None])
    return np.where(over.any(1), DEFAULT.frames.dt * over.argmax(1), np.inf)
