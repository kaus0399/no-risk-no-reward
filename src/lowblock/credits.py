"""Player credits (Section 4.3.2): who on the pitch made a decision easier.

Rows: every FILTERED decision x every outfield attacker on the pitch at the frame read (the slot table gives who is in each
attacking slot and his role at that moment). The man on the ball is the decision-taker in his slot (else the attacker nearest
the ball); the others are off the ball. A row's player and team are keys only: the provider's ids as read, which the run
script replaces by hashes (lowblock.analysis.identity) before anything is computed from them.
  safe outlet      an off-ball attacker's chance of being the receiver times the chance the pass to him arrives (the receiver
                   and completion heads, PA x C); 0 for the man on the ball and for anyone not a candidate. Counted on the
                   decisions the heads score, those with the ball not yet struck at the frame read. Per player-season: 100 x
                   the mean over his decisions on the pitch, and with role removed (player-seasons with min_decisions: minus
                   the mean of the season's player-seasons with min_decisions in the same role). Five seasons pooled: the
                   role-removed value shrunk towards 0 by its sampling noise (pooled_role_removed).
  clean-break      each player of the game's Shapley share of the clean-break chance (lowblock.shapley); per player-season a
  credit           weighted mean per 100 decisions on the pitch.
Players of the game: the off-ball outfield attackers with a role-typical place. A role-typical place is the mean place and
velocity of off-ball outfield attackers of that role, side of the ball (ball side, centre, far side) and zone, in the fold's
training matches; a player is put there by a straight track back in time at that velocity.
Persistence: Spearman of a player's value in one season against the next (players with min_decisions in both), pooled over
season transitions (lowblock.analysis.persistence). With role removed, each transition's pairs are centred among themselves:
each side minus the mean of the pairs' players in the same role that season.
"""
from pathlib import Path

import numpy as np
import pandas as pd

from lowblock.analysis import persistence as PS
from lowblock.config import CREDITS, DEFAULT
from lowblock.pitch import ball_side, zone_of
from lowblock.train import is_validation

KEY = ["group", "attempt_id"]
ROLES = ("keeper", "centre-back", "full-back", "wing-back", "holding midfielder", "centre midfielder", "attacking midfielder", "winger", "centre-forward")
SLOTS = 11


def read_slots(parts_dir, D):
    """The slot table in its files' order: group, attempt_id, file, val, slot_pid [n, 22] (provider ids, -1 empty), slot_role,
    slot_lat (-1 left, 0 centre, +1 right of the player's own team), N0 [n, 23, 6] (the tracking at the strike), gk [n, 22];
    with season and filtered from the decisions D (group, attempt_id, season, filtered)."""
    acc = {k: [] for k in ("group", "attempt_id", "file", "val", "slot_pid", "slot_role", "slot_lat", "N0", "gk")}
    for p in sorted(Path(parts_dir).glob("*.npz")):
        z = np.load(p)
        n = len(z["attempt_id"])
        acc["group"].append(np.full(n, p.name.split("_")[0])), acc["attempt_id"].append(z["attempt_id"])
        acc["file"].append(np.full(n, p.name)), acc["val"].append(np.full(n, is_validation(p.name)))
        for k in ("slot_pid", "slot_role", "slot_lat", "N0", "gk"):
            acc[k].append(z[k])
    Z = {k: np.concatenate(v) for k, v in acc.items()}
    q = D.set_index(KEY).reindex(pd.MultiIndex.from_arrays([Z["group"], Z["attempt_id"]]))
    assert q.filtered.notna().all(), "a slot row is not a decision"
    Z["season"], Z["filtered"] = q.season.astype(str).to_numpy(), q.filtered.to_numpy(bool)
    return Z


def rel_side(lat, sgn_left, by):
    """lat [n, s] (-1 left, 0 centre, +1 right of the player's own team) -> +1 ball side, 0 centre, -1 far side; sgn_left is
    the sign of the lateral coordinate on that team's left."""
    side_y = np.where(lat == -1, sgn_left, np.where(lat == 1, -sgn_left, 0.0))
    return (side_y * ball_side(by)[:, None]).astype(int)


def nearest_attacker(N0):
    """The attacking slot nearest the ball [n] (the man on the ball when the decision-taker is not found)."""
    return np.where(np.isfinite(N0[:, 1:12, 0]), np.hypot(N0[:, 1:12, 0] - N0[:, :1, 0], N0[:, 1:12, 1] - N0[:, :1, 1]), np.inf).argmin(1)


def on_ball(slot_pid, N0, sbp):
    """The slot on the ball: the decision-taker's own slot (provider id sbp), else the attacker nearest the ball; and whether
    his slot was found."""
    own = slot_pid[:, :SLOTS] == np.asarray(sbp)[:, None]
    return np.where(own.any(1), own.argmax(1), nearest_attacker(N0)), own.any(1)


def role_typical(Z, held, N0=None):
    """The fold's role-typical places: TA [9 roles, 3 sides (far, centre, ball side), 4 zones, 4 (depth, lateral, their
    velocities; lateral mirrored to the ball side)] from the off-ball outfield attackers of the fold's training matches'
    FILTERED decisions (rounded to 4 decimals), and the sign of the lateral coordinate on the attackers' left."""
    N0 = Z["N0"] if N0 is None else N0
    role, lat, gk, pid = Z["slot_role"], Z["slot_lat"], Z["gk"].astype(bool), Z["slot_pid"]
    tr = (Z["season"] != held) & ~Z["val"] & Z["filtered"]
    by = N0[:, 0, 1].astype(float)
    zn, m = zone_of(N0[:, 0, 0].astype(float), by), ball_side(by)
    okr = ((pid >= 0) & ~gk)[:, :SLOTS] & (role[:, :SLOTS] > 0)
    ya = N0[:, 1:12, 1].astype(float)
    lat_mean = {v: float(ya[tr][okr[tr] & (lat[:, :SLOTS][tr] == v)].mean()) for v in (-1, 0, 1)}
    sgn = float(np.sign(lat_mean[-1]))
    assert sgn * np.sign(lat_mean[1]) < 0, "left and right do not separate"
    rel = rel_side(lat[:, :SLOTS], sgn, by)
    ok = (okr & (np.arange(SLOTS)[None, :] != nearest_attacker(N0)[:, None]))[tr]
    mm = m[:, None]
    f = pd.DataFrame({"role": role[:, :SLOTS][tr][ok], "rel": rel[tr][ok], "zone": np.broadcast_to(zn[:, None], role[:, :SLOTS].shape)[tr][ok], "d": N0[:, 1:12, 0].astype(float)[tr][ok],
                      "y": (ya * mm)[tr][ok], "vd": N0[:, 1:12, 2].astype(float)[tr][ok], "vy": (N0[:, 1:12, 3] * mm)[tr][ok]})
    T = f.groupby(["role", "rel", "zone"]).agg(d=("d", "mean"), y=("y", "mean"), vd=("vd", "mean"), vy=("vy", "mean")).reset_index().round(4)
    TA = np.full((len(ROLES), 3, 4, 4), np.nan)
    TA[T.role.to_numpy(), T.rel.to_numpy() + 1, T.zone.to_numpy()] = T[["d", "y", "vd", "vy"]].to_numpy()
    return TA, sgn


def players(N0, slot_role, slot_lat, gk, onb, TA, sgn):
    """At each decision (N0 [n, 23, 6] the tracking at the frame read; slot roles, sides and goalkeeper flags [n, 22]; onb [n]):
    present, off_ball and game [n, 11] (players of the game: off-ball outfield attackers with a role-typical place), and
    each slot's role-typical place ta [n, 11, 4] (depth, lateral, their velocities; real lateral sign)."""
    pa0, pb0 = N0[:, 1:12, :2].astype(np.float64), N0[:, 0, :2].astype(np.float64)
    role, lat = slot_role.astype(int)[:, :SLOTS], slot_lat[:, :SLOTS]
    present = np.isfinite(pa0[..., 0])
    off = present & ~gk.astype(bool)[:, :SLOTS] & (np.arange(SLOTS)[None, :] != onb[:, None])
    zone, m = zone_of(pb0[:, 0], pb0[:, 1]), ball_side(pb0[:, 1])
    ta = TA[np.clip(role, 0, len(ROLES) - 1), rel_side(lat, sgn, pb0[:, 1]) + 1, zone[:, None]].copy()
    ta[..., 1] *= m[:, None]
    ta[..., 3] *= m[:, None]
    return present, off, off & (role > 0) & np.isfinite(ta[..., 0]), ta


def straight(vals, present, frames, cfg=DEFAULT):
    """A player put at a place: vals [n, 4] (depth, lateral, their velocities) at the frame read, the same velocity straight
    back in time, no acceleration; NaN where the real player is not on the tape (present [n, frames])."""
    k = (np.arange(frames) * cfg.frames.dt)[None, :]
    one = np.ones((len(vals), frames))
    tr = np.stack([vals[:, :1] - vals[:, 2:3] * k, vals[:, 1:2] - vals[:, 3:4] * k, vals[:, 2:3] * one, vals[:, 3:4] * one, 0.0 * one, 0.0 * one], -1)
    tr[~present] = np.nan
    return tr.astype(np.float32)


def pitch_rows(Z, D, files, held, TA, sgn):
    """The FILTERED decisions of season `held` x every outfield attacker on the pitch, in the windows' order (files: the window
    files' attempt ids, {file name: [ids]}, in name order): group, attempt_id, season, slot, player (provider id), role,
    keeper, on_ball, off_ball, game, team (provider id), own_player_found. D: the decisions (group, attempt_id, team_id, sbp:
    the taker's provider id)."""
    sel = np.where((Z["season"] == held) & Z["filtered"])[0]
    zi = pd.Series(sel, index=pd.MultiIndex.from_arrays([Z["group"][sel], Z["attempt_id"][sel]]))
    Di = D.set_index(KEY)
    out = []
    for fn in sorted(set(Z["file"][sel].tolist())):
        g, ids = fn.split("_")[0], files[fn]
        want = zi.reindex(pd.MultiIndex.from_arrays([np.full(len(ids), g), ids]))
        F = np.where(want.notna().to_numpy())[0]
        if not len(F):
            continue
        ix = want.to_numpy()[F].astype(int)
        q = Di.reindex(pd.MultiIndex.from_arrays([np.full(len(F), g), ids[F]]))
        onb, own = on_ball(Z["slot_pid"][ix], Z["N0"][ix], q.sbp.to_numpy())
        present, off, game, _ = players(Z["N0"][ix], Z["slot_role"][ix], Z["slot_lat"][ix], Z["gk"][ix], onb, TA, sgn)
        dd, ss = np.where(present)
        gk = Z["gk"][ix].astype(bool)[:, :SLOTS]
        out.append(pd.DataFrame({"group": g, "attempt_id": ids[F][dd], "season": held, "slot": ss.astype(np.int8), "player": Z["slot_pid"][ix][dd, ss],
                                 "role": Z["slot_role"][ix].astype(int)[:, :SLOTS][dd, ss].astype(np.int8),
                                 "keeper": gk[dd, ss], "on_ball": ss == onb[dd], "off_ball": off[dd, ss], "game": game[dd, ss], "team": q.team_id.to_numpy()[dd].astype("int64"),
                                 "own_player_found": own[dd]}))
    R = pd.concat(out, ignore_index=True)
    return R[(R.player >= 0) & ~R.keeper].reset_index(drop=True)


def _mode(s):
    return s.value_counts().index[0]


def role_name(role):
    return ROLES[int(role)] if (pd.notna(role) and role > 0) else "no role recorded"


def safe_outlet(rows, scores, cfg=CREDITS):
    """Per player-season (season, player): n (decisions on the pitch), outlet (100 x mean PA x C over them), var (the variance of
    the per-decision values, per 100), team and role (the most common; role among recorded roles, -1 none), and
    outlet_role_removed (player-seasons with min_decisions; NaN below). rows: pitch_rows; scores: per decision (group,
    attempt_id) PA and C [m, 11] of the receiver and completion heads (NaN where a slot is not a candidate). Only the
    decisions the heads score are counted: a decision they leave out is not a 0."""
    S = pd.concat([pd.DataFrame({"group": np.repeat(z["group"], SLOTS), "attempt_id": np.repeat(z["attempt_id"], SLOTS), "slot": np.tile(np.arange(SLOTS), len(z["PA"])),
                                 "outlet": (z["PA"].astype(float) * z["C"].astype(float)).reshape(-1)}) for z in scores], ignore_index=True)
    scored = pd.MultiIndex.from_frame(rows[KEY]).isin(pd.MultiIndex.from_frame(S[KEY].drop_duplicates()))
    P = rows[scored].merge(S, on=KEY + ["slot"], how="left", validate="one_to_one")
    P["outlet"] = np.nan_to_num(P.outlet.to_numpy(float))
    P["per_100"] = 100 * P.outlet
    U = P.groupby(["season", "player"]).agg(n=("outlet", "size"), outlet=("outlet", lambda v: 100 * v.mean()), var=("per_100", "var"), team=("team", _mode),
                                            role=("role", lambda s: _mode(s[s > 0]) if (s > 0).any() else -1)).reset_index()
    q = U.n >= cfg.min_decisions
    Q = U[q]
    U["outlet_role_removed"] = np.nan
    U.loc[q, "outlet_role_removed"] = Q.outlet - Q.groupby(["season", "role"]).outlet.transform("mean")
    return U


def season_persistence(U, value, cfg=CREDITS):
    """Season-to-season persistence of a player-season value: players with min_decisions in both seasons."""
    Pr = PS.season_pairs(U, "player", cfg.min_decisions)
    return PS.persistence(Pr[f"{value}_a"].to_numpy(float), Pr[f"{value}_b"].to_numpy(float), Pr.transition.to_numpy(), Pr.player_a.to_numpy())


def role_removed_persistence(U, value, cfg=CREDITS):
    """The same pairs as season_persistence with role removed: within each season transition, each side minus the mean of the
    pairs' players in the same role that season (a player alone in his role there is left out)."""
    Pr = PS.season_pairs(U, "player", cfg.min_decisions)
    by = Pr.transition.to_numpy()
    side = []
    for x in ("a", "b"):
        v, role, c = Pr[f"{value}_{x}"].to_numpy(float), Pr[f"role_{x}"].to_numpy(), np.full(len(Pr), np.nan)
        for t in np.unique(by):
            for r in np.unique(role[by == t]):
                m = (by == t) & (role == r)
                if m.sum() >= 2:
                    c[m] = v[m] - v[m].sum() / m.sum()
        side.append(c)
    return PS.persistence(side[0], side[1], by, Pr.player_a.to_numpy())


def pooled_role_removed(U, cfg=CREDITS, dcfg=DEFAULT):
    """The safe outlet five seasons pooled, role removed and shrunk: one row per player with min_decisions in two consecutive
    seasons. A player-season with min_decisions has its value minus the decisions-weighted mean of the season's player-seasons
    with min_decisions in the same role, shrunk towards 0 by tau2 / (tau2 + var / n), tau2 the variance of those centred values
    beyond their mean sampling variance. Per player, over his seasons with min_decisions: decisions, seasons, outlet and the
    shrunk value (decisions-weighted means), role (the one with most decisions), and team and season (the latest). Returns the
    table and the shrinkage (tau2, mean sampling variance, mean shrink factor)."""
    Uq = U[U.n >= cfg.min_decisions].reset_index(drop=True)
    Uq["sn"] = Uq.season.astype(str).map({s: i for i, s in enumerate(dcfg.seasons.all)})
    have = set(zip(Uq.player, Uq.sn))
    both = set(Uq.player[[((p, s + 1) in have) or ((p, s - 1) in have) for p, s in zip(Uq.player, Uq.sn)]])
    w = Uq.n.to_numpy(float)
    rm = (Uq.outlet * w).groupby([Uq.season, Uq.role]).transform("sum") / pd.Series(w, index=Uq.index).groupby([Uq.season, Uq.role]).transform("sum")
    c = (Uq.outlet - rm).to_numpy(float)
    se2 = (Uq["var"] / Uq.n).to_numpy(float)
    tau2 = max(float(np.var(c) - se2.mean()), 0.0)
    shrink = tau2 / (tau2 + se2)
    Uq["shrunk"] = shrink * c
    g = Uq[Uq.player.isin(both)].groupby("player")
    Pl = pd.DataFrame({"decisions": g.n.sum(), "seasons": g.n.size(), "outlet": g[["outlet", "n"]].apply(lambda x: np.average(x.outlet, weights=x.n)),
                       "outlet_role_removed_shrunk": g[["shrunk", "n"]].apply(lambda x: np.average(x.shrunk, weights=x.n)),
                       "role": g[["role", "n"]].apply(lambda x: x.groupby("role").n.sum().idxmax()), "team": g[["sn", "team"]].apply(lambda x: x.sort_values("sn").team.iloc[-1]),
                       "last_season": g[["sn", "season"]].apply(lambda x: x.sort_values("sn").season.iloc[-1])}).reset_index()
    Pl["role_name"] = [role_name(r) for r in Pl.role]
    return Pl, {"tau2": tau2, "mean sampling variance": float(se2.mean()), "mean shrink factor": float(shrink.mean()), "player-seasons": int(len(Uq)), "players": int(len(Pl))}


def clean_break_seasons(R, outlet, cfg=CREDITS):
    """Per player-season of the Shapley rows R (season, player, phi, w, first, team): n_s (sampled decisions on the pitch), W
    (their weight), credit = 100 x sum(w phi) / W, credit_first / credit_other (on first clean-break decisions / the others),
    with the safe outlet's n_full, outlet and role beside it (outlet: safe_outlet's table), and both values centred within
    season and role (player-seasons with min_decisions sampled decisions and a role; weights W)."""
    R = R.assign(wphi=R.w * R.phi, f_phi=np.where(R["first"], R.phi, 0.0), o_phi=np.where(~R["first"], R.phi, 0.0))
    U = R.groupby(["season", "player"]).agg(n_s=("phi", "size"), W=("w", "sum"), s=("wphi", "sum"), n_first=("first", "sum"), s_first=("f_phi", "sum"), s_other=("o_phi", "sum"),
                                            team=("team", _mode)).reset_index()
    U["credit"] = 100 * U.s / U.W
    U["credit_first"] = np.where(U.n_first > 0, 100 * U.s_first / U.n_first.clip(lower=1), np.nan)
    U["credit_other"] = np.where(U.n_s > U.n_first, 100 * U.s_other / (U.n_s - U.n_first).clip(lower=1), np.nan)
    U = U.merge(outlet[["season", "player", "n", "outlet", "role"]].rename(columns={"n": "n_full"}), on=["season", "player"], how="left", validate="one_to_one")
    U["role_name"] = [role_name(r) for r in U.role]
    for c in ("credit", "outlet"):
        ok = (U.n_s >= cfg.min_decisions) & (U.role > 0)
        rm = (U[c] * U.W).where(ok).groupby([U.season, U.role]).transform("sum") / U.W.where(ok).groupby([U.season, U.role]).transform("sum")
        U[c + "_rc"] = np.where(ok, U[c] - rm, np.nan)
    return U


def clean_break_checks(U, cfg=CREDITS):
    """The clean-break credit's year to year, raw and role removed (credit_rc; players with min_decisions sampled decisions in
    both seasons), and its pooled rank correlation with the safe outlet across player-seasons with min_decisions (ranks within
    season)."""
    a, b = (U[U.season == s] for s in cfg.shapley_seasons)
    Pr = a.merge(b, on="player", suffixes=("_a", "_b"))
    m = (Pr.n_s_a >= cfg.min_decisions) & (Pr.n_s_b >= cfg.min_decisions)
    mr = m & Pr.credit_rc_a.notna() & Pr.credit_rc_b.notna()
    Uq = U[U.n_s >= cfg.min_decisions]
    return {"year to year": PS.persistence(Pr.credit_a[m].to_numpy(float), Pr.credit_b[m].to_numpy(float), np.zeros(int(m.sum()), int), Pr.player[m].to_numpy()),
            "year to year, role removed": PS.persistence(Pr.credit_rc_a[mr].to_numpy(float), Pr.credit_rc_b[mr].to_numpy(float), np.zeros(int(mr.sum()), int), Pr.player[mr].to_numpy()),
            "with the safe outlet": PS.persistence(Uq.credit.to_numpy(float), Uq.outlet.to_numpy(float), Uq.season.to_numpy(), Uq.player.to_numpy())}
