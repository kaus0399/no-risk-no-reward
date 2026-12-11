"""The clean-break credit (Section 4.3.2): each player of the game's Shapley share of the clean-break chance.

At a decision the players of the game are the off-ball outfield attackers with a role-typical place (lowblock.credits).
v(S) = V's clean-break chance over the decision's possible options (lowblock.heads.predict_vmix) on the frozen graph's reading of the window in which the players in S are where
they really were and every other player of the game is at his role-typical place and velocity (a straight track back in
time). A player's credit is his Shapley value, estimated from shapley_orders random orders of the players, seeded by the
decision; v is evaluated once per distinct coalition the orders meet.
Decisions: in each season, every first clean-break decision of a possession (weight 1) and a random share of the season's
other FILTERED decisions (weight 1 / share), seeded by the season.
"""
import numpy as np
import pandas as pd

from lowblock import embed, io
from lowblock.config import CREDITS
from lowblock.credits import SLOTS, straight

KEY = ["group", "attempt_id"]
POSSESSION = ["sb_match_id", "period", "team_id", "possession"]


def sample(D, season, cfg=CREDITS):
    """The season's sampled decisions. D: the FILTERED decisions of the season (group, attempt_id, the possession's keys, t_dec,
    brk), sorted by key. Returns D's sampled rows with first (the possession's first clean-break decision) and w (weight)."""
    q = D.sort_values(KEY).reset_index(drop=True)
    b = q[q.brk == 1].sort_values(["t_dec", "attempt_id"]).groupby(POSSESSION, sort=False).head(1)
    first = q.attempt_id.isin(set(b.attempt_id)).to_numpy()
    rng = np.random.default_rng([cfg.shapley_seed, int(season)])
    oth = np.where(~first)[0]
    pick = np.sort(rng.choice(oth, size=int(round(cfg.shapley_other_share * len(oth))), replace=False))
    use = np.sort(np.r_[np.where(first)[0], pick])
    S = q.iloc[use].reset_index(drop=True)
    S["first"] = first[use]
    S["w"] = np.where(S["first"], 1.0, 1.0 / cfg.shapley_other_share)
    return S


def orders(group, attempt_id, n, cfg=CREDITS):
    """shapley_orders random orders of the decision's n players of the game, seeded by the decision's key (its group's place
    in io.GROUPS and its attempt id)."""
    rng = np.random.default_rng([cfg.shapley_seed, io.GROUPS.index(group), int(attempt_id)])
    return np.array([rng.permutation(n) for _ in range(cfg.shapley_orders)], dtype=np.int64).reshape(cfg.shapley_orders, n)


def prefix_masks(perms):
    """[orders, n + 1] coalitions as bit masks (bit j = player j at his real place): column k holds the first k of the order."""
    if perms.shape[1] == 0:
        return np.zeros((len(perms), 1), np.int64)
    return np.concatenate([np.zeros((len(perms), 1), np.int64), np.cumsum(np.int64(1) << perms, 1)], 1)


def match_values(net, value, N, BZ, gk, kin, vctx, S, device="cpu", cfg=CREDITS):
    """The Shapley values of one match's sampled decisions.

    net: the fold's frozen graph (on `device`); value(h, possible) -> the clean-break chance of each of the graph's readings h
    over the options possible at its decision (possible [m, 9]); N, BZ, gk, kin, vctx: the decisions' windows (index 0 = the
    frame read); S: the decisions (group, attempt_id, season, w, first, team; slot_pid, role, onb, onpitch [n, 11] (outfield
    attackers on the pitch), game [n, 11], ta [n, 11, 4], possible [n, 9] (lowblock.heads.possible_options)).
    Returns one row per decision and outfield attacker on the pitch (player: his slot_pid): phi (0 for anyone not of the
    game), v_all (everyone real), v_none (every player of the game typical), the number of players of the game and of
    coalitions evaluated.
    """
    T = net.RF + 1
    n = len(S["attempt_id"])
    game, ta = S["game"], S["ta"]
    TR = np.full((n, SLOTS, T, 6), np.nan, np.float32)                     # each player of the game's role-typical track
    for s in range(SLOTS):
        mi = np.where(game[:, s])[0]
        if len(mi):
            TR[mi, s] = straight(ta[mi, s], np.isfinite(N[mi, :T, 1 + s, 0]), T)
    bit = np.full((n, SLOTS), -1, np.int64)
    dec, dd, mm = [], [], []
    for d in range(n):
        slots = np.where(game[d])[0]
        bit[d, slots] = np.arange(len(slots))
        perms = orders(S["group"][d], S["attempt_id"][d], len(slots), cfg)
        pm = prefix_masks(perms)
        need = np.unique(pm)
        dec.append({"n": len(slots), "perms": perms, "pm": pm, "start": len(dd), "need": need, "full": (1 << len(slots)) - 1})
        dd += [d] * len(need)
        mm += need.tolist()
    dd, mm = np.array(dd, np.int64), np.array(mm, np.int64)
    Nv = N[dd, :T].copy()
    for s in range(SLOTS):                                                    # a player of the game outside the coalition: typical
        b = bit[dd, s]
        mv = (b >= 0) & (((mm >> np.maximum(b, 0)) & 1) == 0)
        if mv.any():
            Nv[mv, :, 1 + s] = TR[dd[mv], s]
    _, h, _ = embed.forward(net, Nv, BZ[dd], gk[dd], kin[dd], vctx[dd], device=device)
    v = value(h, S["possible"][dd])
    rows = []
    for d, q in enumerate(dec):
        nd, need = q["n"], q["need"]
        look = {int(k): j for j, k in enumerate(need)}
        vv = v[q["start"]:q["start"] + len(need)]
        phi = np.zeros(nd)
        if nd:
            seq = np.array([[vv[look[int(k)]] for k in row] for row in q["pm"]])           # [orders, nd + 1] v along each order
            np.add.at(phi, q["perms"].reshape(-1), np.diff(seq, axis=1).reshape(-1))
            phi /= cfg.shapley_orders
        for s in np.where(S["onpitch"][d])[0]:
            j = int(bit[d, s])
            rows.append((S["group"][d], int(S["attempt_id"][d]), str(S["season"][d]), int(s), int(S["slot_pid"][d, s]), int(S["role"][d, s]), bool(s == S["onb"][d]), bool(j >= 0),
                         float(phi[j]) if j >= 0 else 0.0, float(S["w"][d]), bool(S["first"][d]), float(vv[look[q["full"]]]), float(vv[look[0]]), nd, int(len(need)),
                         int(S["team"][d])))
    return pd.DataFrame(rows, columns=["group", "attempt_id", "season", "slot", "player", "role", "on_ball", "game", "phi", "w", "first", "v_all", "v_none", "n_players", "n_forward",
                                       "team"])
