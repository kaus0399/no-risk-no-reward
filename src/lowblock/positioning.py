"""The positioning credit (Appendix B.3): how much a player's own place adds to the moment.

At each FILTERED decision, each player of the game (an off-ball outfield attacker with a role-typical place; lowblock.credits)
is moved, alone, to his role-typical place and velocity (a straight track back in time) and the graph reads the window again.
His credit is the change it makes: attack xG with him where he really was minus with him at the typical place, and the
chance of losing the ball with him at the typical place minus where he really was (both: more is better). Per player-season:
100 x the mean over his decisions on the pitch (0 at a decision where he is on the ball or has no typical place).
"""
import numpy as np

from lowblock import embed
from lowblock.config import CREDITS
from lowblock.credits import SLOTS, _mode, role_removed_persistence, season_persistence, straight


def match_values(net, values, N, BZ, gk, kin, vctx, game, ta, possible, device="cpu"):
    """The positioning credit at one match's decisions.

    net: the fold's frozen graph (on `device`); values(z, h, possible) -> (lost, xg) [m]: the chance of losing the ball and the
    attack xG of each of the graph's readings (logits z [m, 5], 128 numbers h [m, 128]) over the options possible at its
    decision (possible [m, 9]); N, BZ, gk, kin, vctx: the decisions' windows (index 0 = the frame read); game [n, 11]: the
    players of the game; ta [n, 11, 4]: their role-typical places; possible [n, 9]: each decision's possible options
    (lowblock.heads.possible_options).
    The windows are read in one pass: the n real ones, then one for each player of the game moved alone. Returns xg and lost
    [n, 11] (NaN for anyone not of the game) and the real windows' lost and xg [n].
    """
    n, T = len(N), net.RF + 1
    aa, ii = np.where(game)
    a = np.r_[np.arange(n), aa]
    Nv = N[a, :T].copy()
    Nv[n + np.arange(len(aa)), :, 1 + ii] = straight(ta[aa, ii], np.isfinite(N[aa[:, None], np.arange(T)[None, :], (1 + ii)[:, None], 0]), T)
    z, h, _ = embed.forward(net, Nv, BZ[a], gk[a], kin[a], vctx[a], device=device)
    lost, xg = values(z, h, possible[a])
    cx, cl = np.full((n, SLOTS), np.nan), np.full((n, SLOTS), np.nan)
    cx[aa, ii], cl[aa, ii] = xg[aa] - xg[n:], lost[n:] - lost[aa]
    return {"xg": cx, "lost": cl, "lost_real": lost[:n], "xg_real": xg[:n]}


def player_seasons(rows):
    """Per player-season (season, player) of the rows (one per decision and outfield attacker on the pitch, with pos_xg and
    pos_lost, NaN where he is not of the game): n, xg and lost (100 x the mean over his rows, NaN counted as 0), team and
    role (the most common; role among recorded roles, -1 none)."""
    P = rows.assign(x=np.nan_to_num(rows.pos_xg.to_numpy(float)), r=np.nan_to_num(rows.pos_lost.to_numpy(float)))
    return P.groupby(["season", "player"]).agg(n=("x", "size"), xg=("x", lambda v: 100 * v.mean()), lost=("r", lambda v: 100 * v.mean()), team=("team", _mode),
                                               role=("role", lambda s: _mode(s[s > 0]) if (s > 0).any() else -1)).reset_index()


def checks(U, cfg=CREDITS):
    """The persistence of both credits, raw and with role removed (lowblock.credits)."""
    return {f"{v} {kind}": f(U, v, cfg) for v in ("xg", "lost") for kind, f in (("raw", season_persistence), ("role removed", role_removed_persistence))}
