"""Players: the risk they take and the reward they get for it (Section 4.3.2, Figure 6, Table B3).

For each decision-maker, five seasons pooled: x = the mean chance of losing the ball of the options he played (Q_lose x 100,
every decision) and y = their mean clean-break chance (Q_break x 100, FILTERED decisions). The line is the least-squares fit
of y on x over players with `min_decisions` or more decisions; a player's residual is how far above the line he is, and his
position-centred residual subtracts the mean residual of his position (his most frequent role) among those players.
Player-seasons get residuals from the same pooled line, for the season-to-season persistence. Players appear as hashes only.
"""
import numpy as np
import pandas as pd

from lowblock.analysis.identity import hashed
from lowblock.config import ANALYSIS
from lowblock.prices import q


def _per(g):
    return g.agg(n=("ql", "size"), nf=("qbf", "count"), x=("ql", "mean"), y=("qbf", "mean"))


def _most_frequent(D, col):
    return D.groupby("pid")[col].agg(lambda s: s.value_counts().index[0])


def risk_reward(X):
    """X: one row per decision (season, pid, role2_match, team_id, k, filtered and the option values).
    Returns the eligible players (n, FILTERED n, x, y, role, club, residual, position-centred residual), the line, and the
    player-seasons (n, x, y, role, residual and position-centred residual from the pooled line)."""
    k, ar = X.k.to_numpy(int), np.arange(len(X))
    D = pd.DataFrame({"season": X.season.astype(str).to_numpy(), "pid": X.pid.to_numpy(), "role": X.role2_match.to_numpy(), "team_id": X.team_id.to_numpy(),
                      "ql": 100 * q(X, "pt")[ar, k], "qbf": np.where(X.filtered.to_numpy(bool), 100 * q(X, "pb")[ar, k], np.nan)})
    D = D[D.pid.notna()]
    role = _most_frequent(D, "role")
    E = _per(D.groupby("pid")).reset_index()
    E = E[E.n >= ANALYSIS.min_decisions].copy()
    slope, icpt = np.polyfit(E.x.to_numpy(float), E.y.to_numpy(float), 1)
    line = {"players": int(len(E)), "intercept": float(icpt), "slope": float(slope), "pearson r": float(np.corrcoef(E.x, E.y)[0, 1])}
    E["role"], E["club"] = E.pid.map(role), hashed(E.pid.map(_most_frequent(D, "team_id")), "club")
    E["residual"] = E.y - (icpt + slope * E.x)
    pm = E.groupby("role").residual.mean()
    E["position-centred"] = E.residual - E.role.map(pm)
    US = _per(D.groupby(["season", "pid"])).reset_index()
    US["role"] = US.pid.map(role)
    US["residual"] = US.y - (icpt + slope * US.x)
    US["position-centred"] = US.residual - US.role.map(pm)
    E["player"], US["player"] = hashed(E.pid, "player"), hashed(US.pid, "player")
    return E.drop(columns="pid"), line, US.drop(columns="pid")
