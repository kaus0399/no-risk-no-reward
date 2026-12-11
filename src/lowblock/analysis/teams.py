"""Teams: what each club plays against the block and what it gets for its risk (Section 4.3.1, Figure 5, Table B3).

One row per attacking team-season:
- forcing share %: the share of decisions that played a forcing option (config.FORCE);
- model risk: the mean chance of losing the ball of the option played (Q_lose x 100, every decision);
- model break chance: the mean clean-break chance of the option played (Q_break x 100, FILTERED decisions);
- observed lost per 100 (every decision) and observed breaks per 100 (FILTERED decisions);
- take-up %: the share of on moments (in behind or carry on, on the one 'on' sample: prices.on, FILTERED decisions
  against a compact block) where an on option was played;
- execution: observed breaks per 100 minus the model break chance.
The risk-and-reward line is the least-squares fit of observed breaks per 100 on model risk, one point per team-season, with a
slope interval from resampling team-seasons. Clubs appear as hashes only.
"""
import numpy as np
import pandas as pd

from lowblock.analysis import bootstrap as B
from lowblock.analysis.identity import hashed
from lowblock.config import DEFAULT, FORCE, ON
from lowblock.prices import q


def team_seasons(X, on):
    """X: one row per decision (season, team_id, k, filtered, turnover, brk and the option values); on [n, 9]: the on flags
    (prices.on)."""
    n, k, f = len(X), X.k.to_numpy(int), X.filtered.to_numpy(bool)
    ar = np.arange(n)
    either = np.logical_or.reduce([on[:, a] for a in ON])
    taken = np.logical_or.reduce([on[:, a] & (k == a) for a in ON])
    df = pd.DataFrame({"season": X.season.astype(str).to_numpy(), "team_id": X.team_id.to_numpy(), "n": 1, "nf": f.astype(int), "force": np.isin(k, FORCE).astype(float),
                       "qlost": q(X, "pt")[ar, k], "qbreak_f": np.where(f, q(X, "pb")[ar, k], 0.0), "lost": X.turnover.to_numpy(float),
                       "brk_f": np.where(f, np.nan_to_num(X.brk.to_numpy(float)), 0.0), "either": either.astype(int), "taken": taken.astype(int)})
    U = df.groupby(["season", "team_id"]).sum().reset_index()
    U = pd.DataFrame({"team": hashed(U.team_id, "club"), "season": U.season, "decisions": U.n, "FILTERED decisions": U.nf,
                      "forcing share %": 100 * U.force / U.n, "model risk": 100 * U.qlost / U.n, "model break chance": 100 * U.qbreak_f / U.nf,
                      "observed lost per 100": 100 * U.lost / U.n, "observed breaks per 100": 100 * U.brk_f / U.nf,
                      "take-up %": 100 * U.taken / U.either, "on moments": U.either})
    U["execution"] = U["observed breaks per 100"] - U["model break chance"]
    return U


def odd_even(X):
    """Per team-season (rows) the attack xG per 100 decisions in its odd and in its even league fixtures (columns True / False),
    for the within-season split half; clubs hashed."""
    g = X.assign(team=hashed(X.team_id, "club")).groupby(["season", "team", "odd"]).xg.agg(["sum", "size"])
    return (100 * g["sum"] / g["size"]).unstack(-1)


def risk_reward(U, cfg=DEFAULT):
    """The least-squares line of observed breaks per 100 on model risk over team-seasons, its slope interval (team-seasons
    resampled) and each team-season's place against it."""
    x, y = U["model risk"].to_numpy(float), U["observed breaks per 100"].to_numpy(float)
    b, a = np.polyfit(x, y, 1)
    rng = np.random.default_rng(cfg.bootstrap.seed)
    slopes = [np.polyfit(x[i], y[i], 1)[0] for i in rng.integers(0, len(x), (cfg.bootstrap.n, len(x)))]
    r = float(np.corrcoef(x, y)[0, 1])
    V = U.assign(fitted=a + b * x, residual=y - (a + b * x))
    V["residual rank (1 = furthest above)"] = V.residual.rank(ascending=False, method="first").astype(int)
    fit = {"team-seasons": int(len(U)), "intercept": float(a), "slope (breaks per 100 per point of risk)": float(b), "slope 95%": B.interval(slopes),
           "pearson r": r, "R squared": r * r, "residual sd": float(V.residual.std(ddof=1))}
    return fit, V
