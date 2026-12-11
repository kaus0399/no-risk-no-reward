"""Does a measure persist from one season to the next (Appendix B.4, Table B3)?

A unit (a club or a player) gives one pair for each two consecutive seasons it appears in. Both sides of the pairs are ranked
within their season transition (ranks scaled to (0, 1)), and the persistence is one correlation of the pooled ranks: a
Spearman correlation pooled over transitions. Its interval resamples whole units, each drawn unit bringing all of its pairs,
because one club's pairs are not independent; the ranks stay those of the full sample. The interval that resamples single
pairs is given beside it.

Within a season, the split half asks the same of a unit's odd against its even matches; the Spearman-Brown formula turns that
correlation into the matches needed for a target reliability.
"""
import numpy as np
import pandas as pd
from scipy.stats import rankdata

from lowblock.analysis import bootstrap as B
from lowblock.config import ANALYSIS, DEFAULT

TEAM_MEASURES = ("forcing share %", "model risk", "model break chance", "observed lost per 100", "observed breaks per 100", "take-up %", "execution")


def pct_rank(v, by):
    """Rank within each group as (rank - 0.5) / n; NaN stays NaN and is not counted."""
    v, by = np.asarray(v, float), np.asarray(by)
    o = np.full(len(v), np.nan)
    for g in np.unique(by):
        m = (by == g) & np.isfinite(v)
        if m.any():
            o[m] = (rankdata(v[m]) - 0.5) / m.sum()
    return o


def pearson(a, b):
    a, b = a - a.mean(), b - b.mean()
    den = np.sqrt((a ** 2).sum() * (b ** 2).sum())
    return float((a * b).sum() / den) if den > 0 else np.nan


def season_pairs(U, unit, min_n=0, cfg=DEFAULT):
    """U: one row per (season, unit) with n (decisions) and measures. Units with at least min_n decisions in seasons s and s+1
    give one row per pair, columns suffixed _a (season s) and _b (season s+1), and the transition 's -> s+1'."""
    U = U[U.n >= min_n].copy()
    U["sn"] = U.season.astype(str).map({s: i for i, s in enumerate(cfg.seasons.all)})
    a, b = U.add_suffix("_a"), U.assign(sn=U.sn - 1).add_suffix("_b")
    P = a.merge(b, left_on=[f"{unit}_a", "sn_a"], right_on=[f"{unit}_b", "sn_b"])
    P["transition"] = P.season_a.astype(str) + " -> " + P.season_b.astype(str)
    return P


def _resampled(a, b, by, units, cfg):
    """The pooled Spearman with its pair resamples and its whole-unit resamples."""
    a, b = np.asarray(a, float), np.asarray(b, float)
    ok = np.isfinite(a) & np.isfinite(b)
    ra, rb = pct_rank(np.where(ok, a, np.nan), by)[ok], pct_rank(np.where(ok, b, np.nan), by)[ok]
    n = int(ok.sum())
    pairs = np.random.default_rng(cfg.bootstrap.seed).integers(0, n, (cfg.bootstrap.n, n))
    uc, ui = np.unique(np.asarray(units)[ok].astype(str), return_inverse=True)
    members = [np.flatnonzero(ui == i) for i in range(len(uc))]
    rng = np.random.default_rng(cfg.bootstrap.seed)
    whole = np.empty(cfg.bootstrap.n)
    for r in range(cfg.bootstrap.n):
        ix = np.concatenate([members[i] for i in rng.integers(0, len(uc), len(uc))])
        whole[r] = pearson(ra[ix], rb[ix])
    return {"rho": pearson(ra, rb), "pairs": n, "units": len(uc), "pair 95%": B.interval([pearson(ra[i], rb[i]) for i in pairs]),
            "unit 95%": B.interval(whole)}, whole


def persistence(a, b, by, units, cfg=DEFAULT):
    """Season-to-season persistence of a measure: pooled Spearman (by = the pairs' transition), with its pair-resampled and its
    whole-unit 95% intervals."""
    return _resampled(a, b, by, units, cfg)[0]


def matches_needed(r):
    """Spearman-Brown: matches needed for `target_reliability` from a split-half correlation r over `half_matches` matches;
    NaN (not reached) when r <= 0 or when more than a season's matches would be needed."""
    m, t = ANALYSIS.half_matches, ANALYSIS.target_reliability
    n = m * t * (1 - r) / (r * (1 - t)) if r > 0 else np.nan
    return float(n) if n <= ANALYSIS.season_matches else np.nan


def split_half(v_odd, v_even, season, units, cfg=DEFAULT):
    """Within-season split half: the pooled Spearman of each unit-season's odd-match against its even-match value (ranks within
    season), its intervals, and the matches needed for the target reliability with its whole-unit interval. A resample where
    it is not reached counts as needing more than any number, so a bound that falls among those is NaN (not reached)."""
    r, whole = _resampled(v_odd, v_even, season, units, cfg)
    need = np.array([matches_needed(x) for x in whole])
    with np.errstate(invalid="ignore"):
        bounds = np.percentile(np.where(np.isnan(need), np.inf, need), ANALYSIS.interval)
    return r | {"matches needed": matches_needed(r["rho"]), "matches needed, unit 95%": [float(b) if np.isfinite(b) else np.nan for b in bounds]}


def table_b3(U, US, odd_even, cfg=DEFAULT):
    """The season-to-season rows the package computes for Table B3: each team measure over the team-seasons U (units: clubs),
    the players' risk for reward over the player-seasons US (residual and position-centred, `min_season_decisions` in both
    seasons; units: players), and the teams' attack xG split half (odd_even: odd / even matches per team-season)."""
    rows = []
    for m in TEAM_MEASURES:
        P = season_pairs(U.rename(columns={"decisions": "n"})[["season", "team", "n", m]], "team", cfg=cfg)
        rows.append({"measure": f"teams: {m}"} | persistence(P[m + "_a"], P[m + "_b"], P.transition, P.team_a, cfg))
    for m in ("residual", "position-centred"):
        P = season_pairs(US[["season", "player", "n", m]], "player", ANALYSIS.min_season_decisions, cfg)
        rows.append({"measure": f"players: risk for reward, {m}"} | persistence(P[m + "_a"], P[m + "_b"], P.transition, P.player_a, cfg))
    oe = odd_even
    rows.append({"measure": "teams: attack xG per 100, odd v even matches (split half)"} | split_half(oe[True], oe[False], oe.index.get_level_values(0), oe.index.get_level_values(1), cfg))
    return pd.DataFrame(rows)
