"""Whole-match bootstrap: the resampling weights and the rates read from them.

Decisions in one match are not independent, so every interval of a rate resamples whole matches, within their season. A
resample is a vector of match weights (how many times each match was drawn). A rate in a resample is the weighted sum of the
per-match numerators over the weighted sum of the per-match denominators, so no decision table is ever copied.
"""
import numpy as np
import pandas as pd

from lowblock.config import ANALYSIS, DEFAULT


def match_weights(match, season, cfg=DEFAULT):
    """mc [n]: each row's match index; W [resamples, matches]: how often each match is drawn (matches drawn within season)."""
    um, mc = np.unique(np.asarray(match), return_inverse=True)
    sea = pd.Series(np.asarray(season)).groupby(mc).first().to_numpy()
    rng = np.random.default_rng(cfg.bootstrap.seed)
    W = np.zeros((cfg.bootstrap.n, len(um)))
    for s in np.unique(sea):
        ix = np.where(sea == s)[0]
        W[:, ix] = rng.multinomial(len(ix), np.ones(len(ix)) / len(ix), cfg.bootstrap.n)
    return mc, W


def match_sums(mc, n_matches, cols):
    """Per-match sums of each [n] array in cols (NaN counts 0) -> [matches, len(cols)]."""
    return np.column_stack([np.bincount(mc, np.nan_to_num(np.asarray(c, float)), n_matches) for c in cols])


def interval(resamples):
    """The percentile interval of the finite resamples."""
    b = np.asarray(resamples, float)
    b = b[np.isfinite(b)]
    if not len(b):
        return [np.nan, np.nan]
    return [float(np.percentile(b, q)) for q in ANALYSIS.interval]


def rate(mc, W, num, den, scale=100.0):
    """scale x sum(num) / sum(den) over the rows, and the same in every resample. Rows where either is NaN count in neither."""
    num, den = np.asarray(num, float), np.asarray(den, float)
    ok = np.isfinite(num) & np.isfinite(den)
    S = match_sums(mc, W.shape[1], [np.where(ok, num, 0.0), np.where(ok, den, 0.0)])
    with np.errstate(invalid="ignore", divide="ignore"):
        return scale * S[:, 0].sum() / S[:, 1].sum(), scale * (W @ S[:, 0]) / (W @ S[:, 1])


def mean(mc, W, values, mask, scale=100.0):
    """scale x the mean of values over the rows in mask (NaN values left out), and the same in every resample."""
    v = np.asarray(values, float)
    m = np.asarray(mask, bool) & np.isfinite(v)
    return rate(mc, W, np.where(m, v, np.nan), np.where(m, 1.0, np.nan), scale)
