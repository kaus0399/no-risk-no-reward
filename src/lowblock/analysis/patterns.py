"""Coached patterns of play against the block (Section 4.2, Table 2, Appendix A.4).

A sequence is two or three adjacent decisions of one team in one possession, each within `pattern_gap_s` of the one before,
every step against a compact block. A pattern is a condition on its first step and the options played next:
- overload then switch: a wide overload at the first step, then a switch;
- pocket, lay-off, in behind;
- overload then a low cross struck within `cross_line_m` of the goal line;
- run beyond, then round the outside or pocket: a run beyond the ball at the first step;
- switch, then carry or in behind, the second step within `switch_window_s`;
- recycle, recycle, pocket;
and every two-step sequence, for reference. The wide overload and the run beyond the ball are flags of the geometry table.

A pattern is priced when it occurs `min_occurrences` times or more. Table 2 reads, at its final step, the model's chance of
losing the ball and of a clean break (FILTERED steps) for the option played, its shot value, and the share of final steps
where the option played was on. Each occurrence counts once, with whole-match intervals. By club (Section 4.2.1): how often
each priced pattern occurs per 100 decisions, and the observed minus the model's expected outcome at the final steps of its
priced patterns, pooled. In that pooled execution each decision counts once, even when it completes two priced patterns (a
pocket pass can end both "run beyond, then round the outside or pocket" and "recycle, recycle, pocket"); it still counts in
each pattern's own occurrences.
"""
import numpy as np
import pandas as pd

from lowblock.analysis import bootstrap as B
from lowblock.analysis.identity import hashed
from lowblock.config import ANALYSIS, OPTIONS
from lowblock.prices import q

SEQUENCE = ["group", "season", "sb_match_id", "period", "team_id", "possession"]
O = {name: OPTIONS.index(name) for name in OPTIONS}
RISKY = ("switch, then carry or in behind", "recycle, recycle, pocket")
SAFE = ("overload then switch",)


def find(X):
    """Sort X by possession and time; return the order and, per pattern, the first and final steps of each occurrence (as
    positions in the sorted order)."""
    o = X.sort_values(SEQUENCE + ["t_dec", "attempt_id"]).index.to_numpy()
    s = X.loc[o].reset_index(drop=True)
    n = len(s)
    t, k = s.t_dec.to_numpy(float), s.k.to_numpy(int)
    same = np.r_[(s[SEQUENCE].to_numpy()[1:] == s[SEQUENCE].to_numpy()[:-1]).all(1), False]
    gap = np.r_[t[1:] - t[:-1], np.inf]
    comp = s.compact.to_numpy(bool)
    nx1 = np.where(same & (gap > 0) & (gap <= ANALYSIS.pattern_gap_s), np.arange(n) + 1, -1)
    n1 = np.clip(nx1, 0, n - 1)
    nx2 = np.where((nx1 >= 0) & (nx1[n1] >= 0), nx1[n1], -1)
    n2 = np.clip(nx2, 0, n - 1)
    two = comp & (nx1 >= 0) & comp[n1]
    three = two & (nx2 >= 0) & comp[n2]
    wo, run, bd = s.wide_overload.to_numpy(bool), s.lap_run.to_numpy(bool), s.bd.to_numpy(float)
    k1, k2 = k[n1], k[n2]
    first = {"overload then switch": (two & wo & (k1 == O["switch"]), 1),
             "pocket, lay-off, in behind": (three & (k == O["pocket"]) & (k1 == O["lay-off"]) & (k2 == O["in behind"]), 2),
             "overload then low cross near the line": (two & wo & (k1 == O["low cross"]) & (bd[n1] <= ANALYSIS.cross_line_m), 1),
             "run beyond, then round the outside or pocket": (two & run & np.isin(k1, (O["round the outside"], O["pocket"])), 1),
             "switch, then carry or in behind": (two & (k == O["switch"]) & np.isin(k1, (O["carry"], O["in behind"])) & (gap <= ANALYSIS.switch_window_s), 1),
             "recycle, recycle, pocket": (three & (k == O["recycle"]) & (k1 == O["recycle"]) & (k2 == O["pocket"]), 2),
             "all two-step sequences": (two, 1)}
    found = {}
    for name, (m, steps) in first.items():
        fi = np.where(m)[0]
        found[name] = (fi, nx1[fi] if steps == 1 else nx2[fi])
    return o, found


def _rate(mc, W, at, values, ok=None, scale=100.0):
    """Mean of values over the occurrences, each counted in the match of its row `at` (a pattern lies in one possession), with
    its whole-match resamples."""
    ok = np.ones(len(at), bool) if ok is None else ok
    num, den = np.zeros(len(mc)), np.zeros(len(mc))
    np.add.at(num, at[ok], values[ok])
    np.add.at(den, at[ok], 1.0)
    return B.rate(mc, W, num, den, scale)


def table2(X, on, mc, W):
    """Table 2. on [n, 9]: the on flags (compact, FILTERED sample); mc, W: the whole-match resamples of X's rows."""
    o, found = find(X)
    s = X.loc[o].reset_index(drop=True)
    mcs, k, ar = mc[o], s.k.to_numpy(int), np.arange(len(s))
    f = s.filtered.to_numpy(bool)
    lose, brk, xg = q(s, "pt")[ar, k], np.nan_to_num(q(s, "pb")[ar, k]), q(s, "xg")[ar, k]
    rated_on = on[o][ar, k].astype(float)
    rows = []
    for name, (fi, la) in found.items():
        r = {"pattern": name, "occurrences": int(len(fi)), "priced": len(fi) >= ANALYSIS.min_occurrences}
        if r["priced"]:
            fl = f[la]
            for col, vals, ok, scale in (("lose the ball %", lose, None, 100.0), ("clean break % (FILTERED)", brk, fl, 100.0),
                                         ("shot value, xG per 100", xg, None, 100.0), ("rated on % (FILTERED)", rated_on, fl, 100.0)):
                pt, bs = _rate(mcs, W, fi, vals[la], ok, scale)
                r |= {col: float(pt), f"{col} 95%": B.interval(bs)}
            r["final steps FILTERED"] = int(fl.sum())
        rows.append(r)
    return pd.DataFrame(rows)


def by_club(X, mc, W):
    """Section 4.2.1, five seasons pooled per club: occurrences of each priced pattern per 100 decisions, the risky and the safe
    patterns per 100, and at the priced patterns' final steps (each decision once) the observed minus the model's expected
    lost balls and clean breaks (FILTERED) per 100, with whole-match intervals. Clubs are hashed."""
    o, found = find(X)
    s = X.loc[o].reset_index(drop=True)
    mcs, k, ar = mc[o], s.k.to_numpy(int), np.arange(len(s))
    f, team, season = s.filtered.to_numpy(bool), s.team_id.to_numpy(), s.season.astype(str).to_numpy()
    lost_gap = s.turnover.to_numpy(float) - q(s, "pt")[ar, k]
    brk_gap = s.brk.to_numpy(float) - q(s, "pb")[ar, k]
    priced = [nm for nm, (fi, _) in found.items() if nm != "all two-step sequences" and len(fi) >= ANALYSIS.min_occurrences]
    clubs = pd.unique(team)
    decisions = pd.Series(team).value_counts()
    seasons = pd.Series(season).groupby(team).nunique()
    R = pd.DataFrame({"club": hashed(clubs, "club"), "seasons": seasons.reindex(clubs).to_numpy(), "decisions": decisions.reindex(clubs).to_numpy()})
    for nm in priced:
        c = pd.Series(team[found[nm][0]]).value_counts().reindex(clubs, fill_value=0).to_numpy()
        R[f"{nm}: occurrences"], R[f"{nm}: per 100 decisions"] = c, 100 * c / R.decisions
    R["risky per 100 decisions"] = 100 * sum(R[f"{nm}: occurrences"] for nm in RISKY if nm in priced) / R.decisions
    R["safe per 100 decisions"] = 100 * sum(R[f"{nm}: occurrences"] for nm in SAFE if nm in priced) / R.decisions
    R["ranked"] = R.seasons >= ANALYSIS.club_min_seasons
    la_all = np.unique(np.concatenate([found[nm][1] for nm in priced]))      # each final-step decision once
    ex = []
    for c in clubs:
        la = la_all[team[la_all] == c]
        fl = f[la]
        pl, bl = _rate(mcs, W, la, lost_gap[la])
        pb, bb = _rate(mcs, W, la, np.nan_to_num(brk_gap[la]), fl)
        per_season = pd.Series(season[la]).value_counts()
        ex.append({"final steps": int(len(la)), "final steps FILTERED": int(fl.sum()), "lost: observed minus expected per 100": float(pl), "lost 95%": B.interval(bl),
                   "clean breaks: observed minus expected per 100": float(pb), "clean breaks 95%": B.interval(bb),
                   "club-seasons with enough final steps": int((per_season >= ANALYSIS.club_season_min_steps).sum())})
    return pd.concat([R, pd.DataFrame(ex)], axis=1), {nm: 100 * len(found[nm][0]) / len(X) for nm in priced}
