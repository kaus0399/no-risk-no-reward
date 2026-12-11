"""The price of each option against keeping the ball, and the moments when an option is 'on' (Sections 4.1.1 and 4.1.2).

The price of option a (equation 4) is the mean of 100 (Q_a - Q_recycle) over its own decisions D_a: those where the model gives
a at least `propensity.support_floor` (2%) chance of being chosen, P(a | s) >= 0.02. It is the extra balls lost, clean breaks
and shot value per 100 decisions if a were played instead of a recycle at the same moments, at moments where a is realistic.
Losing the ball and shot value are read on every decision of D_a, the clean break on its FILTERED decisions only (those where
a clean break is still possible).

A zone is too thin to price an option when some fold's training seasons hold fewer than `prices.thin_min` decisions that
played it from there. The pooled price of an option averages over D_a in the zones where it is priced (Section 4.1.1); the
grid gives it zone by zone (Figure 4). The same prices taken over every decision, whatever P(a | s), are given beside them
(Appendix F).

An option is 'on' when its clean-break value is above the `prices.on_percentile` percentile of the same value over the other
seasons' decisions in the sample. 'On' is read on one sample throughout (on_sample: FILTERED decisions against a compact
block): the on buckets, the pooled take-up, Table 2 and the team take-up.

Tables hold one row per decision with: season, zone (0-3), filtered, turnover, brk, k (the option played) and the option
values pt_a, pb_a, xg_a and the propensity p_a (a = 0..8: lose, clean break, shot value, P(a | s)).
"""
import numpy as np
import pandas as pd

from lowblock.config import DEFAULT, ON, OPTIONS, ZONES

RECYCLE = OPTIONS.index(DEFAULT.prices.reference)
IN_BEHIND = OPTIONS.index("in behind")


def q(X, head):
    """[n, 9] option values of one head: 'pt' lose the ball, 'pb' clean break, 'ps' shot, 'xg' shot value."""
    return X[[f"{head}_{a}" for a in range(len(OPTIONS))]].to_numpy(float)


def priced_cells(zone, option, season, cfg=DEFAULT):
    """priced [4 zones, 9 options] and the table behind it: for each cell, the fewest decisions that played the option from the
    zone in any fold's training seasons (every season but the one the fold holds out), and whether that is too thin to price."""
    zone, option, season = np.asarray(zone, int), np.asarray(option, int), np.asarray(season).astype(str)
    nz, no = len(ZONES), len(OPTIONS)
    fewest = np.full((nz, no), np.iinfo(np.int64).max)
    for s in cfg.seasons.all:
        m = season != s
        fewest = np.minimum(fewest, np.bincount(zone[m] * no + option[m], minlength=nz * no).reshape(nz, no))
    priced = fewest >= cfg.prices.thin_min
    table = pd.DataFrame([{"zone": ZONES[z], "option": OPTIONS[a], "fewest training decisions": int(fewest[z, a]), "priced": bool(priced[z, a])}
                          for z in range(nz) for a in range(no)])
    return priced, table


def support(X, cfg=DEFAULT):
    """[n, 9]: the option is in support at the decision, P(a | s) >= the support floor (the propensity read as float64)."""
    return X[[f"p_{a}" for a in range(len(OPTIONS))]].to_numpy(np.float64) >= cfg.propensity.support_floor


def _differences(X):
    """Per decision and option: 100 (Q_a - Q_recycle) for losing the ball, a clean break and shot value."""
    return {name: 100 * (Q - Q[:, [RECYCLE]]) for name, Q in (("lose", q(X, "pt")), ("break", q(X, "pb")), ("xG", q(X, "xg")))}


def _mean(v, m):
    return float(v[m].mean()) if m.any() else None


def zone_prices(X, priced, in_support=True):
    """The price grid (Figure 4): one row per zone and option over D_a (in_support) or over every decision (Appendix F); a thin
    cell is computed but marked not priced."""
    f, zn = X.filtered.to_numpy(bool), X.zone.to_numpy(int)
    S = support(X) if in_support else np.ones((len(X), len(OPTIONS)), bool)
    d = _differences(X)
    rows = []
    for z, zname in enumerate(ZONES):
        for a, o in enumerate(OPTIONS):
            m = (zn == z) & S[:, a]
            rows.append({"zone": zname, "option": o, "priced": bool(priced[z, a]), "decisions": int(m.sum()), "FILTERED decisions": int((m & f).sum()),
                         "lose per 100": _mean(d["lose"][:, a], m), "break per 100": _mean(d["break"][:, a], m & f), "xG per 100": _mean(d["xG"][:, a], m)})
    return pd.DataFrame(rows)


def pooled_prices(X, priced):
    """Each option's pooled price over the zones where it is priced: over D_a (in support: the paper's prices, Section 4.1.1)
    and over every decision (Appendix F), with the decisions behind each."""
    f, zn = X.filtered.to_numpy(bool), X.zone.to_numpy(int)
    S = support(X)
    d = _differences(X)
    rows = []
    for a, o in enumerate(OPTIONS):
        r = {"option": o, "priced zones": ", ".join(ZONES[z] for z in range(len(ZONES)) if priced[z, a]) or "none"}
        for name, m in (("in support", priced[zn, a] & S[:, a]), ("every decision", priced[zn, a])):
            r |= {f"{name}: lose": _mean(d["lose"][:, a], m), f"{name}: break": _mean(d["break"][:, a], m & f), f"{name}: xG": _mean(d["xG"][:, a], m),
                  f"{name}: decisions": int(m.sum())}
        rows.append(r)
    return pd.DataFrame(rows)


def raw_against_price(X, option, reference=RECYCLE):
    """Per zone: the raw rates of the decisions that played `option` and of those that played `reference` (lost per 100 on every
    decision, clean breaks per 100 on FILTERED ones), beside the option's adjusted price against the reference (Section 4.1.1)."""
    f, zn, k = X.filtered.to_numpy(bool), X.zone.to_numpy(int), X.k.to_numpy(int)
    lost, brk = X.turnover.to_numpy(float), X.brk.to_numpy(float)
    PT, PB = q(X, "pt"), q(X, "pb")
    rows = []
    for z in range(len(ZONES)):
        r = {"zone": ZONES[z]}
        for a in (option, reference):
            m = (zn == z) & (k == a)
            r |= {f"{OPTIONS[a]} played: decisions": int(m.sum()), f"{OPTIONS[a]} played: lost per 100": float(100 * lost[m].mean()),
                  f"{OPTIONS[a]} played: clean breaks per 100 (FILTERED)": float(100 * np.nanmean(brk[m & f]))}
        m = zn == z
        r |= {f"{OPTIONS[option]} price: lose per 100": float(100 * np.mean(PT[m, option] - PT[m, reference])),
              f"{OPTIONS[option]} price: break per 100 (FILTERED)": float(100 * np.mean(PB[m & f, option] - PB[m & f, reference]))}
        rows.append(r)
    return pd.DataFrame(rows)


def on_flags(PB, season, sample, cfg=DEFAULT):
    """on [n, 9]: decision in the sample whose clean-break value for the option is above the cut, where the cut for a season is
    the `prices.on_percentile` percentile of that value over the sample's decisions of the other seasons. Also the cuts."""
    season, sample = np.asarray(season).astype(str), np.asarray(sample, bool)
    on = np.zeros(PB.shape, bool)
    cuts = []
    for s in cfg.seasons.all:
        for a in range(PB.shape[1]):
            c = float(np.percentile(PB[sample & (season != s), a], cfg.prices.on_percentile))
            on[:, a] |= (season == s) & (PB[:, a] > c)
            cuts.append({"held-out season": s, "option": OPTIONS[a], "cut per 100": 100 * c})
    return on & sample[:, None], pd.DataFrame(cuts)


def on_sample(X):
    """The one sample 'on' is read on: FILTERED decisions against a compact block."""
    return X.compact.to_numpy(bool) & X.filtered.to_numpy(bool)


def on(X, cfg=DEFAULT):
    """The on flags [n, 9] on the one sample (on_sample), and their cuts."""
    return on_flags(q(X, "pb"), X.season, on_sample(X), cfg)


def on_moments(X, on, sample):
    """Section 4.1.2 on the sample: clean breaks per 100 when in behind was played while on and while not on; when an on option
    (in behind or carry, config.ON) was played, when one was on but not played, and when neither was on; and the take-up, the
    share of on moments in which an on option was played."""
    k, brk = X.k.to_numpy(int), X.brk.to_numpy(float)
    sample = np.asarray(sample, bool)
    either = np.logical_or.reduce([on[:, a] for a in ON])
    taken = np.logical_or.reduce([on[:, a] & (k == a) for a in ON])
    played = k == IN_BEHIND
    return {"in behind played while on: breaks per 100": float(100 * np.nanmean(brk[played & on[:, IN_BEHIND]])),
            "in behind played while not on: breaks per 100": float(100 * np.nanmean(brk[played & sample & ~on[:, IN_BEHIND]])),
            "on option played: breaks per 100": float(100 * np.nanmean(brk[taken])),
            "on but not played: breaks per 100": float(100 * np.nanmean(brk[either & ~taken])),
            "neither on: breaks per 100": float(100 * np.nanmean(brk[sample & ~either])),
            "on moments": int(either.sum()), "on moments taken": int(taken.sum()), "take-up %": float(100 * taken.sum() / either.sum())}
