"""Realised possession net xG (Section 4.1.4), the target the patience comparison reads.

A possession is one team's decisions in one attack (season, match, period, team, possession), in time order (t_dec, then
event index). The reward r_k of decision k is our xG in (t_k, t_k+1]; for the last decision, in (t_K, t_end +
Outcomes.possession_tail_s] (shots on the tracking clock; an interval that ends before it starts has none). The realised
return is r_k + ... + r_K and net_real = the return minus the attack's counter xG (counter_xg, column opp_xg20): the provider
xG of the opponent's shots in its first possession among the period's events at or after t_end - Control.time_tol_s, up to
Outcomes.counter_window_s after the end.
"""
import numpy as np

from lowblock.config import CONTROL, DEFAULT

POSSESSION = ["season", "sb_match_id", "period", "team_id", "possession"]


def counter_xg(ev, attacks, cfg=DEFAULT):
    """opp_xg20 of each attack (attacks: period, opp_id, t_end; ev: the match's events on the tracking clock, in period, t,
    event-index order, with type_name, possession, possession_team_id, team_id, shot_statsbomb_xg)."""
    out = np.zeros(len(attacks))
    for i, a in enumerate(attacks.itertuples(index=False)):
        e = ev[(ev.period == a.period) & (ev.tt >= a.t_end - CONTROL.time_tol_s)]
        eb = e[e.possession_team_id == a.opp_id]
        if len(eb):
            pe = eb[eb.possession == eb.possession.iloc[0]]
            sh = pe[pe.type_name.eq("Shot") & (pe.team_id == a.opp_id) & (pe.tt <= a.t_end + cfg.outcomes.counter_window_s)]
            out[i] = float(sh.shot_statsbomb_xg.fillna(0).sum())
    return out


def _between(ix, key, a, b):
    """Sum of xG of the shots with clock in (a, b] (b below a: none)."""
    v = ix.get(key)
    if v is None:
        return np.zeros(len(a))
    b = np.maximum(a, b)
    return v[1][np.searchsorted(v[0], b, side="right")] - v[1][np.searchsorted(v[0], a, side="right")]


def realised(D, attacks, shots, cfg=DEFAULT):
    """D: decisions (POSSESSION, t_dec, ev_index and any key columns); attacks: POSSESSION, t_end, opp_xg20; shots:
    sb_match_id, period, team_id, tt, xg. Returns D's rows in possession order with r, ret_real, net_real and t_end."""
    T = D.merge(attacks[POSSESSION + ["t_end", "opp_xg20"]], on=POSSESSION, how="left", validate="many_to_one")
    assert T.t_end.notna().all(), "a decision has no attack row"
    T = T.sort_values(POSSESSION + ["t_dec", "ev_index"]).reset_index(drop=True)
    g = T.groupby(POSSESSION, sort=False)
    last = (g.cumcount() == g.t_dec.transform("size") - 1).to_numpy()
    t = T.t_dec.to_numpy(float)
    t_next = np.where(last, T.t_end.to_numpy(float) + cfg.outcomes.possession_tail_s, np.r_[t[1:], np.nan])
    ix = {}
    for k, s in shots.groupby(["sb_match_id", "period", "team_id"]):
        o = np.argsort(s.tt.to_numpy(), kind="stable")
        ix[k] = (s.tt.to_numpy(float)[o], np.r_[0.0, np.cumsum(s.xg.to_numpy(float)[o])])
    r = np.zeros(len(T))
    for k, idx in T.groupby(["sb_match_id", "period", "team_id"]).indices.items():
        r[idx] = _between(ix, k, t[idx], t_next[idx])
    T["r"] = r
    T["ret_real"] = T[::-1].groupby(POSSESSION, sort=False).r.cumsum()[::-1]
    T["net_real"] = T.ret_real - T.opp_xg20.astype(float)
    return T
