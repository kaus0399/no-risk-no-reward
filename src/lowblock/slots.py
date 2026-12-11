"""The slot table: who is in each slot at the strike, with his role and side at that moment (read by lowblock.credits).

A decision's slots are its window's (lowblock.tracking.windows: the first eleven attacking and the first eleven defending
players on the tape at the strike, in provider-id order); a slot's player is his provider id, -1 when the slot is empty.
A player's role and side at a moment come from the lineup file, stint by stint (one stint = one position):
  - who is on when follows lowblock.context's rule (config.context): a player comes on at kick-off if he started, else at
    his substitution (else his first stint's start), and goes off at his substitution, else at a sending-off, else never; a
    stint ends where his next one starts; every stint with time left on the pitch is kept (not only the first);
  - role: one of lowblock.credits.ROLES, the position group named by config.context.roles, a central midfielder split into
    holding and centre midfielders by his position name, a wing-back by his versatility position; -1 when the group has none;
  - side: -1 left, 0 centre, +1 right, from the position name's first word.
A moment no stint covers gives role -1 and side NO_SIDE.
"""
import numpy as np
import pandas as pd

from lowblock.config import CONTEXT
from lowblock.credits import ROLES

NO_SIDE = 9


def stints(path, c=CONTEXT):
    """The match's stints (path: its folder): pid, on, off (period x period_scale_s + seconds into the period), role, lat."""
    cols = ["player_statsbomb_id", "position_group", "versatility_position_group", "player_position_name", "player_position_from_period", "player_position_from_s",
            "player_position_to_period", "player_position_to_s", "player_position_end_reason", "did_start_match"]
    d = pd.read_csv(path / "statsbomb" / "player_positions.csv", usecols=cols)
    d = d[d.player_position_from_period.notna()].copy()

    def clock(p, s):
        return p * c.period_scale_s + s - np.where(p == 2, c.second_half_s, 0)
    d["on"], d["to"] = clock(d.player_position_from_period, d.player_position_from_s), clock(d.player_position_to_period, d.player_position_to_s)
    e = pd.read_csv(path / "statsbomb" / "events.csv", usecols=["period", "minute", "second", "type_name", "player_id", "substitution_replacement_id"], low_memory=False)
    e = e[e.type_name.eq("Substitution")]
    t = clock(e.period, e.minute * 60 + e.second)
    t_off = dict(zip(e.player_id.dropna().astype(int), t[e.player_id.notna()]))
    t_on = dict(zip(e.substitution_replacement_id.dropna().astype(int), t[e.substitution_replacement_id.notna()]))
    d = d.sort_values(["player_statsbomb_id", "on"])
    g = d.groupby("player_statsbomb_id")
    d["nx"] = g.on.shift(-1)
    first, last = g.cumcount().eq(0), d.nx.isna()
    p = d.player_statsbomb_id.astype(int)
    start = np.where(d.did_start_match.astype(bool), 0.0, p.map(t_on).fillna(g.on.transform("min")))
    sent = d.player_position_end_reason.isin(c.sent_off) & last
    sent_t = d.to.where(sent).groupby(d.player_statsbomb_id).transform("max")
    end = p.map(t_off).fillna(sent_t).fillna(c.never_off_s)
    d["off"] = np.minimum(np.where(last, end, d.nx), end)
    d["on"] = np.maximum(np.where(first, start, d.on), start)
    d = d[d.off > d.on]
    r = d.position_group.map(dict(c.roles))
    v, pn = d.versatility_position_group.astype(str), d.player_position_name.astype(str)
    r2 = np.select([r.eq(c.central) & pn.str.contains(c.holding_word), r.eq(c.central), v.isin(c.wing_backs)], list(c.roles2), r.fillna(""))
    rix = {name: i for i, name in enumerate(ROLES)}
    return pd.DataFrame({"pid": d.player_statsbomb_id.astype(int).to_numpy(), "on": d.on.to_numpy(float), "off": d.off.to_numpy(float), "role": [rix.get(x, -1) for x in r2],
                         "lat": np.select([pn.str.startswith("Left"), pn.str.startswith("Right")], [-1, 1], 0)})


def roles_at(St, pid, tc):
    """Role and side of the players pid [n, 22] (provider ids, -1 empty) at clock tc [n] (stints' clock), from stints St:
    the first stint covering that moment; -1 and NO_SIDE where none does."""
    role, lat = np.full(pid.shape, -1, np.int8), np.full(pid.shape, NO_SIDE, np.int8)
    by = {int(k): (v.on.to_numpy(), v.off.to_numpy(), v.role.to_numpy(), v.lat.to_numpy()) for k, v in St.groupby("pid")}
    for (i, s), p in np.ndenumerate(pid):
        z = by.get(int(p))
        if z is None:
            continue
        hit = np.where((z[0] <= tc[i]) & (tc[i] < z[1]))[0]
        if len(hit):
            role[i, s], lat[i, s] = z[2][hit[0]], z[3][hit[0]]
    return role, lat


def table(M, w, path, per, t, c=CONTEXT):
    """The slot table of decisions in periods per [n] at period clock t [n] (seconds), from their windows w (tracking.windows):
    slot_pid, slot_role, slot_lat [n, 22]."""
    sl = w["sl"]
    slot_pid = np.where(sl >= 0, M["pids"][np.clip(sl, 0, None)], -1)
    role, lat = roles_at(stints(path, c), slot_pid, np.asarray(per, float) * c.period_scale_s + np.asarray(t, float))
    return {"slot_pid": slot_pid, "slot_role": role, "slot_lat": lat}
