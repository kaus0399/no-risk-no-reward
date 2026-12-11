"""A decision's match context (config.context): the two teams' strength, the fixture's order and the player's role.

  - str_att, str_def: each team's non-penalty xG difference per match (the event provider's team match stats: non-penalty xG
    for minus against), averaged over its OTHER league matches of the season (the match itself left out); str_att is the
    attacking team's, str_def the defending team's.
  - odd: the match is the attacking team's 1st, 3rd, 5th, ... league fixture of the season, by date.
  - role2_match: the actor's role in the match's lineup file at his first stint on the pitch, named by config.context.roles
    (a central midfielder split into holding and centre midfielders by his position name; a wing-back by his versatility
    position); missing when the actor is not on the tape at the strike frame (as pid). A stint is kept when the match's
    substitution events leave it time on the pitch: a player comes on at kick-off if he started, else at his substitution
    (else his first stint's start); he goes off at his substitution, else at a sending-off (config.context.sent_off), else
    never; a stint ends where his next one starts. Times are period x period_scale_s + seconds into the period.
(The score at the start of the decision's low-block period, score_diff, is lowblock.population's.)
"""
import json

import numpy as np
import pandas as pd

from lowblock.config import CONTEXT


def team_rows(path, season):
    """One match's inputs: its teams' non-penalty xG difference (team_id, npxgd; none when the stats file does not hold the
    two teams) and its fixture (date, home, away)."""
    meta = json.loads((path / "match_metadata.json").read_text())
    mid = int(meta["sb_match_id"])
    t = pd.read_csv(path / "statsbomb" / "team_stats.csv", usecols=["team_id", "team_match_np_xg", "team_match_np_xg_conceded"])
    S = pd.DataFrame({"season": season, "sb_match_id": mid, "team_id": t.team_id.astype("int64"),
                      "npxgd": (t.team_match_np_xg - t.team_match_np_xg_conceded).astype(float)})
    F = pd.DataFrame([{"season": season, "sb_match_id": mid, "date": meta["match_date"], "home": int(meta["home_team_sb_id"]),
                       "away": int(meta["away_team_sb_id"])}])
    return (S if len(S) == 2 else S.iloc[:0]), F


def strength(S):
    """S: team_rows' strength rows of every match of the seasons, in match order. Returns season, sb_match_id, team_id, strength."""
    g = S.groupby(["season", "team_id"])
    n = g.npxgd.transform("size")
    return S.assign(strength=(g.npxgd.transform("sum") - S.npxgd) / (n - 1)).drop(columns="npxgd")


def fixture_order(F):
    """F: team_rows' fixture rows of every match of the seasons, in match order. Returns season, sb_match_id, team_id, order."""
    X = pd.concat([F.assign(team_id=F.home), F.assign(team_id=F.away)], ignore_index=True)
    X["order"] = X.groupby(["season", "team_id"]).date.rank(method="first").astype(int)
    return X[["season", "sb_match_id", "team_id", "order"]]


def lineup_roles(path, ev, c=CONTEXT):
    """The match's players with the role of their first kept stint: player_id, role2. ev: the match's events."""
    cols = ["player_statsbomb_id", "position_group", "versatility_position_group", "player_position_name", "player_position_from_period",
            "player_position_from_s", "player_position_to_period", "player_position_to_s", "player_position_end_reason", "did_start_match"]
    d = pd.read_csv(path / "statsbomb" / "player_positions.csv", usecols=cols)
    d = d[d.player_position_from_period.notna()].copy()

    def clock(p, s):
        return p * c.period_scale_s + s - np.where(p == 2, c.second_half_s, 0)
    d["on"] = clock(d.player_position_from_period, d.player_position_from_s)
    d["to"] = clock(d.player_position_to_period, d.player_position_to_s)
    e = ev[ev.type_name.eq("Substitution")].sort_values("index")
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
    d = d[d.off > d.on].drop_duplicates("player_statsbomb_id")
    role = d.position_group.map(dict(c.roles))
    central = role.eq(c.central)
    role2 = np.select([central & d.player_position_name.astype(str).str.contains(c.holding_word), central,
                       d.versatility_position_group.astype(str).isin(c.wing_backs)], list(c.roles2), role)
    return pd.DataFrame({"player_id": d.player_statsbomb_id.astype("int64").to_numpy(), "role2": role2})


def add(D, S, F, R):
    """D: the decisions (population.identity); S: strength(); F: fixture_order(); R: lineup_roles of every match with
    sb_match_id. Adds str_att, str_def, odd and role2_match."""
    D = D.merge(S.rename(columns={"strength": "str_att"}), on=["season", "sb_match_id", "team_id"], how="left", validate="many_to_one")
    D = D.merge(S.rename(columns={"strength": "str_def", "team_id": "opp_id"}), on=["season", "sb_match_id", "opp_id"], how="left", validate="many_to_one")
    D = D.merge(F, on=["season", "sb_match_id", "team_id"], how="left", validate="many_to_one")
    D["odd"] = D.pop("order") % 2 == 1
    on_tape = D.pid.notna()
    D = D.merge(R.rename(columns={"player_id": "player_id_r", "role2": "role2_match"}), left_on=["sb_match_id", "player_id"],
                right_on=["sb_match_id", "player_id_r"], how="left", validate="many_to_one").drop(columns="player_id_r")
    D.loc[~on_tape.to_numpy(), "role2_match"] = np.nan
    return D
