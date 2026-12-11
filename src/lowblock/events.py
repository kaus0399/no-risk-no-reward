"""The event provider's events on the tracking clock, and the shots with their xG (config.events).

Events are read from statsbomb/events.csv. An event's own time t is its timestamp in seconds from the start of its period;
its tracking-clock time tt = t + its period's offset (lowblock.sync; 0 for a period without one). Events are ordered by
period, t and event index. dur = the event's duration, missing = 0, clipped to [0, max_duration_s].
Shots: every Shot event of the two halves (config.events.periods), at tt, with the provider's xG (missing = 0), and whether it
was a penalty and a goal.
The score at a time: a team's goals minus the other side's, counting goals (a shot with outcome Goal, or an Own Goal For
credited to the team it is recorded for) of earlier periods and of the same period strictly before that time.
"""
import numpy as np
import pandas as pd

from lowblock.config import EVENTS

COLUMNS = ["index", "period", "timestamp", "type_name", "possession", "possession_team_id", "play_pattern_name", "team_id", "player_id",
           "location_x", "location_y", "pass_end_location_x", "pass_end_location_y", "carry_end_location_x", "carry_end_location_y",
           "duration", "pass_outcome_name", "pass_recipient_id", "pass_cross", "pass_cut_back", "pass_height_name", "pass_type_name",
           "shot_type_name", "shot_outcome_name", "shot_statsbomb_xg", "foul_committed_card_name", "bad_behaviour_card_name",
           "minute", "second", "substitution_replacement_id", "dribble_outcome_name"]


def event_seconds(ts):
    """'HH:MM:SS.mmm' (from the start of the period) -> seconds."""
    parts = ts.astype(str).str.split(":", expand=True).astype(float)
    return parts[0] * 3600 + parts[1] * 60 + parts[2]


def read_events(path):
    """The match's events (COLUMNS; a column missing from the file is all missing) with the event clock t, in period, t,
    event-index order."""
    ev = pd.read_csv(path / "statsbomb" / "events.csv", low_memory=False, usecols=lambda c: c in COLUMNS)
    for c in COLUMNS:
        if c not in ev.columns:
            ev[c] = np.nan
    ev["t"] = event_seconds(ev.timestamp)
    return ev.sort_values(["period", "t", "index"]).reset_index(drop=True)


def on_clock(ev, offsets, ev_cfg=EVENTS):
    """Adds tt (tracking clock) and dur (clipped duration) to the events."""
    ev = ev.copy()
    ev["tt"] = ev.t + ev.period.map(offsets).fillna(0.0)
    ev["dur"] = ev.duration.fillna(0.0).clip(0, ev_cfg.max_duration_s)
    return ev


def shots(ev, sb_match_id, season, ev_cfg=EVENTS):
    """One row per shot of the two halves: sb_match_id, season, period, tt, team_id, xg, pen, goal (events on the tracking
    clock, lowblock.events.on_clock)."""
    sh = ev[ev.period.isin(ev_cfg.periods) & ev.type_name.eq("Shot")].sort_values(["period", "index"])
    return pd.DataFrame({"sb_match_id": int(sb_match_id), "season": str(season), "period": sh.period.to_numpy(int), "tt": sh.tt.to_numpy(float),
                         "team_id": sh.team_id.to_numpy(), "xg": sh.shot_statsbomb_xg.fillna(0).to_numpy(float),
                         "pen": (sh.shot_type_name == ev_cfg.penalty).to_numpy(), "goal": (sh.shot_outcome_name == ev_cfg.goal).to_numpy()})


def score(ev, team, period, t, ev_cfg=EVENTS):
    """The score (module notes) for teams team [n] at tracking-clock times t [n] of periods period [n]."""
    g = ev[(ev.type_name.eq("Shot") & ev.shot_outcome_name.eq(ev_cfg.goal)) | ev.type_name.eq(ev_cfg.own_goal_for)]
    gp, gt, gteam = g.period.to_numpy(), g.tt.to_numpy(float), g.team_id.to_numpy()
    period, t, team = np.asarray(period)[:, None], np.asarray(t, float)[:, None], np.asarray(team)[:, None]
    before = (gp[None, :] < period) | ((gp[None, :] == period) & (gt[None, :] < t))
    mine = gteam[None, :] == team
    return (before & mine).sum(1) - (before & ~mine).sum(1)
