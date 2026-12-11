# Input data format

The code reads one folder per match under a data root, set with the `LOWBLOCK_DATA_ROOT` environment variable:

```
<data root>/
    <season>/<match>/
        match_metadata.json
        tracking/tracking.parquet
        statsbomb/events.csv
        statsbomb/team_stats.csv
        statsbomb/player_positions.csv
    vendor/                      optional, see below
    derived/                     everything the pipeline writes
```

Season folders are named like `20242025`. The seasons are set in `src/lowblock/config.py`, in three places that must agree:
`Seasons.all` (one leave-one-season-out fold per season), `Population.groups` (every season in exactly one group; decision ids
are numbered within a group) and `Credits.shapley_seasons` (the seasons the clean-break credit is read on). Player and team ids must be the same in the tracking and the event files.

## match_metadata.json

| Field | Meaning |
|---|---|
| `sb_match_id` | the match id used in the event data |
| `match_date` | the date of the match |
| `home_team_sb_id`, `away_team_sb_id` | the two team ids |
| `pitch_length`, `pitch_width` | in metres |
| `direction_by_period` | for each period, `true` if the home team attacks towards +x |

## tracking/tracking.parquet

One row per object (each player and the ball) per frame, at 25 Hz; the code reads every fifth frame (5 Hz). The fields are
those of kloppy's tracking model with the ids of the event data.

| Column | Meaning |
|---|---|
| `frame_idx` | the frame number |
| `period` | 1 or 2 |
| `game_clock` | seconds into the period |
| `live` | whether the ball is in play |
| `last_touch` | `home` or `away`: the team last on the ball |
| `home_away_ball` | `home`, `away` or `ball` |
| `is_team_in_possession` | whether the row's team has the ball |
| `team_statsbomb_id`, `player_statsbomb_id` | the event data's team and player ids (empty for the ball) |
| `player_position` | the player's position; `Goalkeeper` marks the goalkeepers |
| `x`, `y`, `z` | metres, origin at the centre spot; `z` is the ball's height |

A file may hold every frame or only the frames when the ball is in play; both are read.

## statsbomb/events.csv

Event data with StatsBomb's event fields, flattened to one column per field. This covers the core fields of SPADL plus
possession number, pass height, the cross and cut-back flags and shot xG. A column missing from a file is read as missing.

`index`, `period`, `timestamp` (`HH:MM:SS.mmm` from the start of the period), `minute`, `second`, `type_name`, `possession`,
`possession_team_id`, `play_pattern_name`, `team_id`, `player_id`, `location_x`, `location_y`, `pass_end_location_x`,
`pass_end_location_y`, `carry_end_location_x`, `carry_end_location_y`, `duration`, `pass_outcome_name`,
`pass_recipient_id`, `pass_cross`, `pass_cut_back`, `pass_height_name`, `pass_type_name`, `shot_type_name`,
`shot_outcome_name`, `shot_statsbomb_xg`, `foul_committed_card_name`, `bad_behaviour_card_name`,
`substitution_replacement_id`, `dribble_outcome_name`.

Event times are aligned with the tracking clock automatically (`lowblock.sync`).

## statsbomb/team_stats.csv

`team_id`, `team_match_np_xg`, `team_match_np_xg_conceded`: each team's non-penalty xG for and against in the match.

## statsbomb/player_positions.csv

One row per player per spell in a position: `player_statsbomb_id`, `position_group`, `versatility_position_group`,
`player_position_name`, `player_position_from_period`, `player_position_from_s`, `player_position_to_period`,
`player_position_to_s`, `player_position_end_reason`, `did_start_match`, `seconds_in_position`.

## Optional inputs under vendor/

Without these the pipeline still runs; the steps that use them say so in their output.

- `vendor/impect_events/<season>.parquet`: a second event provider's events (`sb_match_id`, `sb_team_id`, `period_id`,
  `game_time_in_sec`, `action_type`, `action`), used only to type some failed passes as crosses.
- `vendor/skillcorner_off_ball_runs/<season>.parquet` and `vendor/_maps/skillcorner_player_map_<season>.parquet`: the
  tracking provider's off-ball runs and its player ids mapped to the event data's (`sb_match_id`, `sc_player_id`,
  `sb_player_id`), used to link passes to the runs they were played for. The run columns are listed in
  `lowblock.links.RUN_COLUMNS`.
