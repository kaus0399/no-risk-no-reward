"""Where the data are. No private path is written here: the data root comes from the LOWBLOCK_DATA_ROOT environment variable.

The data root holds the raw data (one folder per season and match) and a `derived/` folder. Every table the package reads under
derived/ is written by one of its own stages; INPUTS names each by what it holds and says which stage writes it. A stage's
outputs carry its run's tag (the command's <tag>): `{run}` in INPUTS is the tag of the run being read, from the LOWBLOCK_RUN
environment variable (default `full`). `{group}` is filled by the reader with one of GROUPS (config.Population.groups).
Everything the package writes goes under `derived/`; io.out refuses a name that already exists, so nothing is overwritten.
Stages: population build (scripts/run_population.py build) -> option typing (run_labels.py types) -> population decide
(run_population.py decide) -> windows (run_windows.py windows: the windows and the attack context) -> labels and links
(run_labels.py labels, links) -> window tables (run_windows.py tables) -> training windows (run_windows.py tiles) -> the graph
(run_train.py) -> embed (run_embed.py) -> heads (run_heads.py) -> analyses. The outputs from the windows stage on carry no run
tag; the windows, tables, tiles, train, embed and per-match credit stages skip a match or fold whose files exist (so they
resume), and the other stages refuse to overwrite: move earlier outputs aside before a stage is run for another run.
"""
import os
from pathlib import Path

from lowblock.config import POPULATION

OUTPUT_PREFIX = ""
RUN_DEFAULT = "full"

# logical name -> file or folder under derived/ (the stage that writes it)
INPUTS = {
    # population build
    "population": "population_{run}",                       # the build's folder: offsets, attacks, readout, actions, candidates, measures, shots, roles
    "attacks": "population_{run}/attacks.parquet",          # each attack: team, period, possession, set frame, t_set, t_end
    "shots": "population_{run}/shots.parquet",              # shots with their tracking-clock time, xG, penalty and goal
    # option typing
    "attempts": "types_{run}/attempts.parquet",             # every typed attempt with its history flags (prev_between, since_rec)
    "patterns": "types_{run}/patterns.parquet",             # pattern_B per attempt: the decide step's patterns
    # population decide
    "frame_table": "decisions_{run}/frame_table.parquet",   # the decision frame (frame_shift), the passer's slot (onb), the data-error measures
    "actions": "decisions_{run}/merged.parquet",            # every action left after carry absorption and the dribble merge: the windows' actions
    # labels and links
    "decisions": "labels_{run}/decisions.parquet",          # one row per decision: keys, identity, timing, context, option, zone, outcomes
    "labels": "labels_{run}/labels.parquet",                # the option labels (k_f3B) and outcomes per decision
    "geometry": "labels_{run}/geometry.parquet",            # block geometry at the strike: seam gap, line spacing, shift lag, compact
    "targets_td": "labels_{run}/targets_td.parquet",        # realised possession net xG (Section 4.1.4)
    "next_team": "labels_{run}/attacks.parquet",            # each attack: who has the ball after it ends (a team id), whether it is the opponent
    "pass_links": "links_{run}/pass_links.parquet",         # per pass: the off-ball run it was aimed at (run_pid, the runner's provider id)
    # windows (run_windows.py windows, then tables)
    "windows": "windows",                                   # per match: the 101 model frames up to the strike, 23 nodes x 6 features
    "window_labels": "window_labels",                       # per match: population and context validity, outcome labels (tables pass)
    "frames_after": "frames_after",                         # per match: the 101 model frames from the strike on
    "slots": "slots",                                       # per match: who and which role is in each slot at the strike, the strike frame
    "receiver_labels": "receiver_labels.parquet",           # per decision: passer's slot, recipient slot, named target slot, rows
    "attack_context": "attack_context.parquet",             # each attack with a window: its first action, own-possession start t_ctx, span
    # training the graph (run_windows.py tiles, then run_train.py)
    "tiles": "tiles",                                       # per match: the graph's training windows (every frame of every attack, labelled once)
    "tile_labels": "tile_labels",                           # per match: the tiles' validity and outcome labels
    "graphs": "graphs",                                     # the graph of each fold: fold_<held-out season>/graph.pt
}
GROUPS = tuple(g for g, _ in POPULATION.groups)    # the data groups the {group} files are split by (a key value: the windows' file names hash it)


def data_root() -> Path:
    root = os.environ.get("LOWBLOCK_DATA_ROOT")
    if not root:
        raise RuntimeError("set LOWBLOCK_DATA_ROOT to the folder that holds the raw data and derived/")
    return Path(root)


def derived() -> Path:
    return data_root() / "derived"


def run_tag() -> str:
    """The tag of the run whose outputs are read (LOWBLOCK_RUN, default RUN_DEFAULT)."""
    return os.environ.get("LOWBLOCK_RUN", RUN_DEFAULT)


def inp(name: str) -> Path:
    """Path of a named input table or folder of the run being read; a `{group}` in it is left for the reader to fill."""
    return derived() / INPUTS[name].replace("{run}", run_tag())


def out(name: str) -> Path:
    """Path of an output; refuses to overwrite."""
    p = derived() / f"{OUTPUT_PREFIX}{name}"
    if p.exists():
        raise FileExistsError(f"{p} exists: outputs are never overwritten")
    return p


def graph_path(held_out: str) -> Path:
    """The graph of the fold that holds `held_out` out (written by scripts/run_train.py)."""
    return inp("graphs") / f"fold_{held_out}" / "graph.pt"
