<div align="center">
  <h1>No Risk, No Reward</h1>
  <p><strong>Pricing Attacking Options Against the Set Low Block in Soccer with a Graph Transformer</strong></p>
</div>

Source code for the paper *No Risk, No Reward: Pricing Attacking Options Against the Set Low Block in Soccer with a Graph
Transformer*. The paper is under review and not yet released; a link will be added here when it is.

<p align="center">
  <img src="img/attack.gif" width="90%" />
</p>
<p align="center"><em>One attack against a set low block, read by the model at every decision as it unfolds.</em></p>

<br>

## Introduction

Against a set low block, every attacking choice is a trade between risk and reward. A ball in behind can break the block
or give the ball away; a recycle keeps the ball but rarely opens anything. Most models that value actions score only the
action that was played, with risk and reward folded into one number.

This repository values every common option at the moment a player plays the ball, with the risk of losing the ball kept
apart from the reward of a clean break or a shot. A spatiotemporal graph transformer reads the ball and all 22 players over
the last 9.6 s of tracking. Small heads on its summary of the moment give:

- **Q(s, a):** the chance of losing the ball, of a clean break and the shot value if option *a* is played now;
- **P(a | s):** how likely each option is to be chosen;
- **V(s) = Σ P(a | s) Q(s, a):** the value of the moment, the options weighted by how likely each is;
- who receives the next pass and whether it arrives.

Each option is then priced against a simple recycle at the same moments.

<p align="center">
  <img src="img/overview.png" width="80%" />
</p>
<p align="center"><em>How the model is trained on what happened (top) and used to value every option at a moment (bottom).</em></p>

<br>

## Quick start

With Python 3.11 or later:

```
pip install -e .            # numpy, pandas, pyarrow, scipy, scikit-learn, torch
pip install -e ".[dev]"     # adds pytest
pytest                      # synthetic data only, no match data needed
```

Then, with your own data in the format below, run the stages in order:

```
export LOWBLOCK_DATA_ROOT=/path/to/your/data
python scripts/run_population.py build full            # 1. set low blocks, attacks, actions, candidate decisions
python scripts/run_labels.py types full                # 2. the option pattern of every candidate
python scripts/run_population.py decide full --patterns types_full/patterns.parquet
                                                       # 3. the decisions
python scripts/run_windows.py windows                  # 4. the model's inputs: a window of tracking for every action
python scripts/run_labels.py labels full               # 5. option labels and outcomes ...
python scripts/run_labels.py links full                #    ... and the pass-to-run links
python scripts/run_windows.py tables                   # 6. window labels, player slots, receiver labels
python scripts/run_windows.py tiles                    # 7. the graph's training windows
python scripts/run_train.py --device cuda              # 8. train the graph, one fold per held-out season
python scripts/run_embed.py --device cuda              # 9. the graph's reading of every decision
python scripts/run_heads.py                            # 10. the heads: Q, P, V, receiver and completion
python scripts/run_analysis.py full                    # 11. prices, validation and the analyses of the paper
python scripts/run_control.py                          # 12. frames between decisions and build-up curves
python scripts/run_credits.py outlet                   # 13. player credits: safe outlet ...
python scripts/run_credits.py shapley --device cuda    #     ... clean break ...
python scripts/run_credits.py positioning --device cuda   # ... positioning ...
python scripts/run_credits.py collect                  #     ... and their tables
```

Every script reads `LOWBLOCK_DATA_ROOT` and writes under `<data root>/derived/`; its docstring lists its inputs, outputs
and options. Stages 1 to 3 and 5 name their run with a tag (`full` above), and stage 11 names its output folder with one;
the stages in between read the run named by the `LOWBLOCK_RUN` environment variable (default `full`). Stages 4, 6 to 9 and
the clean-break and positioning credits skip a match or fold whose files already exist, so a stopped run resumes; the
other stages refuse to overwrite an existing output. `--device` takes `cpu`, `cuda` or `mps`.
`scripts/run_teams.py` and `scripts/run_drawn_move.py` rerun the team analyses and the drawn-move check of stage 11 on
their own, under a new tag.

<br>

## Data

The tracking and event data behind the paper are proprietary and cannot be released, and this repository contains no
match data, derived tables or trained weights. The code can be applied to any other dataset prepared in the same format:
tracking data with the fields of [kloppy](https://kloppy.pysport.org)'s tracking model, and event data with StatsBomb's
event fields, which cover the core of [SPADL](https://socceraction.readthedocs.io/en/latest/documentation/spadl/spadl.html)
(Decroos et al., 2019) plus possession number, pass height and shot xG.

Each match has its own folder:

```
<data root>/<season>/<match>/
    match_metadata.json
    tracking/tracking.parquet
    statsbomb/events.csv
    statsbomb/team_stats.csv
    statsbomb/player_positions.csv
```

Every field the code reads, and the optional inputs, are listed in [`docs/DATA.md`](docs/DATA.md). The seasons, one
leave-one-season-out fold each, are set in `src/lowblock/config.py` (`Seasons.all`, `Population.groups` and
`Credits.shapley_seasons`, which must agree).

<br>

## Method in detail

<details>
<summary><strong>1. Set low blocks, decisions and options (stages 1 to 3 and 5; paper Section 3.2, Appendix A)</strong></summary>

A block is a **set low block** when its three deepest outfield defenders average within 25 m of their goal line, eight or
more of its outfield players are behind the ball, and the shape has held for 3 s of open play at 11 v 11. A **decision** is
a pass, cross or carry made while its attack lasts and the deepest three stay within 25 m (`lowblock.low_block`,
`lowblock.population`).

Each decision is typed as one of nine options (`lowblock.options`): recycle, switch, round the outside, pocket, lay-off,
carry, in behind, low cross and lofted cross. Crosses keep the event data's cross flag and are split by pass height.
Passes and carries are typed by where the ball goes relative to the block's back and midfield lines, found by splitting its
defenders at the largest gap in depth. A failed pass is typed by where it ended, unless it was clearly aimed beyond the
back line.

The outcomes (`lowblock.outcomes`, `lowblock.targets`):

- **Lost ball:** the opponent wins the ball within 5 s, with no shot in between.
- **Clean break:** within 5 s an attacker has the ball under control (within 2 m of it, nearer than any opponent, the ball
  below 2 m) in the box or behind the back line. It is read only when the ball starts outside the box and in front of the
  back line.
- **Shot value:** the expected goals of the shots our team takes before the attack ends.
</details>

<details>
<summary><strong>2. The graph transformer (stages 4 and 6 to 9; paper Section 3.3, Appendix B.1)</strong></summary>

<p align="center">
  <img src="img/model.png" width="85%" />
</p>

Each 5 Hz frame is a graph of the ball and the 22 players, every node linked to every other, with edge features from their
relative positions and speeds (`lowblock.model`). Three edge-aware attention layers mix the nodes of a frame; a readout
turns the frame into 128 numbers; two causal transformer layers mix the frames of the last 9.6 s.

The graph is trained in stage 8 (`lowblock.train`) on every frame of every attack, each labelled once by the training
windows of stage 7 (`lowblock.spans.tiles`), with one fold per held-out season: four seasons train and the fifth is
scored. A self-test before and after training checks that later frames never move earlier outputs and that the model
cannot read its place in the window.
</details>

<details>
<summary><strong>3. The heads: Q, P, V, receiver and completion (stage 10; paper Section 3.3)</strong></summary>

Small heads on the graph's 128 numbers at each decision (`lowblock.heads`) give each option's value Q(s, a) for the
three outcomes (the mean of five seeds), how likely each option is, P(a | s), who receives the next pass and whether it is
completed. The value of the moment is V(s) = Σ P(a | s) Q(s, a) over the options possible at that moment, so it always lies
inside their range.

<p align="center">
  <img src="img/moment.png" width="80%" />
</p>
<p align="center"><em>One decision in the half-space: the realistic options, the moment's value V and each option's value Q.</em></p>
</details>

<details>
<summary><strong>4. Prices against a recycle (stage 11; paper Section 4.1.1)</strong></summary>

An option's price is the mean, over the decisions where it has at least a 2% chance of being chosen, of its value minus a
recycle's at the same moment, per 100 decisions (`lowblock.prices`, equation 4 of the paper). An option is priced in a zone
when the training seasons hold enough decisions that played it from there. The same prices over every decision are written
beside them (paper Appendix F).

<p align="center">
  <img src="img/prices.png" width="85%" />
</p>
</details>

<details>
<summary><strong>5. Validation and baselines (stages 11 and 12; paper Section 3.4, Appendix E)</strong></summary>

`lowblock.analysis.validation` scores the values on every held-out season: AUC, expected calibration error and
calibration slope for each outcome, and the reliability of the ball in behind's rating. `lowblock.baselines` fits three
gradient-boosted baselines that never see the graph: ball only, context, and hand-built tracking features.
`lowblock.control` reads the model on the frames between decisions, while an attacker has the ball under control.
</details>

<details>
<summary><strong>6. Analyses (stage 11; paper Sections 4.1 to 4.4)</strong></summary>

- when an option is "on" and how often teams take it (`lowblock.prices`);
- release timing (`lowblock.analysis.release`);
- forcing the play against keeping the ball, in net xG (`lowblock.analysis.patience`);
- coached patterns of play (`lowblock.analysis.patterns`);
- teams and players (`lowblock.analysis.teams`, `lowblock.analysis.players`);
- what lasts from one season to the next (`lowblock.analysis.persistence`);
- the drawn-move check, valuing a move drawn on a frame (`lowblock.analysis.drawn_move`).

Teams and players appear in the outputs only as hashes (`lowblock.analysis.identity`).
</details>

<details>
<summary><strong>7. Player credits (stage 13; paper Section 4.3.2, Appendix B.3)</strong></summary>

- **Safe outlet** (`lowblock.credits`): the chance that the next pass goes to a player and is completed.
- **Clean break** (`lowblock.shapley`): a player's Shapley share of the moment's chance of a clean break, with the
  players outside a coalition moved to the places typical of their roles.
- **Positioning** (`lowblock.positioning`): the moment's value with the player where he stands, minus its value with him
  moved to the position and speed typical of his role in that zone.

Each credit is per 100 decisions with the player on the pitch, against the average for his role.
</details>

<br>

## Results

On five Premier League seasons, 2021/22 to 2025/26, each season valued by a model trained on the other four.

| Model (AUC, five seasons pooled) | Lost ball | Clean break | Shot |
|---|---|---|---|
| Graph transformer | 0.782 | 0.851 | 0.621 |
| Gradient boosting on hand-built tracking features | 0.724 | 0.799 | 0.610 |
| Ball only | 0.675 | 0.752 | – |

Against a recycle at the same moments, per 100 decisions, the ball in behind is valued at 16 more lost balls and 37 more
clean breaks, the pass into the pocket at 17 more and 12 more, and the carry at 7 fewer and 13 more. When the model rated a
ball in behind as "on" and it was played, it broke a compact block 84 times in 100, against 56 at other moments.

<p align="center">
  <img src="img/attack_cards.png" width="85%" />
</p>
<p align="center"><em>The attack at the top of this page at six of its eleven decisions, each with the moment's chances and the option table.</em></p>

<br>

## Tests

```
pytest
```

The tests build small synthetic matches in code. They check that each step runs and behaves as specified: hand-traced
cases for the block, the options, the labels and the windows; the graph's causality; training, the heads and the
analyses end to end on synthetic inputs. They do not reproduce the paper's results, which need the full tracking and
event data.

<br>

## Repository layout

```
src/lowblock/            the package: data reading, low blocks, options, labels, the model, training, heads, prices
src/lowblock/analysis/   validation and the analyses of the paper
scripts/                 one script per pipeline stage
tests/                   tests on synthetic data
docs/DATA.md             the input data format
img/                     figures for this page
```

<br>

## License

MIT. See [LICENSE](LICENSE).
