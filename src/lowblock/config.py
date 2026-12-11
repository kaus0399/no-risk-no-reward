"""Every threshold the pipeline uses, in one place, with the reason it has its value. Each rule has one setting."""
from dataclasses import dataclass, field


@dataclass(frozen=True)
class Seasons:
    all: tuple = ("20212022", "20222023", "20232024", "20242025", "20252026")   # one leave-one-season-out fold per season


@dataclass(frozen=True)
class Frames:
    hz: int = 5                      # the model reads tracking at 5 Hz
    dt: float = 0.2                  # seconds between model frames
    window: int = 101                # model frames kept before (and including) the strike frame
    after: int = 101                 # model frames kept from the strike frame on
    lookback_per_layer: int = 25     # K: frames each of the graph's two time layers looks back
    nodes: int = 23                  # node 0 the ball, 1-11 the attacking slots, 12-22 the defending slots
    features: int = 6                # position (2), causal velocity (2), causal acceleration (2)

    @property
    def graph_frames(self) -> int:
        """Frames the graph reads to value one decision: 2 (K - 1) + 1 = 49 (9.6 s)."""
        return 2 * (self.lookback_per_layer - 1) + 1


@dataclass(frozen=True)
class StepBack:
    """The decision frame of a pass or cross. The model must value the moment before the ball leaves."""
    leave_speed_ms: float = 3.0      # the ball is leaving when the ball-to-passer gap grows faster than this
    max_rows: int = 2                # step back at most two model frames (0.4 s); still leaving at the second row = flagged


@dataclass(frozen=True)
class DataErrors:
    """Decisions dropped as data errors."""
    passer_far_m: float = 20.0       # the passer this far from the ball at the decision frame is a slot or tracking error
    # flagged step-backs (StepBack.max_rows) are also dropped: the ball left earlier than the earliest frame allowed


@dataclass(frozen=True)
class Outcomes:
    horizon_s: float = 5.0           # a lost ball and a clean break count within 5 s of the decision
    box_depth_m: float = 16.5        # penalty-box depth from the goal line
    box_half_width_m: float = 20.16  # penalty-box half width
    counter_window_s: float = 20.0   # the opponent's xG counted after an attack ends (Section 4.1.4)
    possession_tail_s: float = 1.0   # our shots up to 1 s after an attack's end still count to it (Section 4.1.4)


@dataclass(frozen=True)
class Aim:
    """Failed passes typed by their aim, used for the recycle -> in behind relabel."""
    window_s: float = 0.4            # exit speed and direction over the first 0.4 s after the tracked release
    blocked_move_m: float = 1.0      # the ball moved less than this in the window: blocked, aim unknown
    blocked_turn_deg: float = 45.0   # or turned more than this between the window's two 0.2 s steps
    decel_t_s: tuple = (0.8, 3.0)    # completed ground passes received this long after release fit the deceleration
    gravity: float = 9.81            # lofted passes land after a drag-free flight
    runner_cone_deg: float = 15.0    # an intended runner lies within 15 degrees of the exit direction ...
    runner_min_dist_m: float = 2.0   # ... at least 2 m from the release point ...
    runner_tau_s: tuple = (0.2, 4.0) # ... and is reached by the ball within 0.2-4.0 s
    runner_vmax_ms: float = 10.0     # cap on a projected player's speed
    runner_reach_m: float = 2.0      # the runner is used if no farther than the stopping distance + 2 m
    line_margin_m: float = 2.0       # an end must clear a defensive line by 2 m to count as beyond it


@dataclass(frozen=True)
class Carries:
    """Carries stopped by the opponent keep the carry label."""
    short_s: float = 1.0             # a carry shorter than 1 s that ends with the opponent winning the ball


@dataclass(frozen=True)
class Heads:
    """The small heads trained on the frozen graph's 128 numbers (state, option, receiver, completion)."""
    hidden: int = 128
    dropout: float = 0.2
    lr: float = 1e-3
    weight_decay: float = 0.01
    batch: int = 512
    patience: int = 6                # passes without a better validation loss before stopping
    max_epochs: int = 60
    seeds: tuple = (2, 3, 4, 5, 6)   # five seeds; an option's value is the mean of the five
    val_hash_mod: int = 10           # validation = the training seasons' matches whose file-name hash is 0 mod 10


@dataclass(frozen=True)
class Receiver:
    max_ball_acc: float = 5.0        # decisions with the ball already struck (acceleration >= 5 m/s2) are left out


@dataclass(frozen=True)
class Propensity:
    """P(option | the moment): multinomial logistic regression on the 128 numbers. The moment's value V is the sum over the
    options of P x the option's value."""
    C: float = 1.0
    max_iter: int = 2000
    support_floor: float = 0.02      # an option with P below this at a moment is outside support


@dataclass(frozen=True)
class Prices:
    reference: str = "recycle"       # prices are differences from keeping the ball (recycle)
    thin_min: int = 200              # an option is priced in a zone only with >= 200 training decisions in every fold
    on_percentile: float = 90.0      # "on" = clean-break value above the other seasons' 90th percentile


@dataclass(frozen=True)
class Bootstrap:
    n: int = 1000
    seed: int = 26


@dataclass(frozen=True)
class Patience:
    """Section 4.1.4: forcing against keeping, by situation."""
    block_cut_percentile: float = 200.0 / 3   # a block measure above the other seasons' 66.67th percentile = pulled out
    balance_bins: int = 10                     # like for like: ten equal-count bins of V within a group


@dataclass(frozen=True)
class Precision:
    """Refits move pooled prices and take-up by about 1 per 100, so they are printed as whole numbers."""
    price_decimals: int = 0
    moment_decimals: int = 0


@dataclass(frozen=True)
class LowBlock:
    """The set low block and the attack against it: one rule for every season."""
    deep3_max_m: float = 25.0        # the deepest three outfield defenders average within 25 m of the goal line, along the length
    goal_side_min: int = 8           # at least 8 outfield defenders strictly closer to the goal centre than the ball
    hold_frames: int = 15            # 2.8 s first to last at 5 Hz (about 3 s)
    bridge_frames: int = 5           # breaks inside the run shorter than 5 frames (under 1 s) are bridged
    feed_jump_frames: int = 25       # a run is split where the provider's feed jumps by more than 25 frames
    set_piece_window_s: tuple = (0.2, 10.0)   # frames from 0.2 s before to 10 s after a corner or free kick are not open play
    restart_x_min: float = 80.0      # corner and free-kick possessions restarted at x >= 80 of the event grid's 120 are dropped
    dead_ball_end_s: float = 1.0     # an attack ends at the first dead-ball run of at least 1 s (5 frames at 5 Hz), or at the
    end_pad_s: float = 0.2           # first feed jump of more than feed_jump_frames, plus 0.2 s
    event_tolerance_s: float = 1.0   # events up to 1 s after an attack's end still belong to it
    still_low_m: float = 25.0        # a decision counts while the deepest three are within 25 m at the decision second;
    #                                  releases before the block is set have no such second and are not decisions
    gk_label_share: float = 0.5      # a goalkeeper is labelled Goalkeeper in more than half of his labelled frames (tracking.read_match)


@dataclass(frozen=True)
class Sync:
    """Event clock to tracking clock, per period: the offset that best lines up pass starts with the live ball."""
    search_s: tuple = (-4.0, 2.0)    # offsets tried
    step_s: float = 0.04             # in steps of one provider frame
    min_live_frames: int = 100       # a period with fewer live 25 Hz ball frames gets no offset (its events keep their own clock)


@dataclass(frozen=True)
class Config:
    seasons: Seasons = field(default_factory=Seasons)
    low_block: LowBlock = field(default_factory=LowBlock)
    sync: Sync = field(default_factory=Sync)
    frames: Frames = field(default_factory=Frames)
    step_back: StepBack = field(default_factory=StepBack)
    data_errors: DataErrors = field(default_factory=DataErrors)
    outcomes: Outcomes = field(default_factory=Outcomes)
    aim: Aim = field(default_factory=Aim)
    carries: Carries = field(default_factory=Carries)
    heads: Heads = field(default_factory=Heads)
    receiver: Receiver = field(default_factory=Receiver)
    propensity: Propensity = field(default_factory=Propensity)
    prices: Prices = field(default_factory=Prices)
    bootstrap: Bootstrap = field(default_factory=Bootstrap)
    patience: Patience = field(default_factory=Patience)
    precision: Precision = field(default_factory=Precision)


DEFAULT = Config()
OPTIONS = ("recycle", "switch", "round the outside", "lay-off", "pocket", "carry", "in behind", "low cross", "lofted cross")
FORCE, KEEP = (4, 5, 6, 7, 8), (0, 1, 2, 3)    # forcing and keeping options (Section 4.1.4)
ZONES = ("deep", "central", "half-space", "wide")


@dataclass(frozen=True)
class Analysis:
    """The analysis layer (lowblock.analysis): outcomes, validation, release timing, 4.1.4, patterns, teams, players,
    persistence and the drawn-move check."""
    interval: tuple = (2.5, 97.5)            # every interval is the central 95% of its resamples
    ece_bins: int = 10                       # Table 1: calibration error over ten equal-count bins of the prediction
    outside_tol: float = 1e-12               # V counts as outside the options' Q range only beyond this numerical tolerance
    layoff_window_s: float = 2.0             # the lay-off is open only within 2 s of receiving a pass between the lines
    v_terciles: tuple = (100 / 3, 200 / 3)   # Section 4.1.4: V's tercile cuts, percentiles of the other four seasons' rows
    pattern_gap_s: float = 6.0               # a sequence: adjacent decisions of one possession, each within 6 s of the one before
    switch_window_s: float = 4.0             # "switch, then carry or in behind": the second step within 4 s of the switch
    cross_line_m: float = 10.0               # "overload then low cross": the cross struck within 10 m of the goal line
    min_occurrences: int = 200               # a pattern is priced (Table 2) with 200 or more occurrences
    club_min_seasons: int = 3                # clubs are ranked on patterns with 3 or more seasons
    club_season_min_steps: int = 50          # club-seasons with 50 or more pattern final steps are counted
    min_decisions: int = 300                 # players on the risk-and-reward line: 300+ decisions, five seasons pooled
    min_season_decisions: int = 150          # player-season persistence: 150+ decisions in both seasons
    half_matches: int = 19                   # split half: half of a season's 38 matches (Spearman-Brown's m)
    season_matches: int = 38                 # needing more matches than a season holds counts as not reached
    target_reliability: float = 0.50         # matches needed for a split-half reliability of 0.50
    drawn_gaps_s: tuple = (3.0, 2.0, 4.0)    # drawn-move pairs by the gap between the two strikes; 3.0 s is the main sample
    on_ball_m: float = 2.0                   # the first receiver counts as on the ball within 2 m of it
    drawn_bins: int = 10                     # equal-count bins for the drawn-move calibration gap
    release_window_s: float = 6.0            # Section 4.1.3: a release's history is the possession's decisions in the 6 s before it
    reliability_groups: int = 5              # the played option's rating checked in fifths of the rating (Appendix E)
    label_check_tol: float = 1e-4            # joined shots must give back the attack xG label within this


ANALYSIS = Analysis()
ON = (6, 5)    # in behind and carry: the options whose 'on' moments and take-up are read (Section 4.1.2)


@dataclass(frozen=True)
class Graph:
    """The graph (lowblock.model). A graph is saved with these values (scripts/run_train.py): another value cannot load it."""
    hidden: int = 96                 # node width in the spatial layers
    edge_hidden: int = 32            # width of an edge's embedding
    attention_heads: int = 4         # attention heads in the spatial and the temporal layers
    spatial_layers: int = 3          # edge-aware attention layers per frame
    width: int = 128                 # the 128 numbers: a frame's readout, and the temporal layers' width
    dropout: float = 0.1
    loss_frames: int = 51            # frames that carry a loss: the strike frame and the 10 s before it
    carrier_radius_m: float = 2.0    # the man on the ball: the attacker nearest the ball, if within 2 m of it
    line_defenders: int = 3          # the block's line in the graph's input: mean depth of the three deepest outfield defenders


@dataclass(frozen=True)
class GraphTraining:
    """Training the graph for one leave-one-season-out fold (lowblock.train); validation matches as for the heads (val_hash_mod)."""
    seed: int = 2
    max_epochs: int = 10             # passes over the training tiles at most
    batch: int = 48
    lr: float = 1e-3                 # the one-cycle schedule's peak learning rate
    warmup_share: float = 0.05       # share of the steps spent rising to the peak
    weight_decay: float = 0.01
    grad_clip: float = 1.0           # gradient norm clipped to 1
    head_weights: tuple = (1.0, 1.0, 0.5, 0.3, 0.1)   # lost, shot, attack xG, counter shot, counter xG: thin outputs count less
    patience: int = 2                # passes without a better validation loss before stopping
    min_delta: float = 1e-5          # a validation loss counts as better only by this much
    max_minutes: float = 240.0       # no new pass once 4 hours have passed
    flip_share: float = 0.5          # share of training windows mirrored left-right
    bf16: bool = True                # bfloat16 autocast where the device supports it (the paper's graphs were trained so)
    platt_min_rows: int = 50         # calibration needs at least 50 validation frames, else scale 1 and shift 0
    platt_lr: float = 0.5            # L-BFGS step for the calibration's scale and shift
    platt_max_iter: int = 200        # L-BFGS iterations for the calibration
    causal_tolerance: float = 1e-4   # self-test: frames beyond the look-back may move an output by less than this


@dataclass(frozen=True)
class HeadFit:
    """How every small head is fitted (lowblock.heads; Heads holds the sizes and the schedule)."""
    min_delta: float = 1e-5          # a validation loss counts as better only by this much
    lbfgs_lr: float = 0.5            # L-BFGS step for a head's temperature
    temperature_max_iter: int = 100  # L-BFGS iterations for a head's temperature
    eps_sd: float = 1e-6             # added to a spread before standardising by it
    cpu_threads: int = 6             # heads fitted with 6 CPU threads; another count can move the last digits


GRAPH, GRAPH_TRAINING, HEAD_FIT = Graph(), GraphTraining(), HeadFit()


@dataclass(frozen=True)
class Baselines:
    """Table 1's baselines (lowblock.baselines): gradient boosting that never sees the graph, one model per outcome and fold."""
    learning_rate: float = 0.05              # sklearn HistGradientBoosting for every baseline
    max_trees: int = 500                     # at most 500 trees; early stopping on the fold's validation matches
    random_state: int = 2
    logit_clip: float = 1e-7                 # probabilities clipped to [1e-7, 1 - 1e-7] before a logit
    loss_clip: float = 1e-6                  # and to [1e-6, 1 - 1e-6] in the log loss the temperature minimises
    log_temperature: tuple = (-2.0, 2.0)     # the temperature is searched as exp(t), t in [-2, 2]
    near_m: float = 5.0                      # hand-built: defenders within 5 m of the ball ...
    wider_m: float = 10.0                    # ... and within 10 m
    free_m: float = 3.0                      # an attacker ahead of the ball is free with no defender within 3 m


BASELINES = Baselines()


@dataclass(frozen=True)
class Control:
    """Control frames (lowblock.control, Section 3.4): an attacker has the ball under control between receiving and releasing it."""
    radius_m: float = 2.0                    # the controller: the attacking outfield player nearest the ball, within 2 m of it ...
    ball_height_m: float = 1.0               # ... the ball at 1 m or lower ...
    rel_speed_ms: float = 4.0                # ... and moving with him: the ball's speed relative to his under 4 m/s
    grid_frames: int = 2                     # scored every second frame (0.4 s) from a spell's first control frame
    release_snap_s: float = 0.5              # a release is timed at his own decision's strike when one is within 0.5 s of the event
    clock_window_s: float = 1.0              # event clock: decision-event pairs within 1 s of the decision table's own offset ...
    clock_min_pairs: int = 5                 # ... at least 5 of them, else the table's own offset is used
    time_tol_s: float = 0.05                 # tolerance on tracking-clock times (a frame is 0.2 s)
    shot_lead_s: float = 0.1                 # a shot of ours from 0.1 s before the frame on: the ball was not lost
    break_radius_m: float = 2.0              # a clean break on the tape: an attacker within 2 m of the ball, nearer than any opponent ...
    break_ball_height_m: float = 2.0         # ... the ball at 2 m or lower, in the box or beyond the block's line
    ttr_bins: tuple = (0.0, 0.5, 1.0, 2.0, float("inf"))   # time-to-release bins (s)
    auc_margin: float = 0.03                 # valid on control frames: AUC at least the decision frames' AUC minus 0.03 ...
    ece_bar: float = 0.03                    # ... and ECE at most 0.03
    slope_max_iter: int = 50                 # Newton steps for the calibration slope ...
    slope_tol: float = 1e-10                 # ... until a step moves it by less than this


@dataclass(frozen=True)
class Buildup:
    """Build-up curves (lowblock.buildup, Appendix C): the moment's values in the seconds before an option is played."""
    window_s: float = 5.0                    # control frames in the 5 s before the decision ...
    bin_s: float = 0.4                       # ... averaged per 0.4 s bin


@dataclass(frozen=True)
class Credits:
    """Player credits (lowblock.credits, lowblock.shapley; Section 4.3.2)."""
    min_decisions: int = 100                 # player-seasons with 100 or more decisions on the pitch (pairs and tables)
    shapley_orders: int = 64                 # random orders of a decision's players for one Shapley value
    shapley_seed: int = 26
    shapley_other_share: float = 0.2         # every first clean-break decision of a possession, and a random fifth of the others
    shapley_seasons: tuple = ("20242025", "20252026")   # the two seasons the clean-break credit is read on


CONTROL, BUILDUP, CREDITS = Control(), Buildup(), Credits()


@dataclass(frozen=True)
class Zones:
    """The ball's zone (ZONES, lowblock.pitch): deep, else central / half-space / wide by its distance from the centre line."""
    deep_m: float = 30.0                     # deep: more than 30 m from the goal line
    central_m: float = 10.0                  # central: within 10 m of the pitch's long axis
    half_space_m: float = 20.16              # half-space: within the penalty box's half width; wide beyond it


ZONE_RULE = Zones()


@dataclass(frozen=True)
class Typing:
    """The option typing (lowblock.options): the block at the action's start and the ordered rule list. A line is cleared by
    Aim.line_margin_m (2 m); the box is Outcomes' box."""
    min_line: int = 3                        # a defensive line has at least three players
    bank_players: int = 8                    # the banks: the block's eight deepest outfield players
    grid: tuple = (120.0, 80.0)              # the event provider's pitch grid (length, width)
    grid_box: tuple = (102.0, 18.0, 62.0)    # its penalty box: x from 102, y from 18 to 62
    switch_m: float = 20.0                   # a switch moves the ball 20 m or more across
    forward_m: float = 5.0                   # forward = 5 m or more of depth gained
    combination_s: float = 3.0               # one-two and third man: the next pass within 3 s of the reception
    set_s: float = 2.0                       # a lay-off (and the third man's set) within 2 s of the reception
    one_two_m: float = 3.0                   # the first passer is 3 m or more nearer goal when he gets the ball back
    between_s: float = 3.0                   # the actor received a pass between the banks within 3 s before his action
    bank_pad_m: float = 1.0                  # ... inside the banks' lateral range +- 1 m and the box's width
    drop_tolerance_s: float = 0.2            # a pass to a player making a named drop: struck 0.2 s before its start to 0.2 s after its end
    segment_min_m: float = 0.3               # a 0.2 s ball step shorter than this is left out of the turn test
    carry_frames: int = 5                    # a carry's direction: the carrier's displacement over its first second (5 frames)
    carry_horizon_s: float = 2.0             # its projected end: start + 2 x that displacement
    kinds: tuple = ("Pass", "Carry", "Dribble", "Shot")                 # the provider types that are typed
    names: tuple = (("keep", "recycle"), ("low_cross", "low cross"), ("cross_byline", "lofted cross"), ("cross_deep", "lofted cross"),
                    ("switch", "switch"), ("outside", "round the outside"), ("pocket", "pocket"), ("lay_off", "lay-off"),
                    ("behind_ground", "in behind"), ("over_top", "in behind"), ("carry_in", "carry"), ("carry_box", "carry"))
    #                                          the patterns with one of the nine options' names (OPTIONS); every other pattern has none


@dataclass(frozen=True)
class ImpectCross:
    """The second event provider's cross type (lowblock.options.cross_relabel; an optional input)."""
    lags_s: tuple = (-6.0, 6.0, 0.5)         # one clock shift per match half, tried from -6 to +6 s in 0.5 s steps ...
    pair_s: float = 0.6                      # ... the one that pairs most of the actions with an event of their team and kind within 0.6 s
    tolerance_s: float = 2.0                 # a pass's own event: the nearest PASS of its team within 2 s after the shift
    periods: tuple = (1, 2)
    second_half_s: float = 10000.0           # the provider's game clock starts the second half at 10,000 s
    kinds: tuple = (("pass", "PASS"), ("cross", "PASS"), ("carry", "DRIBBLE"), ("take-on", "DRIBBLE"), ("shot", "SHOT"))
    crosses: tuple = (("LOW_CROSS", "low cross"), ("HIGH_CROSS", "lofted cross"))


@dataclass(frozen=True)
class DropRuns:
    """Off-ball runs named 'drop' (lowblock.runs): a pass to a player dropping off the line is typed apart (Typing)."""
    pre_s: float = 10.0                      # frames from up to 10 s before the block set, while the attacking team has the ball ...
    pre_gap_frames: int = 25                 # ... stopping at a feed gap over 25 provider frames ...
    pre_miss_frames: int = 5                 # ... or 5 frames in a row without the attacking team in possession
    min_frames: int = 10                     # attacks read over fewer than 10 frames have no runs
    speed_ms: tuple = (3.0, 4.0)             # a run: 3 m/s or faster throughout, with 5 or more frames at 4 m/s or faster ...
    fast_frames: int = 5
    min_move_m: float = 5.0                  # ... and 5 m or more between its first and last position
    on_ball_m: float = 2.0                   # off the ball: within 2 m of the ball in at most 40% of its frames
    on_ball_share: float = 0.4
    carrier_m: float = 2.5                   # the team-mate on the ball: the nearest attacker, within 2.5 m
    six_half_width_m: float = 9.16           # near and far post: the ball outside the six-yard box's width ...
    post_depth_m: float = 9.0                # ... the runner arriving within 9 m of the goal line ...
    post_lateral_m: tuple = (2.0, 11.0)      # ... 2-11 m to the ball's side (near) or the other side (far)
    behind_m: tuple = (1.0, 5.0)             # in behind: starts over 1 m in front of the deepest three, gains 5 m, ends within 1 m of them
    lap_m: tuple = (1.0, 3.0, 15.0)          # overlap / underlap: passes the man on the ball by 1 m, gains 3 m, within 15 m laterally
    drop_m: tuple = (1.0, 4.0, 3.0)          # drop: starts within 1 m of the lines, drops 4 m, closes 3 m on the ball ...
    drop_angle_deg: float = 45.0             # ... running within 45 degrees of the direction to the ball
    names: tuple = ("near_post", "far_post", "overlap", "underlap", "in_behind", "drop")   # a run takes the first name it qualifies for


@dataclass(frozen=True)
class StoppedCarries:
    """Stopped carries (lowblock.options.carry_labels), beside Carries: a stopped carry heading forward is projected at a floor speed."""
    floor_s: float = 1.5                     # v_floor: the median first-second speed of carries typed carry lasting 1.5 s or more
    horizon_s: float = 2.0                   # the projected end: start + 2 s x max(first-second speed, v_floor)
    after_s: float = 1.0                     # stopped: the attack ends within 1 s of the carry's end ...
    frame_s: float = 0.2                     # ... + one 5 Hz frame
    look_frames: int = 100                   # the attack's end is looked for over the 20 s after the strike


@dataclass(frozen=True)
class NextTeam:
    """Who has the ball next after an attack ends (lowblock.outcomes.next_team)."""
    guard_s: float = 1.0                     # events of the attack's own possession up to 1 s after its end are passed over
    admin: tuple = ("Substitution", "Injury Stoppage", "Tactical Shift", "Player Off", "Player On", "Bad Behaviour", "Starting XI",
                    "Half Start", "Half End", "Referee Ball-Drop", "Camera On", "Camera off", "Camera Off")   # never read
    on_ball: tuple = ("Pass", "Carry", "Shot")   # later events of the own possession are read only if they are the attackers' own play ...
    dribble_complete: str = "Complete"       # ... or a completed take-on


@dataclass(frozen=True)
class BlockShape:
    """The block's geometry at the strike (lowblock.geometry; Appendices A.1 and A.6) and the two mechanism flags of Appendix A.4."""
    band_m: float = 3.5                      # the back line: block players within 3.5 m of the deepest outfield defender
    gap_m: float = 3.0                       # the midfield line ends at the first depth gap of 3 m or more behind it
    compact_height_m: float = 40.0           # compact: the block's highest player within 40 m of the goal line ...
    compact_length_m: float = 25.0           # ... and 25 m or less from the back line to him
    window_s: float = 4.0                    # mechanisms: the 4 s before the strike in the team's own possession
    overload_m: float = 12.0                 # wide overload: ball wide, attackers within 12 m of it at least the defenders, two or more
    run_kmh: float = 15.0                    # lap run: a team-mate off the ball at 15 km/h or more ...
    run_lateral_m: float = 15.0              # ... within 15 m of the ball laterally ...
    run_frames: int = 4                      # ... for 4 frames in a row, level with or behind the ball first and beyond it later


TYPING, IMPECT_CROSS, DROP_RUNS, STOPPED_CARRIES, NEXT_TEAM, BLOCK_SHAPE = Typing(), ImpectCross(), DropRuns(), StoppedCarries(), NextTeam(), BlockShape()


@dataclass(frozen=True)
class Events:
    """The event provider's events and the names the data layer reads (lowblock.events, low_block, population); the event grid is
    Typing.grid."""
    max_duration_s: float = 10.0             # an event's duration is clipped to 0-10 s (missing = 0)
    periods: tuple = (1, 2)                  # shots are read from the two halves
    penalty: str = "Penalty"
    goal: str = "Goal"
    goalkeeper: str = "Goalkeeper"           # the tracking label and lineup position of a goalkeeper
    set_piece_passes: tuple = ("Corner", "Free Kick")   # pass types that open a set-piece window (LowBlock.set_piece_window_s)
    set_piece_shots: tuple = ("Free Kick",)  # shot types that open one
    red_cards: tuple = ("Red Card", "Second Yellow")
    restart_patterns: tuple = ("From Corner", "From Free Kick")   # play patterns whose attacking-third restarts are dropped
    actions: tuple = ("Pass", "Carry", "Dribble", "Shot", "Miscontrol", "Dispossessed")   # the attacking side's on-ball actions
    receipt: str = "Ball Receipt*"
    own_goal_for: str = "Own Goal For"       # an own goal, recorded for the team it counts for
    kinds: tuple = (("Pass", "pass"), ("Carry", "carry"), ("Dribble", "take-on"), ("Shot", "shot"))   # attempts and their kind
    cross_kind: str = "cross"                # a pass the provider marks as a cross
    spell_ends: tuple = ("Pass", "Shot", "Miscontrol", "Dispossessed")   # an action of these types ends its player's spell
    releases: tuple = ("Pass", "Shot", "Dribble")   # a carry followed in its spell by one of these is a preparatory carry


@dataclass(frozen=True)
class Population:
    """The decisions (lowblock.population)."""
    groups: tuple = (("recent", ("20242025", "20252026")), ("earlier", ("20212022", "20222023", "20232024")))   # every season in exactly one group: decision ids are numbered within a group, and file names hash its name
    release_scan_frames: int = 2             # a pass's tracked release: within 2 model frames (0.4 s) either side of the event ...
    release_away_m: float = 0.8              # ... the first frame from which the ball gains 0.8 m on the passer in 0.2 s (4 m/s)
    receipt_window_s: tuple = (0.05, 1.5)    # a completed pass's reception: the recipient's receipt from 0.05 s before the pass to 1.5 s after its end
    short_carry_s: float = 1.0               # a carry under 1 s followed in its spell by a pass is absorbed into that pass
    keep_pattern: str = "keep"               # a carry typed keep before its player's own release in the spell is absorbed
    dribble_patterns: tuple = ("take_on", "carry_box", "carry_in")   # one dribble per spell, typed by the first of these it holds
    span_tol_s: float = 0.05                 # the decision frame may lie up to 0.05 s after the attack's end
    period_minutes: float = 45.0             # minute = clock / 60 + 45 x (period - 1)


@dataclass(frozen=True)
class Context:
    """A decision's match context (lowblock.context): the players' roles from the lineup file."""
    roles: tuple = (("Goalkeeper", "keeper"), ("Centre Back", "centre-back"), ("Fullback", "full-back"), ("6s and 8s", "central midfielder"),
                    ("Attacking Midfielders", "attacking midfielder"), ("Wide Players", "winger"), ("Centre Forwards", "centre-forward"))
    central: str = "central midfielder"      # a central midfielder is a holding midfielder when his position name holds
    holding_word: str = "Defensive"          # ... this word, else a centre midfielder
    roles2: tuple = ("holding midfielder", "centre midfielder", "wing-back")
    wing_backs: tuple = ("LWB", "RWB")       # versatility positions that make a wing-back
    sent_off: tuple = ("Red Card", "Second Yellow Card", "Player Off (Permanent)")   # stint end reasons that end a match early
    period_scale_s: float = 10000.0          # lineup times as period x 10,000 + seconds into the period ...
    second_half_s: float = 2700.0            # ... the second half's clock starting at 45 minutes
    never_off_s: float = 99999.0             # a player neither substituted nor sent off stays on to the end


EVENTS, POPULATION, CONTEXT = Events(), Population(), Context()


@dataclass(frozen=True)
class Links:
    """The pass-run link (lowblock.links): the tracking provider's targeted run a pass was aimed at."""
    window_tol_s: float = 2.0                # a run's window on our clock, widened by 2 s each side, must hold the decision time


LINKS = Links()
