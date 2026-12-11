"""Places on the pitch, in the attacking team's frame: depth from the goal attacked (m) and lateral distance from the long axis."""
import numpy as np

from lowblock.config import DEFAULT, ZONE_RULE


def zone_of(depth, lateral, z=ZONE_RULE):
    """0 deep, 1 central, 2 half-space, 3 wide (config.ZONES)."""
    a = np.abs(lateral)
    return np.where(depth > z.deep_m, 0, np.where(a <= z.central_m, 1, np.where(a <= z.half_space_m, 2, 3)))


def in_box(depth, lateral, cfg=DEFAULT):
    """Inside the penalty box."""
    return (depth <= cfg.outcomes.box_depth_m) & (np.abs(lateral) <= cfg.outcomes.box_half_width_m)


def ball_side(lateral):
    """+1 when the ball is on the positive lateral side (or on the axis), else -1."""
    return np.where(lateral >= 0, 1.0, -1.0)
