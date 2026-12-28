"""Takes the shaking out of a motion that was told picture by picture.

A model that sees one picture at a time is a bit wrong in another way in each: what it
follows trembles, by about as much at all speeds. People move with little jerk, but for a
short time when they strike or stop. So a motion is replaced by the one that is close to it
and has the least jerk, and how much this counts follows from the motion itself, frame by
frame: much where it is slow, little where the jerk is more than trembling can be.
"""

import numpy as np
from scipy.linalg import solveh_banded
from scipy.ndimage import gaussian_filter1d

# In frames, the shortest motion that is kept: where it is fast, and where it is slow
FAST, SLOW = 3.0, 15.0
CALM = 2.0  # weight of the trembling, against the jerk
ROUNDS, AROUND = 8, 1.5  # to find the jerk; frames that tell it
SHORTEST = 8  # frames of a motion that is steadied
HELD = 1e4  # trust of a frame that stays as it is


def strength(period: float) -> float:
    """Weight of the jerk that halves a motion of this many frames."""
    return (2 * np.sin(np.pi / period)) ** -6


def strengths(motion: np.ndarray) -> np.ndarray:
    """(T - 3,) how much the jerk of a (T, D) motion counts, all its values together."""
    jerks = np.linalg.norm(np.diff(motion, 3, axis=0), axis=1)
    low, high = strength(FAST), strength(SLOW)
    out = np.full(len(jerks), high)
    noise = (
        np.median(jerks) ** 2 / 20
    )  # the variance of a third difference is 20 times it
    if noise == 0:
        return np.full(len(jerks), low)
    for _ in range(ROUNDS):
        jerk = np.diff(steadied(motion, out), 3, axis=0)
        jerk = gaussian_filter1d((jerk**2).sum(axis=1), AROUND, mode="nearest")
        new = (CALM * noise / np.maximum(jerk, 1e-12 * noise)).clip(low, high)
        out = np.sqrt(out * new)
    return out


def steadied(
    motion: np.ndarray, weights: np.ndarray, trust: np.ndarray | None = None
) -> np.ndarray:
    """(T, ...) a motion with less jerk.

    Args:
        weights: See ``strengths``.
        trust: (T,) how much each frame counts, 1 if not given.
    """
    count = len(motion)
    trust = np.ones(count) if trust is None else trust
    bands = np.zeros((4, count))
    bands[3] = trust
    steps = np.array([-1.0, 3.0, -3.0, 1.0])
    for i in range(4):
        for j in range(i, 4):
            bands[3 - (j - i), j : count - 3 + j] += weights * steps[i] * steps[j]
    flat = trust[:, None] * motion.reshape(count, -1)
    return solveh_banded(bands, flat).reshape(motion.shape)


def slowly(motion: np.ndarray, period: float, trust: np.ndarray) -> np.ndarray:
    """(T, ...) a motion that keeps only what takes this many frames or more, and less
    where it is trusted less."""
    if len(motion) < SHORTEST:
        return motion
    return steadied(motion, np.full(len(motion) - 3, strength(period)), trust)
