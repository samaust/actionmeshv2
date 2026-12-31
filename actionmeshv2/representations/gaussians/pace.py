"""Frames that are missing from a video, at a regular pace.

A video that was made faster, or converted to fewer frames per second, by leaving frames
out, jumps: an object moves twice as far at some steps. Nothing shows it at normal speed,
but no parabola goes through its places. Here the pace is found from these places, and the
missing frames put back, as frames where the object is not seen.
"""

import logging
from dataclasses import replace

import numpy as np
from actionmeshv2.representations.gaussians.cameras import Cameras
from actionmeshv2.representations.gaussians.gaussians import Gaussians
from scipy.spatial.transform import Rotation, Slerp

logger = logging.getLogger("actionmeshv2")

PACES = np.arange(1.0, 1.9, 0.005)  # frames of the original for one of the video
PHASES = np.arange(0.0, 1.0, 0.05)
CHANGE = 0.12  # of the speed, from one frame to the next, as a share of it
OUTLIER = 3.0  # errors past which a change counts no more: a bounce, or a hand
SLOW = 6.0  # pixels per frame under which a speed tells little
BETTER = 0.7  # what is left of the changes, at most, for frames to be missing


def frame_times(pixels: np.ndarray) -> np.ndarray:
    """(T,) the frame of the original video that each frame is, from 0, from the (T, 2)
    places of an object that moves fast in some of them; NaN where it is not seen."""
    frames = np.arange(len(pixels))
    speeds = np.linalg.norm(np.diff(pixels, axis=0), axis=1)
    weights = np.nan_to_num(np.clip(speeds / SLOW, 0, 1))
    weights = np.minimum(weights[1:], weights[:-1])
    speeds = np.log(np.nan_to_num(speeds) + 1)

    def changes(times: np.ndarray) -> float:
        """How unsteady the object is, if the frames are at these times."""
        steps = np.diff(speeds - np.log(np.diff(times))) / CHANGE
        return float((weights * np.minimum(steps**2, OUTLIER**2)).sum())

    best, found, odd = changes(frames), frames, 0.0
    usual = best
    for pace in PACES[1:]:
        # Where the object is not seen, nothing tells close paces from each other: the
        # one that leaves out one frame of a whole number is the most likely.
        uneven = abs(1 / (pace - 1) - round(1 / (pace - 1)))
        for phase in PHASES:
            times = np.floor(frames * pace + phase + 1e-9).astype(int)
            left = changes(times)
            same = abs(left - best) <= 1e-6 * (1 + best)
            if (uneven < odd - 1e-6) if same else left < best:
                best, found, odd = left, times, uneven
    if best > BETTER * usual:
        return frames
    logger.info(
        f"Frames are missing from the video: 1 of {found[-1] / (found[-1] - len(found) + 1):.1f}"
    )
    return found


def with_missing(
    others: list[Gaussians], cameras: Cameras, times: np.ndarray
) -> tuple[list[Gaussians], Cameras]:
    """The Gaussians and the cameras of all frames of the original video, from those at
    its frames ``times``: halfway for the missing ones."""
    everything = np.arange(times[-1] + 1)
    after = np.searchsorted(times, everything)
    all_others = []
    for t, k in zip(everything, after, strict=True):
        other = others[k]
        if times[k] != t:
            share = float((t - times[k - 1]) / (times[k] - times[k - 1]))
            before = others[k - 1].positions
            positions = before + share * (other.positions - before)
            other = replace(other, positions=positions)
        all_others.append(other)
    turns = Slerp(times, Rotation.from_matrix(cameras.axes))(everything).as_matrix()
    eyes = np.column_stack([np.interp(everything, times, x) for x in cameras.eyes.T])
    viewmats = np.tile(np.eye(4), (len(everything), 1, 1))
    viewmats[:, :3, :3] = turns
    viewmats[:, :3, 3] = -np.einsum("tij,tj->ti", turns, eyes)
    viewmats[times] = cameras.viewmats
    return all_others, Cameras(viewmats, cameras.intrinsics)
