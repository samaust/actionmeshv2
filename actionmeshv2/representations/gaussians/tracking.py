"""Follows a rigid object through a video, beside a character that holds or throws it.

ActionMeshV2 moves one asset, which it sees in a crop of 16 x 16 patches: a ball that
flies across the picture is about one of them. Here the object gets a motion of its own,
found from the pictures with ``matching.Matcher``:

1. at every frame, the rotations of the object that match its picture, and where it is
   in it. How far it is comes from its size in the picture, which is not precise;
2. held, the object goes with what touches it in the first frame; once free, it follows
   a parabola. The frame between the two is the one that explains the pictures best. It
   may then bounce on the ground, be caught, and be free again (``bounces``);
3. among the rotations of every frame, those that turn the most steadily are kept: many
   objects look the same from several sides (a football, end to end).
"""

import logging
from collections.abc import Callable
from dataclasses import dataclass
from functools import partial

import numpy as np
from actionmeshv2.representations.gaussians.bodies import COVERED, TOUCH
from actionmeshv2.representations.gaussians.bounces import (
    find_phases,
    fit_flights,
    look_around,
    Phases,
    Seen,
)
from actionmeshv2.representations.gaussians.cameras import Cameras, towards
from actionmeshv2.representations.gaussians.gaussians import Gaussians
from actionmeshv2.representations.gaussians.matching import Matcher, MEDIUM
from actionmeshv2.representations.gaussians.mirrored import SH_C0
from actionmeshv2.representations.gaussians.pace import frame_times, with_missing
from actionmeshv2.representations.gaussians.sticks import follow_stick, Stick, strike
from PIL import Image
from scipy.ndimage import median_filter
from scipy.optimize import least_squares
from scipy.spatial import cKDTree
from scipy.spatial.transform import Rotation

logger = logging.getLogger("actionmeshv2")

AROUND = 5_000  # points of the others, to tell what is close to the object
SURFACE = 6_000  # points of the others, to tell what is in front of a stick
MIN_SEEN = 0.25  # of the object, for a frame to tell where it is
# Of the square of its longest dimension, what a compact object fills in a picture; a thin
# one, less broad than this part of its length, fills less
FILLED, THIN = 0.45, 0.5
SEARCHED, KEPT = 10, 8  # rotations refined, and kept, at every frame
# What touches the object: closer than this (in lengths of it); size and number of the
# patches that may hold it
NEAR, FEWEST, PATCHES = 0.12, 60, 8
# Errors expected, in lengths of the object: of its place in the picture, held (that of
# the character's motion) and free; and of its size there (as a share of it).
HELD_ERROR, FREE_ERROR, SIZE_ERROR = 0.3, 0.05, 0.02
# Shares of a depth: error of that of a frame, and that of all of them, which come from
# the size of the object; drift of what holds it, and change of this drift, per frame
DEPTH_ERROR, SIZE_BIAS, DRIFT, DRIFT_CHANGE = 0.03, 0.05, 0.03, 0.001
JOIN_ERROR = 0.1  # between the place where it is released and the parabola
OUTLIER = 6.0  # errors past which a frame counts no more
# Degrees per frame by which the turn may change from one frame to the next, and turn
# from which slower ones are preferred
HELD_TURN, FREE_TURN, FAST = 25.0, 15.0, 120.0
RELEASE_TURN = 60.0  # the same when it is released
SPIN_ERROR = 10.0  # of the rotation of a frame
SPINS = np.radians(np.arange(-140, 141, 20))  # about its own axis, per frame
STARTS = 16  # motions refined
FIRST = 6  # rotations of the second frame tried in the first one
RIVALS, RIVAL_LOSS = 4, 3.0  # those kept that do about as well as the best one
SPIN_BEGINS = 6.0  # loss of a frame that is not in the spin yet
STEADY, UNSTEADY = 5, 20.0  # frames needed to fit a spin, and degrees off to refuse it
# Turns about its own axis: degrees between those tried, and how many rotations are kept;
# how much the marks on the object have to tell some from others (0: nothing, 1: all)
ROLLS, ROLLED, MARKED = np.radians(np.arange(0, 360, 10)), 12, 0.2
STEPS = 20.0, 8.0  # degrees around a spin where the pictures are looked at again
# A ball: its longest dimension at most this many times the shortest, and the least error of
# the details drawn on it. Rotations tried, and around those of the frames beside it, up to
# so many degrees; degrees of the steps that refine them
ROUND, DETAILS_ERROR = 1.1, 0.1
ALL_TURNS, NEXT_TURNS, NEXT, AROUND_TURNS = 1000, 200, 40.0, (8.0, 4.0)
MARKS_ERROR = 0.01  # least error expected of the colors of the marks
AXES = np.concatenate([np.eye(3), -np.eye(3)])
CORNERS = np.array([[x, y, z] for x in (-1, 1) for y in (-1, 1) for z in (-1, 1)])
# Degrees by which an object may turn in a hand, in all and from one frame to the next;
# share of the object to see for its rotation to be known better than from the hand
SLIP, SLIDE, SHOWN = 30.0, 15.0, 0.4


@dataclass
class Track:
    """The motion of a rigid object.

    Attributes:
        matrices: (T, 4, 4) similarities from the frame of the asset to the scene.
        released: The last frame at which it is held before it is free for the first
            time; the last frame of the video if it always is held.
        held: (T,) booleans: the frames at which something holds it.
        bounces: The times when it bounces on the ground, in frames.
        seen: (T,) booleans: the frames whose picture was used.
        gravity: Fall of the parabola, in units of the scene per frame squared (counting
            frames that are missing from the video, see ``pace``).
        covered: (T,) the part of it that the others hide in the pictures.
        up: (3,) the normal of the ground, if it bounces.
        times: (T,) the frames of the original video, if some are missing from this one.
        grips: Where the hands hold it, if it is a stick: (K, T, 3) places, NaN where they
            do not.
    """

    matrices: np.ndarray
    released: int
    held: np.ndarray
    bounces: list[float]
    seen: np.ndarray
    gravity: float
    covered: np.ndarray
    up: np.ndarray
    times: np.ndarray
    grips: np.ndarray | None = None


@dataclass
class _Sight:
    """What the picture of a frame tells: ``count`` rotations to the camera, their
    costs, the pixels of the middle of the object, and its depth, for each. The share of
    the object that is seen, about. And what compares other rotations to the picture:
    refined, or where the object is known to be: by their outlines and by the marks on
    the object only, or by all their colors."""

    costs: np.ndarray
    rotations: np.ndarray
    centers: np.ndarray
    depths: np.ndarray
    share: float
    compare: Callable[[np.ndarray], tuple[np.ndarray, np.ndarray]] | None = None
    marks: Callable[[np.ndarray], tuple[np.ndarray, np.ndarray]] | None = None
    colors: Callable[[np.ndarray], np.ndarray] | None = None


def track_object(
    gaussians: Gaussians,
    matrix: np.ndarray,
    frames: list[Image.Image],
    cameras: Cameras,
    others: list[Gaussians],
    hidden: list[np.ndarray],
) -> Track:
    """The motion of a rigid object from its place in the first frame.

    Args:
        gaussians: The object, in a frame of its own.
        matrix: (4, 4) similarity to the scene, at the first frame (``match_object``).
        frames: (T,) RGBA pictures, their alphas the masks of the object, empty where it
            is not seen.
        cameras: The camera of every frame.
        others: (T,) the Gaussians it is held by, at every frame (the same ones, in the
            same order), in the scene.
        hidden: (T,) (H, W) booleans, where they may hide the object.
    """
    scale = float(np.linalg.norm(matrix[:3, 0]))
    first = matrix[:3, :3] / scale
    solid = gaussians.positions[gaussians.opacities >= 0.1].double().cpu().numpy()
    low, high = np.quantile(solid, [0.002, 0.998], axis=0)
    middle = (low + high) / 2
    points = solid @ matrix[:3, :3].T + matrix[:3, 3]
    start = matrix[:3, :3] @ middle + matrix[:3, 3]
    length = 2 * float(np.quantile(np.linalg.norm(points - start, axis=1), 0.998))

    ball = is_ball(solid)
    sights = _look(
        gaussians, scale, first, start, frames, cameras, hidden, length, ball
    )
    # Those that are missing are put back, not seen.
    unknown = np.full(2, np.nan)
    times = frame_times(
        np.array([unknown if x is None else x.centers[0] for x in sights])
    )
    others, cameras = with_missing(others, cameras, times)
    covered = np.ones(times[-1] + 1)
    covered[times] = _covered(sights, frames, hidden)
    known = dict(zip(times.tolist(), sights, strict=True))
    sights = [known.get(t) for t in range(times[-1] + 1)]
    holds = _holds(points, start, length, others)
    ground = _ground(others) + (start[1] - float(points[:, 1].min()))
    places = _places(sights, holds, cameras, others, length)
    count = len(sights)
    phases = find_phases(places, cameras, count, length, ground)
    _gone(phases, places, frames[0].size)
    later = phases.arcs.max() > 1 or (phases.arcs.max() and phases.held[-1])
    # Up to where it bounces, or is caught.
    until = int(phases.frames(1)[-1]) + 1 if later else count
    released, hold, path, gravity = _release(sights[:until], holds, cameras, length)
    if released > 0:
        holds[hold] = _undrifted(sights, holds[hold], cameras, released)
        released, _, path, gravity = _release(
            sights[:until], [holds[hold]], cameras, length
        )
    bounces: list[float] = []
    up = np.array([0.0, 1.0, 0.0])
    if later:
        released = int(phases.frames(1)[0]) - 1
        centers, turns, bounces, gravity, up = _through(
            phases,
            places,
            sights,
            holds[hold],
            cameras,
            others,
            length,
            ground,
            covered,
        )
    else:
        phases = Phases((np.arange(count) > released).astype(int), [], gravity)
        centers, turns = path.copy(), holds[hold].turns
        held = phases.held
        centers[held] = _as_seen(holds[hold].centers, sights, cameras, held)[held]
    axis = _own_axis(solid)
    rotations = _rotations(sights, first, turns, phases.arcs, cameras.axes, axis, ball)

    matrices = np.tile(np.eye(4), (count, 1, 1))
    matrices[:, :3, :3] = scale * rotations
    matrices[:, :3, 3] = centers - scale * np.einsum("tij,j->ti", rotations, middle)
    if np.allclose(rotations[0], first):
        matrices[0] = matrix
    seen = np.array([sight is not None for sight in sights])[times]
    phases = Phases(phases.arcs[times], phases.bounced, gravity)
    bounces = np.interp(bounces, times, np.arange(len(times))).tolist()
    released = int(np.searchsorted(times, released, side="right")) - 1
    logger.info(f"Object: seen in {seen.sum()} of {len(seen)} frames, {_told(phases)}")
    if bounces:
        logger.info(f"Object: bounces at {', '.join(f'{x:.1f}' for x in bounces)}")
    if up[1] < 1:
        logger.info(
            f"The ground slopes by {np.degrees(np.arccos(up[1])):.0f} degrees in the "
            "frame of the main asset, as it stands upright there: the camera is lower or "
            "higher than it tells"
        )
    held = phases.held
    return Track(
        matrices[times],
        released,
        held,
        bounces,
        seen,
        gravity,
        covered[times],
        up,
        times,
    )


def stick_of(gaussians: Gaussians, scale: float = 1.0) -> Stick | None:
    """An object as a stick, None if it is not one."""
    solid = gaussians.opacities >= 0.1
    colors = (gaussians.colors[solid, 0] * SH_C0 + 0.5).clamp(0, 1) * 255
    points = gaussians.positions[solid].double().cpu().numpy()
    stick = Stick.of(points, colors.double().cpu().numpy())
    return stick.scaled(scale) if stick is not None else None


def track_stick(
    gaussians: Gaussians,
    matrix: np.ndarray,
    frames: list[Image.Image],
    cameras: Cameras,
    others: list[Gaussians],
    hidden: list[np.ndarray],
    hands: np.ndarray,
    others_track: Track | None,
) -> Track:
    """The motion of a stick that hands hold in the first frame. See ``track_object``.

    Args:
        hands: (K, T, 3) the middles of the hands.
        others_track: That of a ball of the same video, that tells the fall and the frames
            that are missing.
    """
    scale = float(np.linalg.norm(matrix[:3, 0]))
    stick = stick_of(gaussians, scale)
    assert stick is not None
    pictures = [np.asarray(x) for x in frames]
    if others_track is not None:
        times, fall = others_track.times, others_track.gravity or None
    else:
        middles = np.full((len(frames), 2), np.nan)
        for t, picture in enumerate(pictures):
            rows, columns = np.nonzero(picture[..., 3] > 127)
            if len(rows):
                middles[t] = columns.mean(), rows.mean()
        times, fall = frame_times(middles), None
    solid = (others[0].opacities >= 0.5).cpu()
    points = [x.positions.cpu()[solid].double().numpy() for x in others]
    some = np.random.default_rng(0).permutation(len(points[0]))[:SURFACE]
    ground = _ground(others)
    height = float(np.median([np.quantile(x[:, 1], 0.998) for x in points])) - ground
    swing = follow_stick(
        stick,
        pictures,
        hidden,
        cameras,
        hands,
        [x[some] for x in points],
        ground,
        times,
        fall,
        height,
    )
    # It is round: it does not roll more than it has to.
    before = matrix[:3, :3] / scale
    matrices = np.tile(np.eye(4), (len(frames), 1, 1))
    for t, axis in enumerate(swing.axes):
        before = towards(before @ stick.axis, axis) @ before
        matrices[t, :3, :3] = scale * before
        matrices[t, :3, 3] = swing.ends[t] - scale * before @ stick.end
    grips = swing.ends + swing.grips[:, None, None] * swing.axes
    grips[~swing.holding] = np.nan
    held = np.arange(len(frames)) <= swing.released
    bounces = [float(swing.landed)] if swing.landed < len(frames) else []
    return Track(
        matrices,
        swing.released,
        held,
        bounces,
        swing.seen,
        swing.fall,
        np.zeros(len(frames)),
        np.array([0.0, 1.0, 0.0]),
        times,
        grips,
    )


def hit_by(
    ball: Gaussians, track: Track, sticks: list[tuple], cameras: Cameras
) -> None:
    """Take, in place, a ball to the stick that hits it, if one does: see ``strike``.

    Args:
        sticks: The Gaussians and the track of each.
    """
    solid = ball.positions[ball.opacities >= 0.1].double().cpu().numpy()
    low, high = np.quantile(solid, [0.002, 0.998], axis=0)
    turns, shifts = track.matrices[:, :3, :3], track.matrices[:, :3, 3]
    places = turns @ ((low + high) / 2) + shifts
    radius = float((high - low).mean() / 2 * np.linalg.norm(turns[0, :, 0]))
    for gaussians, other in sticks:
        stick = stick_of(gaussians, float(np.linalg.norm(other.matrices[0, :3, 0])))
        assert stick is not None
        axes = other.matrices[:, :3, :3] @ stick.axis
        axes /= np.linalg.norm(axes, axis=1, keepdims=True)
        ends = other.matrices[:, :3, :3] @ stick.end + other.matrices[:, :3, 3]
        found = strike(
            places, radius, track.seen, track.times, stick, ends, axes, cameras
        )
        if found is not None:
            shifts += found[0] - places
            return


def _told(phases: Phases) -> str:
    """The frames at which the object is held, in words."""
    if phases.held.all():
        return "held all along"
    parts = [f"{x[0]}-{x[-1]}" for x in phases.holds()]
    return f"held in frames {', '.join(parts)}"


# ----------------------------------------------------------------------
# What holds it, what is seen of it
# ----------------------------------------------------------------------


@dataclass
class _Hold:
    """Where the object would be, if it went with a patch of the others: (T, 3) its
    middle, and (T, 3, 3) its rotations from the first frame."""

    centers: np.ndarray
    turns: np.ndarray


def _holds(
    points: np.ndarray, start: np.ndarray, length: float, others: list[Gaussians]
) -> list[_Hold]:
    """What may hold the object: patches of the others that touch it (both hands may, and
    only one throw it), each about as stiff as it goes.

    Args:
        points: (N, 3) the Gaussians of the object in the scene, in the first frame.
        start: (3,) its middle.
        length: Its longest dimension.
    """
    keep = (others[0].opacities >= 0.1).cpu()
    near = others[0].positions.cpu()[keep].double().numpy()
    distances = cKDTree(points).query(near, distance_upper_bound=length)[0]
    touching = np.flatnonzero(distances < NEAR * length)
    if len(touching) < FEWEST:
        touching = np.argsort(distances)[:FEWEST]
    paths = np.stack(
        [x.positions.cpu()[keep][touching].double().numpy() for x in others]
    )

    # Seeds far from each other, over all frames; around each, what stays close to it.
    seeds, far = [0], np.full(len(touching), np.inf)
    distance = np.empty((0, len(touching)))
    while len(seeds) < PATCHES:
        gap = np.linalg.norm(paths - paths[:, seeds[-1]][:, None], axis=2)
        distance = np.concatenate([distance, gap.max(axis=0)[None]])
        far = np.minimum(far, distance[-1])
        if far.max() < 0.1 * length:
            break
        seeds.append(int(far.argmax()))
    out = []
    for row in distance:
        patch = np.argsort(row)[:FEWEST]
        turns, moves = _rigid(paths[0, patch], paths[:, patch])
        out.append(_Hold(np.einsum("tij,j->ti", turns, start) + moves, turns))
    return out


def _rigid(rest: np.ndarray, moved: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """(T, 3, 3) rotations R and (T, 3) shifts p bringing (N, 3) points closest to
    (T, N, 3) ones: x -> R x + p."""
    a, b = rest.mean(axis=0), moved.mean(axis=1)
    u, _, vt = np.linalg.svd(
        np.einsum("tni,nj->tij", moved - b[:, None], rest - a), full_matrices=True
    )
    u[:, :, 2] *= np.linalg.det(u @ vt)[:, None]
    turns = u @ vt
    return turns, b - turns @ a


def _ground(others: list[Gaussians]) -> float:
    """Height of the ground: that of the lowest points of the others, but for strays."""
    solid = (others[0].opacities >= 0.5).cpu()
    heights = np.concatenate(
        [x.positions.cpu()[solid][:, 1].double().numpy() for x in others]
    )
    return float(np.quantile(heights, 0.002))


def _look(
    gaussians: Gaussians,
    scale: float,
    first: np.ndarray,
    start: np.ndarray,
    frames: list[Image.Image],
    cameras: Cameras,
    hidden: list[np.ndarray],
    length: float,
    ball: bool,
) -> list[_Sight | None]:
    """What each picture tells of the object, None where too little of it is seen."""
    measure = Matcher.compare_details if ball else Matcher.compare_marks
    pixels, depths = cameras.project(start[None], np.zeros(1, int))
    depth, before = float(depths[0]), [cameras.axes[0] @ first]
    filled = FILLED * min(1.0, _breadth(gaussians) / THIN)
    matcher = Matcher(gaussians, frames[0], cameras[0], hidden[0])
    again = partial(_compared, matcher, depth, scale)
    marks = partial(_marks, measure, matcher, depth, scale, pixels[0])
    sights: list[_Sight | None] = [  # known, but for how a ball is turned
        _Sight(np.zeros(1), before[0][None], pixels, depths, 1.0, again, marks)
    ]
    for t in range(1, len(frames)):
        mask = np.asarray(frames[t].getchannel("A")) > 127
        size = cameras.intrinsics[0, 0] * length / depth
        share = float(mask.sum()) / (filled * size**2)
        if share < MIN_SEEN:
            sights.append(None)
            continue
        matcher = Matcher(gaussians, frames[t], cameras[t], hidden[t])
        found = matcher.search(depth, scale, SEARCHED, before)[:KEPT]
        costs = np.array([cost for cost, _, _ in found])
        rotations = np.array([rotation for _, rotation, _ in found])
        centers = np.array([matcher.center(params) for _, _, params in found])
        scales = np.array([matcher.scale(params, depth) for _, _, params in found])
        found_depths = depth * scale / scales
        compare = partial(_compared, matcher, depth, scale)
        known = matcher, found_depths[0], scale, centers[0]
        marks, colors = partial(_marks, measure, *known), partial(_colors, *known)
        seen = costs, rotations, centers, found_depths, share
        sights.append(_Sight(*seen, compare, marks, colors))
        depth = float(np.clip(sights[-1].depths[0], 0.8 * depth, 1.25 * depth))
        before = list(rotations[:3])
    return sights


def _breadth(gaussians: Gaussians) -> float:
    """The second dimension of an object, as a share of the longest one."""
    solid = gaussians.positions[gaussians.opacities >= 0.1].double().cpu().numpy()
    axes = np.linalg.svd(solid - solid.mean(axis=0), full_matrices=False)[2]
    low, high = np.quantile(solid @ axes.T, [0.002, 0.998], axis=0)
    sizes = np.sort(high - low)
    return float(sizes[1] / sizes[2])


def _compared(
    matcher: Matcher, depth: float, scale: float, rotation: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    """(2,) costs and (2, 3, 3) rotations to the camera: a given one, and the one that
    matches the picture best around it."""
    start = matcher.starts(rotation[None], depth, scale)[0]
    cost, refined, params = matcher.refine(rotation, start, depth, MEDIUM, 8)
    views = matcher.view(rotation, params, depth)[None]
    given = float((matcher.compare(views, MEDIUM) ** 2).sum())
    return np.array([given, cost]), np.stack([rotation, refined])


def _marks(
    measure: Callable[[Matcher, np.ndarray], tuple[np.ndarray, np.ndarray]],
    matcher: Matcher,
    depth: float,
    scale: float,
    center: np.ndarray,
    rotations: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """(V,) costs of the outlines and (V,) of the marks of an object at a known place,
    for (V, 3, 3) rotations to the camera."""
    return measure(matcher, _views(matcher, depth, scale, center, rotations))


def _colors(
    matcher: Matcher,
    depth: float,
    scale: float,
    center: np.ndarray,
    rotations: np.ndarray,
) -> np.ndarray:
    """(V,) costs of the outlines and colors, as ``_marks``."""
    views = _views(matcher, depth, scale, center, rotations)
    return (matcher.compare(views, MEDIUM) ** 2).reshape(len(views), -1).sum(axis=1)


def _views(
    matcher: Matcher,
    depth: float,
    scale: float,
    center: np.ndarray,
    rotations: np.ndarray,
) -> np.ndarray:
    """(V, 4, 4) matrices that show an object at a known place, turned by (V, 3, 3)."""
    params = matcher.starts(rotations, depth, scale)
    params[:, 3:5] = (center - np.array(matcher.box[:2])) / matcher.box[2]
    views = [matcher.view(r, p, depth) for r, p in zip(rotations, params, strict=True)]
    return np.array(views)


# ----------------------------------------------------------------------
# Held, free, and held again
# ----------------------------------------------------------------------


def _places(
    sights: list[_Sight | None],
    holds: list[_Hold],
    cameras: Cameras,
    others: list[Gaussians],
    length: float,
) -> Seen:
    """Where the object is seen, and what is around it. It is known where it is in the
    first frame: the next ones tell by how much its size is wrong."""
    frames = np.array([t for t, sight in enumerate(sights) if sight is not None])
    depths = np.array([sights[t].depths[0] for t in frames])
    early = np.flatnonzero((frames > 0) & (frames <= STEADY))
    if len(early):
        far = [cameras.project(x.centers[frames], frames)[1][early] for x in holds]
        wrong = np.exp(np.median(np.log(depths[early] / np.array(far))))
        depths[1:] /= wrong
    solid = (others[0].opacities >= 0.1).nonzero()[:, 0].cpu()
    solid = solid[:: max(1, len(solid) // AROUND)]
    return look_around(
        frames,
        np.array([sights[t].centers[0] for t in frames]),
        depths,
        np.array([sights[t].share for t in frames]).clip(MIN_SEEN, 1),
        cameras,
        [x.positions.cpu()[solid].double().numpy() for x in others],
        length,
    )


def _gone(phases: Phases, seen: Seen, size: tuple[int, int]) -> None:
    """An object that flies out of the picture for good flies on: nothing tells that it is
    held again. The last hold becomes, in place, a part of the flight before it."""
    last = phases.holds()[-1]
    if not phases.arcs.any() or not phases.held[-1] or seen.frames[-1] >= last[0]:
        return
    (a, b), (t, u) = seen.pixels[-2:], seen.frames[-2:]
    after = b + (b - a) / (u - t)
    if (after < 0).any() or (after > size).any():
        phases.arcs[last] = phases.arcs[last[0] - 1]


def _through(
    phases: Phases,
    seen: Seen,
    sights: list[_Sight | None],
    hold: _Hold,
    cameras: Cameras,
    others: list[Gaussians],
    length: float,
    ground: float,
    covered: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, list[float], float, np.ndarray]:
    """The motion of an object that is free, then bounces or is caught, maybe again.

    Args:
        hold: What holds it from the first frame.
        ground: Height of its middle when it is on the ground.
        covered: (T,) the part of it that the others hide (see ``_covered``).

    Returns:
        (T, 3) places; (T, 3, 3) rotations of what holds it, where it is held; the times
        when it bounces; the fall of its parabolas; the normal of the ground.
    """
    count = len(sights)
    keep = (others[0].opacities >= 0.1).cpu()
    bodies = np.stack([x.positions.cpu()[keep].double().numpy() for x in others])
    turns = np.tile(np.eye(3), (count, 1, 1))
    paths = np.full((count, 3), np.nan)
    holds = phases.holds()
    for number, held in enumerate(holds):
        with_it = hold
        if number:
            with_it = _caught(held, seen, cameras, bodies, length, covered)
        turns[held], paths[held] = with_it.turns[held], with_it.centers[held]
    everywhere = np.where(np.isnan(paths), 0.0, paths)
    hands = cameras.project(everywhere, np.arange(count))[1]
    start = paths[phases.frames(1)[0] - 1]
    # Where they stand: the lowest points.
    soles = bodies[0][bodies[0][:, 1] <= np.quantile(bodies[0][:, 1], 0.01)]
    feet = (soles.min(axis=0) + soles.max(axis=0)) / 2
    flights = fit_flights(phases, seen, cameras, length, ground, start, hands, feet)

    # Held, it is where the pictures show it, and as far as the hand, but at both ends.
    out = flights.places.copy()
    eyes = cameras.eyes
    for number, held in enumerate(holds):
        ends, factors = [], []
        if number == 0:
            ends, factors = [0], [1.0]
        for t in (held[0], held[-1]):
            if not np.isnan(flights.places[t, 0]) and t not in ends:
                far = cameras.project(flights.places[t][None], np.array([t]))[1][0]
                ends.append(int(t))
                factors.append(far / hands[t])
        factor = np.interp(held, ends, factors)[:, None]
        near = everywhere.copy()
        near[held] = eyes[held] + factor * (paths[held] - eyes[held])
        inside = np.zeros(count, bool)
        inside[held] = True
        near = _as_seen(near, sights, cameras, inside)
        fixed = ends if number else ends[1:]
        near[fixed] = flights.places[fixed]
        out[held] = near[held]
    return out, turns, flights.bounces, flights.fall, flights.up


def _covered(
    sights: list[_Sight | None], frames: list[Image.Image], hidden: list[np.ndarray]
) -> np.ndarray:
    """(T,) the part of the object that the others hide in each picture; what is out of it
    does not count. 1 where the object is not seen."""
    out = np.ones(len(sights))
    for t, sight in enumerate(sights):
        if sight is None:
            continue
        mask = np.asarray(frames[t].getchannel("A")) > 127
        rows, columns = np.nonzero(mask)
        if not len(rows):
            continue
        x, y = sight.centers[0]
        # As large as what is seen of it.
        size = 0.9 * np.quantile(np.hypot(columns - x, rows - y), 0.98)
        rows, columns = np.ogrid[: mask.shape[0], : mask.shape[1]]
        disc = (columns - x) ** 2 + (rows - y) ** 2 < size**2
        out[t] = (hidden[t] & ~mask & disc).sum() / max(disc.sum(), 1)
    return out


def _caught(
    held: np.ndarray,
    seen: Seen,
    cameras: Cameras,
    bodies: np.ndarray,
    length: float,
    covered: np.ndarray,
) -> _Hold:
    """What holds an object that it did not hold in the first frame: the patch of the
    others that stays the closest to it.

    Args:
        held: Its frames.
        bodies: (T, N, 3) the points of the others.
        covered: (T,) the part of it that they hide.
    """
    known = np.isin(seen.frames, held)
    if not known.any():  # hidden: around where it is before and after
        known = np.argsort(np.abs(seen.frames - held.mean()))[:2]
    frames = seen.frames[known]
    places = cameras.lift(seen.pixels[known], seen.depths[known], frames)
    away = bodies[frames] - places[:, None]
    rays = places - cameras.eyes[frames]
    rays /= np.linalg.norm(rays, axis=1, keepdims=True)
    along = np.einsum("tni,ti->tn", away, rays)
    across = np.linalg.norm(away - along[..., None] * rays[:, None], axis=2)
    apart = np.hypot(across, along / 3).max(axis=0)
    patch = np.argsort(apart)[:FEWEST]
    rest = bodies[held[0], patch]
    turns, _ = _rigid(rest, bodies[:, patch])
    centers = bodies[:, patch].mean(axis=1)
    if np.median(covered[frames]) < COVERED:
        centers = _in_front(centers, frames, places, cameras, bodies, length)
    return _Hold(centers, turns)


def _in_front(
    centers: np.ndarray,
    frames: np.ndarray,
    places: np.ndarray,
    cameras: Cameras,
    bodies: np.ndarray,
    length: float,
) -> np.ndarray:
    """(T, 3) places of an object that goes with a hand, moved along the rays to touch it
    from the front: nothing hides the object, so that the hand is behind it.

    Args:
        centers: (T, 3) the places of the hand.
        frames, places: (F,) some frames, and (F, 3) about where the object is seen there.
        bodies: (T, N, 3) the points of the others.
    """
    everything = np.arange(len(centers))
    depths = cameras.project(centers, everything)[1]
    times, moves = [], []
    for t, place in zip(frames, places, strict=True):
        ray = place - cameras.eyes[t]
        ray /= np.linalg.norm(ray)
        away = bodies[t] - place
        along = away @ ray
        across = np.linalg.norm(away - along[:, None] * ray, axis=1)
        hand = np.linalg.norm(bodies[t] - centers[t], axis=1) < length
        hand &= across < 0.45 * length
        if hand.sum() >= FEWEST:
            back = np.sqrt((length / 2) ** 2 - across[hand] ** 2)
            touching = float(np.quantile(along[hand] - back, TOUCH))
            moves.append(min(touching - (centers[t] - place) @ ray, 0.0))
            times.append(t)
    if not moves:
        return centers
    moves = median_filter(moves, 5, mode="nearest")
    factors = 1 + np.interp(everything, times, moves) / depths
    return cameras.eyes + factors[:, None] * (centers - cameras.eyes)


def _release(
    sights: list[_Sight | None], holds: list[_Hold], cameras: Cameras, length: float
) -> tuple[int, int, np.ndarray, float]:
    """The last frame at which the object is held, by which patch, the (T, 3) places
    of its parabola (at every frame, also before), and its gravity: what is the most
    likely, from where the object is seen."""
    seen = np.array([t for t, sight in enumerate(sights) if sight is not None])
    pixels = np.array([sights[t].centers[0] for t in seen])
    depths = np.array([sights[t].depths[0] for t in seen])
    frames = len(sights)

    # Little of the object, little precision.
    shares = np.array([min(sights[t].share, 1.0) for t in seen]).clip(MIN_SEEN)

    def errors(
        places: np.ndarray, which: np.ndarray, error: float, bias: float = 0.0
    ) -> np.ndarray:
        """(F, 3) errors at seen frames, in the ones expected. The asset may not be quite
        of the size of the object: its depth is off by the same factor everywhere."""
        shown, far = cameras.project(places, seen[which])
        size = cameras.intrinsics[0, 0] * length / far
        across = (shown - pixels[which]) / (error * size)[:, None]
        away = np.log(depths[which] / np.maximum(far, 1e-3 * depths[which]))
        away = (away - bias) / SIZE_ERROR
        return np.column_stack([across, away]) * shares[which, None]

    def unlikely(values: np.ndarray, error: float) -> np.ndarray:
        """Minus twice the logarithms of the likelihoods, frame by frame."""
        squares = np.minimum((values**2).sum(axis=1), OUTLIER**2)
        return squares + 4 * np.log(error)

    best = (np.inf, frames - 1, 0, np.zeros((frames, 3)), 0.0)
    for number, hold in enumerate(holds):
        all_seen = np.arange(len(seen))
        far = cameras.project(hold.centers[seen], seen)[1]
        ratios = np.log(depths / far)
        biases = [0.0]
        for count in range(2, len(seen) + 1):
            known = count - 1  # but the first frame, which is not measured
            biases.append(known / (known + 2) * float(np.median(ratios[1:count])))
        sure = unlikely(
            errors(hold.centers[seen], all_seen, HELD_ERROR, biases[-1]), HELD_ERROR
        )
        before = np.concatenate([[0], np.cumsum(sure)])
        if before[-1] < best[0]:
            best = (before[-1], frames - 1, number, hold.centers, 0.0)
        for count in range(1, len(seen) - 2):
            last = int(seen[count]) - 1  # held up to there
            free = np.arange(count, len(seen))
            times = seen[free] - last
            join, bias = hold.centers[last], biases[count - 1]

            def path(params: np.ndarray, times: np.ndarray) -> np.ndarray:
                place, speed, fall = params[:3], params[3:6], params[6]
                times = times[:, None].astype(float)
                out = join + length * (place + speed * times)
                out[:, 1] -= (length * fall * times**2 / 2)[:, 0]
                return out

            def misfit(params: np.ndarray) -> np.ndarray:
                found = errors(path(params, times), free, FREE_ERROR, bias)
                return np.append(found, [*(params[:3] / JOIN_ERROR), 0.5 * params[6]])

            guess = np.zeros(7)
            found = least_squares(
                misfit,
                guess,
                loss="soft_l1",
                f_scale=2.0,
                bounds=([-np.inf] * 6 + [0], np.inf),
                x_scale=[1, 1, 1, 1, 1, 1, 0.1],
                max_nfev=30,
            )
            values = errors(path(found.x, times), free, FREE_ERROR, bias)
            cost = before[count] + unlikely(values, FREE_ERROR).sum()
            cost += ((found.x[:3] / JOIN_ERROR) ** 2).sum()
            if cost < best[0]:
                places = path(found.x, np.arange(frames) - last)
                best = (cost, last, number, places, float(length * found.x[6]))
    return best[1], best[2], best[3], best[4]


def _undrifted(
    sights: list[_Sight | None], hold: _Hold, cameras: Cameras, released: int
) -> _Hold:
    """What holds the object, at the depth that the size of the object in the pictures
    tells. The motion of a character is seen from one side only: the depth of a hand
    drifts, slowly and steadily. What is wrong from the first frames on is rather the
    size measured, and is left."""
    seen = [t for t in range(1, released + 1) if sights[t] is not None]
    if len(seen) < STEADY:
        return hold
    far = cameras.project(hold.centers, np.arange(len(sights)))[1]
    ratios = np.log([sights[t].depths[0] / far[t] for t in seen])
    shares = np.array([np.clip(sights[t].share, MIN_SEEN, 1) for t in seen])
    # Unknowns: the drift at every frame after the first one, and the error of the size.
    drifts = np.eye(released + 1, released + 1, -1)
    slopes = np.diff(drifts, axis=0)
    smooth = np.concatenate(
        [slopes / DRIFT, np.diff(slopes, axis=0) / DRIFT_CHANGE]
        + [np.eye(released + 1)[-1:] / SIZE_BIAS]
    )
    told = drifts[seen]
    told[:, -1] = 1

    def misfit(params: np.ndarray) -> np.ndarray:
        # A size that is wrong, for once, counts little.
        errors = (told @ params - ratios) * shares / DEPTH_ERROR
        errors = 2 * np.sign(errors) * np.sqrt(np.log1p((errors / 2) ** 2))
        return np.concatenate([errors, smooth @ params])

    drift = drifts @ least_squares(misfit, np.zeros(released + 1)).x
    drift = np.pad(drift, (0, len(far) - 1 - released), mode="edge")
    eyes = cameras.eyes
    centers = eyes + np.exp(drift)[:, None] * (hold.centers - eyes)
    return _Hold(centers, hold.turns)


def _as_seen(
    places: np.ndarray, sights: list[_Sight | None], cameras: Cameras, held: np.ndarray
) -> np.ndarray:
    """(T, 3) places at the depth of the given ones, moved to where the pictures show the
    object; by as much as in the frames around where they do not."""
    times = np.arange(len(sights))
    shown, depths = cameras.project(places, times)
    known = np.array([s is not None and s.share > 0.5 for s in sights]) & held
    if not known.any():  # nothing tells better
        return places.copy()
    shifts = np.zeros((len(sights), 2))
    for t in np.flatnonzero(known):
        shifts[t] = sights[t].centers[0] - shown[t]
    for column in shifts.T:
        column[:] = np.interp(times, times[known], column[known])
    return cameras.lift(shown + shifts, depths, times)


# ----------------------------------------------------------------------
# Rotations
# ----------------------------------------------------------------------


def _rotations(
    sights: list[_Sight | None],
    first: np.ndarray,
    turns: np.ndarray,
    arcs: np.ndarray,
    axes: np.ndarray,
    axis: np.ndarray,
    ball: bool = False,
) -> np.ndarray:
    """(T, 3, 3) rotations of the object in the scene: of those that match each picture,
    the ones that make it turn the most steadily; with what holds it, or steadily, where
    it is not seen.

    Args:
        first: (3, 3) its rotation at the first frame.
        turns: (T, 3, 3) rotations of what holds the object: from the first frame, while
            it is held for the first time; then from any one.
        arcs: (T,) 0 where it is held, else the number of its parabola.
        axes: (T, 3, 3) those to the camera.
        axis: (3,) that of the object about which it is the most symmetric.
        ball: Whether it is as symmetric about any other.
    """
    seen = [
        t
        for t, sight in enumerate(sights)
        if sight is not None and (arcs[t] or sight.share > SHOWN)
    ]
    count = len(sights)
    released = int(arcs.argmax()) - 1 if arcs.any() else count - 1
    part = np.concatenate([[0], np.cumsum(np.diff(arcs) != 0)])  # one more, each change
    choices = [axes[t].T @ sights[t].rotations for t in seen]
    noise = np.median([sights[t].costs[0] for t in seen[1:]] or [1.0])
    losses = []
    # Held, it turns about as what holds it: more choices, and a reason to choose.
    for k, t in enumerate(seen):
        costs, shown = sights[t].costs, min(sights[t].share, 1.0)
        if 0 < t <= released:
            more, others = sights[t].compare(axes[t] @ turns[t] @ first)
            costs = np.append(costs, more)
            choices[k] = np.concatenate([choices[k], axes[t].T @ others])
        losses.append(shown * (costs - costs.min()) / (0.15 * noise))
    if len(seen) > 1 and sights[0].compare is not None:
        # The first picture may not tell one side of the object from another: the next
        # ones do.
        costs, _ = sights[0].compare(axes[0] @ first)
        for option in choices[1][:FIRST].copy():
            others, more = sights[0].compare(axes[0] @ turns[seen[1]].T @ option)
            loss = max(others[1] - costs[0], 0) / (0.15 * noise)
            choices[0] = np.append(choices[0], axes[0].T @ more[1:], axis=0)
            losses[0] = np.append(losses[0], loss)
    looks = [sights[t] for t in seen]
    marked = None
    if ball:
        choices, losses, marked = _turned(looks, choices, losses, axes[seen])
        if marked is not None:
            # Rather as it was placed; but what is drawn on it, here and in all the next
            # frames, may tell otherwise (its seams look the same from several sides).
            options = np.concatenate([first[None], choices[0]])
            costs = sights[0].marks(axes[0] @ options)[1] / (0.15 * marked)
            costs[1:] += RIVAL_LOSS
            choices[0], losses[0] = options, costs - costs.min()
    else:
        choices, losses, marked = _rolled(
            looks, choices, losses, axis, axes[seen], 0.15 * noise
        )
    for k, t in enumerate(seen):
        if 0 < t <= released and not (ball and marked):
            grip, shown = turns[t] @ first, min(sights[t].share, 1.0)
            slips = Rotation.from_matrix(choices[k] @ grip.T).magnitude()
            slips = np.minimum((np.degrees(slips) / SLIP) ** 2, OUTLIER)
            losses[k] += (1.2 - shown) * slips  # mostly when little of it is seen

    # In the air, a steady spin, but for the first frames: the fingers may still turn it.
    spins: dict[int, tuple[int, list[Callable[[np.ndarray], np.ndarray]]]] = {}
    for arc in range(1, arcs.max() + 1):
        free = [k for k, t in enumerate(seen) if arcs[t] == arc]
        if len(free) < STEADY:
            continue
        times = np.array([seen[k] for k in free])
        options, worse = [choices[k] for k in free], [losses[k] for k in free]
        # What is seen of it may not be among the choices: look around the spins.
        looks = [(sights[t], axes[t]) for t in times]
        for step in STEPS:
            around = [x for x, _ in _spin(times, options, worse, axis, np.inf)]
            if around:
                options, worse = _closer(
                    times, looks, options, around, step, 0.15 * noise, marked
                )
        found = _spin(times, options, worse, axis)
        if not found:
            continue
        begins = int(np.flatnonzero(arcs == arc)[0]) - 1  # last frame before the spin
        for k in free:
            turn = found[0][0](np.array([seen[k]]))
            gaps = Rotation.from_matrix(options[k - free[0]] @ turn[0].T).magnitude()
            fits = (np.degrees(gaps) / SPIN_ERROR) ** 2 + worse[k - free[0]]
            if fits.min() < SPIN_BEGINS:
                break
            begins = seen[k]
        spins[arc] = (begins, [spin for spin, _ in found])
        # What comes before and after tells which one.
        less = np.array([value for _, value in found]) / len(free)
        for k in free:
            if seen[k] > begins:
                at = np.array([seen[k]])
                choices[k] = np.concatenate([spin(at) for spin, _ in found])
                losses[k] = less

        # Caught, it turns on for a moment.
        k = free[-1] + 1
        next_one = k < len(seen) and not arcs[seen[k]] and seen[k] == times[-1] + 1
        if next_one and not (ball and marked):
            t, spin = seen[k], found[0][0]
            costs, more = sights[t].compare(axes[t] @ spin(times[-1:] + 1)[0])
            costs = (costs - sights[t].costs.min()) / (0.15 * noise)
            choices[k] = np.concatenate([choices[k], axes[t].T @ more])
            losses[k] = np.append(losses[k], min(sights[t].share, 1.0) * costs)

    # The best sequence, over the pairs of successive choices (Viterbi).
    def rates(k: int) -> np.ndarray:
        """(A, B, 3) degrees per frame from the choices of a seen frame to the next."""
        a, b = choices[k], choices[k + 1]
        between = Rotation.from_matrix(
            np.einsum("bij,akj->abik", b, a).reshape(-1, 3, 3)
        )
        out = np.degrees(between.as_rotvec()).reshape(len(a), len(b), 3)
        return out / (seen[k + 1] - seen[k])

    def speeds(k: int, rate: np.ndarray) -> np.ndarray:
        """(A, B) losses of these: rather slow, and with the hand when it is held."""
        out = (np.linalg.norm(rate, axis=2) / FAST) ** 2
        a, b = seen[k], seen[k + 1]
        if part[a] == part[b] and not arcs[a]:
            grips = [(turns[t] @ first).T @ choices[i] for t, i in ((a, k), (b, k + 1))]
            traces = np.einsum("aij,bij->ab", *grips)
            slides = np.degrees(np.arccos(np.clip((traces - 1) / 2, -1, 1))) / (b - a)
            out += np.minimum((slides / SLIDE) ** 2, OUTLIER**2)
        return out

    picked = [0] * len(seen)
    if len(seen) > 1:
        rate = rates(0)
        total, steps = losses[0][:, None] + losses[1][None] + speeds(0, rate), []
        for k in range(1, len(seen) - 1):
            following = rates(k)
            a, b, c = seen[k - 1 : k + 2]
            error = RELEASE_TURN  # a throw makes it spin at once, as the ground does
            if part[a] == part[c] and not arcs[a]:
                error = HELD_TURN
            elif (
                arcs[b] and part[b] == part[c] and (a >= released or part[a] == part[c])
            ):
                error = FREE_TURN if part[a] == part[b] or not arcs[a] else RELEASE_TURN
            change = rate[:, :, None] - following[None]  # (A, B, C, 3)
            cost = np.minimum((change**2).sum(axis=3) / error**2, OUTLIER**2)
            cost = cost + total[:, :, None]
            steps.append(cost.argmin(axis=0))
            total = cost.min(axis=0) + losses[k + 1][None] + speeds(k, following)
            rate = following
        a, b = np.unravel_index(total.argmin(), total.shape)
        picked[-2:] = [int(a), int(b)]
        for k in range(len(steps) - 1, -1, -1):
            picked[k] = int(steps[k][picked[k + 1], picked[k + 2]])

    known = {t: choices[k][picked[k]] for k, t in enumerate(seen)}
    out = np.empty((count, 3, 3))
    spinning: dict[int, np.ndarray] = {}
    for arc, (begins, options) in spins.items():
        picks = [picked[k] for k, t in enumerate(seen) if arcs[t] == arc and t > begins]
        times = np.array([t for t in np.flatnonzero(arcs == arc) if t > begins])
        turned = options[np.bincount(picks).argmax()](times)
        spinning |= dict(zip(times.tolist(), turned, strict=True))
    known |= spinning
    for t in range(count):
        if t in known:
            out[t] = known[t]
            continue
        before = max(s for s in seen if s < t)
        after = min((s for s in seen if s > t), default=None)
        # With what holds it, corrected as in the frames around.
        held = [s for s in (before, after) if s is not None and part[s] == part[t]]
        if not arcs[t] and held:
            fixes = [known[s] @ (turns[s] @ first).T for s in held]
            share = (t - before) / (after - before) if len(held) == 2 else 0.0
            out[t] = _between(fixes[0], fixes[-1], share) @ turns[t] @ first
        elif after is not None:
            out[t] = _between(
                known[before], known[after], (t - before) / (after - before)
            )
        else:
            step = out[before] @ out[before - 1].T
            out[t] = step @ out[t - 1]
    return out


def _rolled(
    sights: list[_Sight],
    choices: list[np.ndarray],
    losses: list[np.ndarray],
    axis: np.ndarray,
    axes: np.ndarray,
    unit: float,
) -> tuple[list[np.ndarray], list[np.ndarray], float | None]:
    """The choices of every frame turned about the axis of the object as its marks tell,
    and their losses. The outline does not show such a turn, and the light misleads: the
    highlight of a shiny ball stays on top of it however it spins. Then the usual cost of
    the marks; None, and the same choices, if nothing is drawn on the object.

    Args:
        choices, losses: (F,) rotations in the scene, (C, 3, 3) each, and (C,).
        axis: (3,) that of the object about which it is the most symmetric.
        axes: (F, 3, 3) rotations to the camera.
        unit: Difference of costs that counts as a loss of 1.
    """
    across = np.linalg.svd(axis[None])[2][1]
    rolls = Rotation.from_rotvec(np.outer(ROLLS, axis))
    ends = Rotation.from_rotvec(np.pi * across) * rolls
    rolls = np.concatenate([rolls.as_matrix(), ends.as_matrix()])
    rolled, bases, outlines, marks = [], [], [], []
    for k, view in enumerate(axes):
        sight, options, loss = sights[k], choices[k], losses[k]
        if not k:  # the first picture was looked at closely
            continue
        # The directions of the axis that match, either end first.
        lines, kept = options @ axis, []
        for i in np.argsort(loss):
            if loss[i] < OUTLIER and all(abs(lines[i] @ lines[j]) < 0.97 for j in kept):
                kept.append(int(i))
        turned = np.einsum("cij,rjk->crik", options[kept[:3]], rolls)
        rolled.append(turned.reshape(-1, 3, 3))
        bases.append(np.repeat(loss[kept[:3]], len(rolls)))
        outline, mark = sight.marks(view @ rolled[-1])
        given = np.repeat(outline[:: len(rolls)], len(rolls))
        outlines.append(np.maximum(outline - given, 0) / unit)
        marks.append(mark)
    # Differences below the error of the colors tell nothing.
    least = MARKS_ERROR**2
    told = [1 - (x.min() + least) / (np.median(x) + least) for x in marks]
    if not told or np.median(told) < MARKED:
        return choices, losses, None
    noise = max(float(np.median([x.min() for x in marks])), least)

    out_choices, out_losses, k = choices[:1], losses[:1], 0
    for sight in sights[1:]:
        shown = min(sight.share, 1.0)
        total = bases[k] + shown * outlines[k]
        total += shown * (marks[k] - marks[k].min()) / (0.15 * noise)
        kept = _unlike(rolled[k], total, ROLLED)
        out_choices.append(rolled[k][kept])
        out_losses.append(total[kept] - total[kept].min())
        k += 1
    return out_choices, out_losses, noise


def _turned(
    sights: list[_Sight],
    choices: list[np.ndarray],
    losses: list[np.ndarray],
    axes: np.ndarray,
) -> tuple[list[np.ndarray], list[np.ndarray], float | None]:
    """The rotations of a ball as the lines and letters on it tell, all of them tried, as
    ``_rolled`` gives them. Its outline shows nothing of them, its shades mislead."""
    rng = np.random.default_rng(0)
    everywhere = Rotation.random(ALL_TURNS, rng).as_matrix()
    ways = rng.normal(size=(NEXT_TURNS, 3))
    ways /= np.linalg.norm(ways, axis=1, keepdims=True)
    ways *= np.radians(NEXT) * rng.random((NEXT_TURNS, 1)) ** (1 / 3)
    ways = np.concatenate([np.eye(3)[None], Rotation.from_rotvec(ways).as_matrix()])
    steps = [
        Rotation.from_rotvec(np.radians(step) * np.concatenate([AXES, 0.58 * CORNERS]))
        for step in AROUND_TURNS
    ]

    def best(k: int, tries: np.ndarray) -> tuple[np.ndarray, np.ndarray, float]:
        """The best of (N, 3, 3) rotations in the scene, refined; their costs; and the
        usual cost of all."""
        marks = sights[k].marks
        tries = axes[k] @ tries
        cost = marks(tries)[1]
        usual = float(np.median(cost))
        kept = _unlike(tries, cost, ROLLED)
        tries, cost = tries[kept], cost[kept]
        rows = np.arange(len(tries))
        for moves in steps:
            nearby = np.einsum("nij,cjk->cnik", moves.as_matrix(), tries)
            more = marks(nearby.reshape(-1, 3, 3))[1].reshape(len(tries), -1)
            picked = more.argmin(axis=1)
            better = more[rows, picked] < cost
            tries = np.where(better[:, None, None], nearby[rows, picked], tries)
            cost = np.minimum(more[rows, picked], cost)
        return axes[k].T @ tries, cost, usual

    def beside(k: int) -> np.ndarray:
        """Rotations around the best ones of a frame: those of the next frames."""
        return np.einsum("nij,cjk->cnik", ways, found[k][:3]).reshape(-1, 3, 3)

    found, costs, told = [], [], []
    for k, options in enumerate(choices):
        tries = [everywhere, options] + ([beside(k - 1)] if k else [])
        turns, cost, usual = best(k, np.concatenate(tries))
        order = np.argsort(cost)
        found.append(turns[order])
        costs.append(cost[order])
        told.append(1 - (cost.min() + DETAILS_ERROR) / (usual + DETAILS_ERROR))
    for k in range(len(found) - 1, -1, -1):  # and back: what follows is known too
        turns, cost = found[k], costs[k]
        if k + 1 < len(found):
            more, others, _ = best(k, beside(k + 1))
            turns, cost = np.concatenate([turns, more]), np.concatenate([cost, others])
        kept = _unlike(turns, cost, ROLLED)
        found[k], costs[k] = turns[kept], cost[kept]
    if np.median(told) < MARKED:
        return choices, losses, None
    noise = max(float(np.median([x.min() for x in costs])), DETAILS_ERROR)
    shown = [min(sight.share, 1.0) for sight in sights]
    out = [s * (x - x.min()) / (0.15 * noise) for s, x in zip(shown, costs)]
    return found, out, noise


def _unlike(rotations: np.ndarray, costs: np.ndarray, count: int) -> list[int]:
    """The best (N, 3, 3) rotations, up to ``count``, 15 degrees apart or more."""
    kept: list[int] = []
    for i in np.argsort(costs):
        traces = np.einsum("nij,ij->n", rotations[kept], rotations[i])
        if (traces < 1 + 2 * np.cos(np.radians(15.0))).all():
            kept.append(int(i))
        if len(kept) == count:
            break
    return kept


def _closer(
    times: np.ndarray,
    looks: list[tuple[_Sight, np.ndarray]],
    choices: list[np.ndarray],
    spins: list[Callable[[np.ndarray], np.ndarray]],
    step: float,
    unit: float,
    noise: float | None,
) -> tuple[list[np.ndarray], list[np.ndarray]]:
    """The choices of (F,) frames, and those that match the pictures best around some
    spins, all with new losses.

    Args:
        looks: (F,) what the pictures tell, and the rotations to the camera.
        step: Degrees by which the rotations of the spins are turned.
        unit, noise: See ``_rolled``. Without marks, all the colors tell.
    """
    turns = np.radians(step) * np.concatenate([np.zeros((1, 3)), np.eye(3), -np.eye(3)])
    turns = Rotation.from_rotvec(turns).as_matrix()
    out_choices, out_losses = [], []
    paths = np.stack([spin(times) for spin in spins], axis=1)  # (F, S, 3, 3)
    for path, (sight, view), options in zip(paths, looks, choices, strict=True):
        tries = np.einsum("nij,sjk->snik", turns, path).reshape(-1, 3, 3)
        views = view @ np.concatenate([options, tries])
        if noise is None:
            total = sight.colors(views) / unit
        else:
            outline, mark = sight.marks(views)
            total = outline / unit + mark / (0.15 * noise)
        total = min(sight.share, 1.0) * (total - total.min())
        given, tried = np.split(total, [len(options)])
        best = tried.reshape(len(path), -1).argmin(axis=1)
        best += len(turns) * np.arange(len(path))
        out_choices.append(np.concatenate([options, tries[best]]))
        out_losses.append(np.concatenate([given, tried[best]]))
    return out_choices, out_losses


def is_ball(points: np.ndarray) -> bool:
    """Whether (N, 3) points look the same, but for their colors, from all sides."""
    values = np.linalg.eigvalsh(np.cov(points.T))
    return bool(values[2] < ROUND**2 * values[0])


def _own_axis(points: np.ndarray) -> np.ndarray:
    """(3,) the axis about which (N, 3) points are the most symmetric: the long one of a
    football, the short one of a disc."""
    values, axes = np.linalg.eigh(np.cov(points.T))
    long = values[2] / values[1] > values[1] / values[0]
    return axes[:, 2 if long else 0]


def _spin(
    times: np.ndarray,
    choices: list[np.ndarray],
    losses: list[np.ndarray],
    axis: np.ndarray,
    rival_loss: float = RIVAL_LOSS,
) -> list[tuple[Callable[[np.ndarray], np.ndarray], float]]:
    """The rotations of a free object, as functions of the frames, that explain (F,)
    frames best, the best one first, and how much worse they do. It turns as a top does: about its own axis, which itself turns about a
    fixed direction (a ball that wobbles), or one that changes slowly (the nose of a ball
    follows its path). None at all if this does not explain most of the frames.

    Args:
        times: (F,) frames, in order.
        choices: (F,) the rotations that match their pictures, (C, 3, 3) each.
        losses: (F,) how much less than the best one each of them does, (C,).
        axis: (3,) the axis of the object, in its own frame.
        rival_loss: How much worse than the best one the others may do.
    """

    def cost(gaps: np.ndarray, k: int) -> np.ndarray:
        """(...) losses of a frame from (..., C) angles to its choices."""
        away = np.minimum((np.degrees(gaps) / SPIN_ERROR) ** 2, OUTLIER)
        return (away + np.minimum(losses[k], OUTLIER) / 2).min(axis=-1)

    def slow(speeds: np.ndarray) -> np.ndarray:
        """Losses of speeds: slower ones are preferred."""
        return len(times) * 0.5 * (np.degrees(speeds) / FAST) ** 2

    # Every pair of choices of successive frames, with every spin, may be the motion: how
    # well does it explain the others, if it is steady?
    starts, rates, own = [], [], []
    for k in range(len(times) - 1):
        a, b, gap = choices[k], choices[k + 1], times[k + 1] - times[k]
        for spin in SPINS:
            back = Rotation.from_rotvec(-spin * gap * axis).as_matrix()
            between = np.einsum("bij,jl,akl->abik", b, back, a).reshape(-1, 3, 3)
            rate = Rotation.from_matrix(between).as_rotvec() / gap
            first = Rotation.from_rotvec(rate * (times[0] - times[k])).as_matrix()
            first = first @ np.repeat(a, len(b), axis=0)
            first = first @ Rotation.from_rotvec(
                spin * (times[0] - times[k]) * axis
            ).as_matrix()  # fmt: skip
            starts.append(first)
            rates.append(rate)
            own.append(np.full(len(rate), spin))
    start, rate, spins = (np.concatenate(x) for x in (starts, rates, own))
    total = slow(np.linalg.norm(rate, axis=1)) + slow(spins)
    for k, t in enumerate(times):
        turned = Rotation.from_rotvec(rate * (t - times[0])).as_matrix() @ start
        turned = turned @ Rotation.from_rotvec(
            np.outer(spins * (t - times[0]), axis)
        ).as_matrix()  # fmt: skip
        traces = np.einsum("hij,cij->hc", turned, choices[k])
        total += cost(np.arccos(np.clip((traces - 1) / 2, -1, 1)), k)

    def rotations(params: np.ndarray, at: np.ndarray) -> Rotation:
        # The turn of the axis, frame after frame, from the first one: on, and back.
        frames = np.arange(min(at.min(), times[0]), max(at.max(), times[-1]))
        shift = (frames + 0.5 - times.mean()) / (times[-1] - times[0])
        moves = Rotation.from_rotvec(params[3:6] + params[6:9] * shift[:, None])
        path = {times[0]: Rotation.from_rotvec(params[:3])}
        for k, t in enumerate(frames):
            if t >= times[0]:
                path[t + 1] = moves[k] * path[t]
        for k, t in reversed(list(enumerate(frames))):
            if t < times[0]:
                path[t] = moves[k].inv() * path[t + 1]
        about = Rotation.from_rotvec(np.outer(params[9] * (at - times[0]), axis))
        return Rotation.concatenate([path[t] for t in at]) * about

    def gaps(params: np.ndarray) -> list[np.ndarray]:
        """(F,) rotation vectors to the choices of each frame, (C, 3)."""
        path = rotations(params, times)
        return [
            (Rotation.from_matrix(options) * turn.inv()).as_rotvec()
            for options, turn in zip(choices, path, strict=True)
        ]

    def misfit(params: np.ndarray) -> np.ndarray:
        out = []
        for k, gap in enumerate(gaps(params)):
            angles = np.linalg.norm(gap, axis=1)
            out.append(gap[(np.degrees(angles) / SPIN_ERROR + losses[k] / 4).argmin()])
        # Nothing slows its spin down in the air: only the axis may turn otherwise.
        middle = rotations(params, times[len(times) // 2 :][:1]).apply(axis)
        slower = 2.0 * middle @ params[6:9]
        return np.concatenate([*out, 0.2 * params[6:9], slower, 0.02 * params[9:]])

    # The best ones, not too much alike.
    order = np.argsort(total)[:2000]
    chosen: list[int] = []
    for i in order:
        near = [
            np.linalg.norm(rate[i] - rate[j]) + abs(spins[i] - spins[j]) < 0.3
            and (start[i] * start[j]).sum() > 1 + 2 * np.cos(np.radians(45.0))
            for j in chosen
        ]
        if not any(near):
            chosen.append(int(i))
        if len(chosen) == STARTS:
            break
    found: list[tuple[float, np.ndarray]] = []
    for i in chosen:
        begin = Rotation.from_matrix(start[i]).as_rotvec()
        params = least_squares(
            misfit,
            np.concatenate([begin, rate[i], np.zeros(3), spins[i : i + 1]]),
            loss="soft_l1",
            f_scale=np.radians(SPIN_ERROR),
            max_nfev=25,
        ).x
        angles = [np.linalg.norm(gap, axis=1) for gap in gaps(params)]
        value = sum(cost(a, k) for k, a in enumerate(angles))
        value += slow(np.linalg.norm(params[3:6])) + slow(params[9])
        found.append((value, params))
    found.sort(key=lambda x: x[0])
    out: list[tuple[Callable[[np.ndarray], np.ndarray], float]] = []
    paths: list[Rotation] = []
    for value, params in found:
        closest = [np.linalg.norm(gap, axis=1).min() for gap in gaps(params)]
        path = rotations(params, times)
        if value > found[0][0] + rival_loss:
            break
        if np.degrees(np.median(closest)) > UNSTEADY or any(
            np.degrees(np.median((path * x.inv()).magnitude())) < SPIN_ERROR
            for x in paths
        ):
            continue
        paths.append(path)
        turned = lambda at, params=params: rotations(params, np.asarray(at)).as_matrix()
        out.append((turned, value - found[0][0]))
    return out[: RIVALS if np.isfinite(rival_loss) else None]


def _between(a: np.ndarray, b: np.ndarray, share: float) -> np.ndarray:
    """The (3, 3) rotation a ``share`` of the way from one to another."""
    turn = Rotation.from_matrix(b @ a.T).as_rotvec()
    return Rotation.from_rotvec(share * turn).as_matrix() @ a
