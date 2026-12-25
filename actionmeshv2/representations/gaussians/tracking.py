"""Follows a rigid object through a video, beside a character that holds or throws it.

ActionMeshV2 moves one asset, which it sees in a crop of 16 x 16 patches: a ball that
flies across the picture is about one of them. Here the object gets a motion of its own,
found from the pictures with ``matching.Matcher``:

1. at every frame, the rotations of the object that match its picture, and where it is
   in it. How far it is comes from its size in the picture, which is not precise;
2. held, the object goes with what touches it in the first frame; once free, it follows
   a parabola. The frame between the two is the one that explains the pictures best;
3. among the rotations of every frame, those that turn the most steadily are kept: many
   objects look the same from several sides (a football, end to end).
"""

import logging
from collections.abc import Callable
from dataclasses import dataclass
from functools import partial

import numpy as np
from actionmeshv2.representations.gaussians.gaussians import Gaussians
from actionmeshv2.representations.gaussians.matching import (
    Camera,
    Matcher,
    MEDIUM,
)
from PIL import Image
from scipy.optimize import least_squares
from scipy.spatial import cKDTree
from scipy.spatial.transform import Rotation

logger = logging.getLogger("actionmeshv2")

MIN_SEEN = 0.25  # of the object, for a frame to tell where it is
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
SPIN_BEGINS = 6.0  # loss of a frame that is not in the spin yet
STEADY, UNSTEADY = 5, 20.0  # frames needed to fit a spin, and degrees off to refuse it
# Turns about its own axis: degrees between those tried, and how many rotations are kept;
# how much the marks on the object have to tell some from others (0: nothing, 1: all)
ROLLS, ROLLED, MARKED = np.radians(np.arange(0, 360, 10)), 12, 0.2
MARKS_ERROR = 0.01  # least error expected of the colors of the marks
# Degrees by which an object may turn in a hand, in all and from one frame to the next;
# share of the object to see for its rotation to be known better than from the hand
SLIP, SLIDE, SHOWN = 30.0, 15.0, 0.4


@dataclass
class Track:
    """The motion of a rigid object.

    Attributes:
        matrices: (T, 4, 4) similarities from the frame of the asset to the scene.
        released: The last frame at which it is held; -1 if it never is, the last frame
            of the video if it always is.
        seen: (T,) booleans: the frames whose picture was used.
        gravity: Fall of the parabola, in units of the scene per frame squared.
    """

    matrices: np.ndarray
    released: int
    seen: np.ndarray
    gravity: float


@dataclass
class _Sight:
    """What the picture of a frame tells: ``count`` rotations to the camera, their
    costs, the pixels of the middle of the object, and its depth, for each. The share of
    the object that is seen, about. And what compares other rotations to the picture:
    refined, or by their outlines and by the marks on the object only."""

    costs: np.ndarray
    rotations: np.ndarray
    centers: np.ndarray
    depths: np.ndarray
    share: float
    compare: Callable[[np.ndarray], tuple[np.ndarray, np.ndarray]] | None = None
    marks: Callable[[np.ndarray], tuple[np.ndarray, np.ndarray]] | None = None


def track_object(
    gaussians: Gaussians,
    matrix: np.ndarray,
    frames: list[Image.Image],
    camera: Camera,
    others: list[Gaussians],
    hidden: list[np.ndarray],
) -> Track:
    """The motion of a rigid object from its place in the first frame.

    Args:
        gaussians: The object, in a frame of its own.
        matrix: (4, 4) similarity to the scene, at the first frame (``match_object``).
        frames: (T,) RGBA pictures, their alphas the masks of the object, empty where it
            is not seen.
        camera: The camera, which does not move.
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

    holds = _holds(points, start, length, others)
    sights = _look(gaussians, scale, first, start, frames, camera, hidden, length)
    released, hold, path, gravity = _release(sights, holds, camera, length)
    if released > 0:
        holds[hold] = _undrifted(sights, holds[hold], camera, released)
        released, _, path, gravity = _release(sights, [holds[hold]], camera, length)
    centers = path.copy()
    held = np.arange(len(frames)) <= released
    centers[held] = _as_seen(holds[hold].centers, sights, camera, held)[held]
    axis = _own_axis(solid)
    rotations = _rotations(sights, first, holds[hold].turns, released, camera, axis)

    matrices = np.tile(np.eye(4), (len(frames), 1, 1))
    matrices[:, :3, :3] = scale * rotations
    matrices[:, :3, 3] = centers - scale * np.einsum("tij,j->ti", rotations, middle)
    matrices[0] = matrix
    seen = np.array([sight is not None for sight in sights])
    logger.info(
        f"Object: seen in {seen.sum()} of {len(frames)} frames, "
        + (
            "held all along"
            if released == len(frames) - 1
            else "never held" if released < 0 else f"released after frame {released}"
        )
    )
    return Track(matrices, released, seen, gravity)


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


def _look(
    gaussians: Gaussians,
    scale: float,
    first: np.ndarray,
    start: np.ndarray,
    frames: list[Image.Image],
    camera: Camera,
    hidden: list[np.ndarray],
    length: float,
) -> list[_Sight | None]:
    """What each picture tells of the object, None where too little of it is seen."""
    axes = camera.viewmat[:3, :3]
    pixels, depths = camera.project(start[None])
    depth, before = float(depths[0]), [axes @ first]
    sights: list[_Sight | None] = [
        _Sight(np.zeros(1), before[0][None], pixels, depths, 1.0)  # known
    ]
    for t in range(1, len(frames)):
        mask = np.asarray(frames[t].getchannel("A")) > 127
        size = camera.intrinsics[0, 0] * length / depth
        share = float(mask.sum()) / (0.45 * size**2)
        if share < MIN_SEEN:
            sights.append(None)
            continue
        matcher = Matcher(gaussians, frames[t], camera, hidden[t])
        found = matcher.search(depth, scale, SEARCHED, before)[:KEPT]
        costs = np.array([cost for cost, _, _ in found])
        rotations = np.array([rotation for _, rotation, _ in found])
        centers = np.array([matcher.center(params) for _, _, params in found])
        scales = np.array([matcher.scale(params, depth) for _, _, params in found])
        found_depths = depth * scale / scales
        compare = partial(_compared, matcher, depth, scale)
        marks = partial(_marks, matcher, found_depths[0], scale, centers[0])
        sights.append(
            _Sight(costs, rotations, centers, found_depths, share, compare, marks)
        )
        depth = float(np.clip(sights[-1].depths[0], 0.8 * depth, 1.25 * depth))
        before = list(rotations[:3])
    return sights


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
    matcher: Matcher,
    depth: float,
    scale: float,
    center: np.ndarray,
    rotations: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """(V,) costs of the outlines and (V,) of the marks of an object at a known place,
    for (V, 3, 3) rotations to the camera."""
    params = matcher.starts(rotations, depth, scale)
    params[:, 3:5] = (center - np.array(matcher.box[:2])) / matcher.box[2]
    views = [matcher.view(r, p, depth) for r, p in zip(rotations, params, strict=True)]
    return matcher.compare_marks(np.array(views))


# ----------------------------------------------------------------------
# Held, then free
# ----------------------------------------------------------------------


def _release(
    sights: list[_Sight | None], holds: list[_Hold], camera: Camera, length: float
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
        shown, far = camera.project(places)
        size = camera.intrinsics[0, 0] * length / far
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
        far = camera.project(hold.centers[seen])[1]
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
    sights: list[_Sight | None], hold: _Hold, camera: Camera, released: int
) -> _Hold:
    """What holds the object, at the depth that the size of the object in the pictures
    tells. The motion of a character is seen from one side only: the depth of a hand
    drifts, slowly and steadily. What is wrong from the first frames on is rather the
    size measured, and is left."""
    seen = [t for t in range(1, released + 1) if sights[t] is not None]
    if len(seen) < STEADY:
        return hold
    far = camera.project(hold.centers)[1]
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
    eye = -camera.viewmat[:3, :3].T @ camera.viewmat[:3, 3]
    centers = eye + np.exp(drift)[:, None] * (hold.centers - eye)
    return _Hold(centers, hold.turns)


def _as_seen(
    places: np.ndarray, sights: list[_Sight | None], camera: Camera, held: np.ndarray
) -> np.ndarray:
    """(T, 3) places at the depth of the given ones, moved to where the pictures show the
    object; by as much as in the frames around where they do not."""
    shown, depths = camera.project(places)
    known = np.array([s is not None and s.share > 0.5 for s in sights]) & held
    times = np.arange(len(sights))
    shifts = np.zeros((len(sights), 2))
    for t in np.flatnonzero(known):
        shifts[t] = sights[t].centers[0] - shown[t]
    for column in shifts.T:
        column[:] = np.interp(times, times[known], column[known])
    rays = np.column_stack([shown + shifts, np.ones(len(shown))])
    rays = np.linalg.solve(camera.intrinsics, rays.T).T
    into_scene = np.linalg.inv(camera.viewmat)
    return (depths[:, None] * rays) @ into_scene[:3, :3].T + into_scene[:3, 3]


# ----------------------------------------------------------------------
# Rotations
# ----------------------------------------------------------------------


def _rotations(
    sights: list[_Sight | None],
    first: np.ndarray,
    turns: np.ndarray,
    released: int,
    camera: Camera,
    axis: np.ndarray,
) -> np.ndarray:
    """(T, 3, 3) rotations of the object in the scene: of those that match each picture,
    the ones that make it turn the most steadily; with what holds it, or steadily, where
    it is not seen.

    Args:
        first: (3, 3) its rotation at the first frame.
        turns: (T, 3, 3) rotations from it of what holds the object.
        axis: (3,) that of the object about which it is the most symmetric.
    """
    axes = camera.viewmat[:3, :3]
    seen = [
        t
        for t, sight in enumerate(sights)
        if sight is not None and (t > released or sight.share > SHOWN)
    ]
    choices = [axes.T @ sights[t].rotations for t in seen]
    noise = np.median([sights[t].costs[0] for t in seen[1:]] or [1.0])
    losses = []
    # Held, it turns about as what holds it: more choices, and a reason to choose.
    for k, t in enumerate(seen):
        costs, shown = sights[t].costs, min(sights[t].share, 1.0)
        if 0 < t <= released:
            more, others = sights[t].compare(axes @ turns[t] @ first)
            costs = np.append(costs, more)
            choices[k] = np.concatenate([choices[k], axes.T @ others])
        losses.append(shown * (costs - costs.min()) / (0.15 * noise))
    choices, losses = _rolled(
        [sights[t] for t in seen], choices, losses, axis, axes, 0.15 * noise
    )
    for k, t in enumerate(seen):
        if 0 < t <= released:
            grip, shown = turns[t] @ first, min(sights[t].share, 1.0)
            slips = Rotation.from_matrix(choices[k] @ grip.T).magnitude()
            slips = np.minimum((np.degrees(slips) / SLIP) ** 2, OUTLIER)
            losses[k] += (1.2 - shown) * slips  # mostly when little of it is seen

    free = [k for k, t in enumerate(seen) if t > released]
    spin = None
    if len(free) >= STEADY:
        times = np.array([seen[k] for k in free])
        spin = _spin(times, [choices[k] for k in free], [losses[k] for k in free], axis)
    begins = released  # last frame before the spin: the fingers may still turn it
    if spin is not None:
        for k in free:
            turn = spin(np.array([seen[k]]))
            gaps = Rotation.from_matrix(choices[k] @ turn[0].T).magnitude()
            if ((np.degrees(gaps) / SPIN_ERROR) ** 2 + losses[k]).min() < SPIN_BEGINS:
                break
            begins = seen[k]
        # What comes before leads to it.
        for k in free:
            if seen[k] > begins:
                choices[k] = spin(np.array([seen[k]]))
                losses[k] = np.zeros(1)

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
        if b <= released:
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
            error = HELD_TURN
            if seen[k + 1] > released:  # a throw makes it spin at once
                error = FREE_TURN if seen[k - 1] >= released else RELEASE_TURN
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
    out = np.empty((len(sights), 3, 3))
    for t in range(len(sights)):
        if spin is not None and t > begins:
            out[t] = spin(np.array([t]))[0]
        elif t in known:
            out[t] = known[t]
        if t in known or (spin is not None and t > begins):
            continue
        before = max(s for s in seen if s < t)
        after = min((s for s in seen if s > t), default=None)
        if t <= released:
            # With what holds it, corrected as in the frames around.
            fixes = [known[before] @ (turns[before] @ first).T]
            share = 0.0
            if after is not None and after <= released:
                fixes.append(known[after] @ (turns[after] @ first).T)
                share = (t - before) / (after - before)
            fix = _between(fixes[0], fixes[-1], share)
            out[t] = fix @ turns[t] @ first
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
) -> tuple[list[np.ndarray], list[np.ndarray]]:
    """The choices of every frame turned about the axis of the object as its marks tell,
    and their losses. The outline does not show such a turn, and the light misleads: the
    highlight of a shiny ball stays on top of it however it spins. The same choices, if
    nothing is drawn on the object.

    Args:
        choices, losses: (F,) rotations in the scene, (C, 3, 3) each, and (C,).
        axis: (3,) that of the object about which it is the most symmetric.
        axes: (3, 3) rotation of the camera.
        unit: Difference of costs that counts as a loss of 1.
    """
    across = np.linalg.svd(axis[None])[2][1]
    rolls = Rotation.from_rotvec(np.outer(ROLLS, axis))
    ends = Rotation.from_rotvec(np.pi * across) * rolls
    rolls = np.concatenate([rolls.as_matrix(), ends.as_matrix()])
    rolled, bases, outlines, marks = [], [], [], []
    for sight, options, loss in zip(sights, choices, losses, strict=True):
        if sight.marks is None:
            continue
        # The directions of the axis that match, either end first.
        lines, kept = options @ axis, []
        for i in np.argsort(loss):
            if loss[i] < OUTLIER and all(abs(lines[i] @ lines[j]) < 0.97 for j in kept):
                kept.append(int(i))
        turned = np.einsum("cij,rjk->crik", options[kept[:3]], rolls)
        rolled.append(turned.reshape(-1, 3, 3))
        bases.append(np.repeat(loss[kept[:3]], len(rolls)))
        outline, mark = sight.marks(axes @ rolled[-1])
        given = np.repeat(outline[:: len(rolls)], len(rolls))
        outlines.append(np.maximum(outline - given, 0) / unit)
        marks.append(mark)
    # Differences below the error of the colors tell nothing.
    least = MARKS_ERROR**2
    told = [1 - (x.min() + least) / (np.median(x) + least) for x in marks]
    if not told or np.median(told) < MARKED:
        return choices, losses
    noise = max(float(np.median([x.min() for x in marks])), least)

    out_choices, out_losses, k = [], [], 0
    for sight, options, loss in zip(sights, choices, losses, strict=True):
        if sight.marks is None:
            out_choices.append(options)
            out_losses.append(loss)
            continue
        shown = min(sight.share, 1.0)
        total = bases[k] + shown * outlines[k]
        total += shown * (marks[k] - marks[k].min()) / (0.15 * noise)
        kept = []
        for i in np.argsort(total):
            traces = np.einsum("nij,ij->n", rolled[k][kept], rolled[k][i])
            if (traces < 1 + 2 * np.cos(np.radians(15.0))).all():
                kept.append(int(i))
            if len(kept) == ROLLED:
                break
        out_choices.append(rolled[k][kept])
        out_losses.append(total[kept] - total[kept].min())
        k += 1
    return out_choices, out_losses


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
) -> Callable[[np.ndarray], np.ndarray] | None:
    """The rotations of a free object, as a function of the frames, that explain (F,)
    frames best. It turns as a top does: about its own axis, which itself turns about a
    fixed direction (a ball that wobbles), or one that changes slowly (the nose of a ball
    follows its path). None if this does not explain most of the frames.

    Args:
        times: (F,) frames, in order.
        choices: (F,) the rotations that match their pictures, (C, 3, 3) each.
        losses: (F,) how much less than the best one each of them does, (C,).
        axis: (3,) the axis of the object, in its own frame.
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
    order = np.argsort(total)[:400]
    chosen: list[int] = []
    for i in order:
        near = [
            np.linalg.norm(rate[i] - rate[j]) + abs(spins[i] - spins[j]) < 0.3
            for j in chosen
        ]
        if sum(near) < 2:
            chosen.append(int(i))
        if len(chosen) == STARTS:
            break
    best = (np.inf, np.zeros(10))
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
        if value < best[0]:
            best = (value, params)
    closest = [np.linalg.norm(gap, axis=1).min() for gap in gaps(best[1])]
    if np.degrees(np.median(closest)) > UNSTEADY:
        return None
    return lambda at: rotations(best[1], np.asarray(at)).as_matrix()


def _between(a: np.ndarray, b: np.ndarray, share: float) -> np.ndarray:
    """The (3, 3) rotation a ``share`` of the way from one to another."""
    turn = Rotation.from_matrix(b @ a.T).as_rotvec()
    return Rotation.from_rotvec(share * turn).as_matrix() @ a
