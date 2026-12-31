"""Follows a stick (a bat, a club, a racket's handle) that a character swings and drops.

How large a compact object looks tells how far it is (``tracking``). A stick that points at
the camera looks short, not far: its outline tells the line on which it lies, where its
ends are, and by how much it leans toward the camera or away from it, but not which of the
two, nor its distance. This comes from the rest:

1. ``_guesses``: at every frame, the places that match the outline;
2. ``_chosen``: among them, those that turn steadily, with the hands on it at first;
3. ``_free``: from the release to the ground, one parabola and one steady turn explain all
   the pictures. The frames that they explain tell when it is let go, and when it lands;
4. ``_held``: before, both hands lie on it, each at a place of its own, and tell how far
   it is; then the parabola starts from there;
5. ``_landed``: after, its lowest end is on the ground.

It is as round as a stick: how it rolls about its own axis is not looked for.
"""

import logging
from collections.abc import Callable
from dataclasses import dataclass, replace
from typing import TYPE_CHECKING

import numpy as np
from scipy.ndimage import distance_transform_edt, map_coordinates
from scipy.ndimage import maximum_filter, minimum_filter
from scipy.optimize import least_squares
from scipy.sparse import lil_matrix
from scipy.spatial.transform import Rotation

if TYPE_CHECKING:
    from actionmeshv2.representations.gaussians.cameras import Cameras

logger = logging.getLogger("actionmeshv2")

SLENDER = 0.2  # second dimension of a stick at most, as a share of its length
STATIONS, SAMPLES = 29, 90  # along it, and of the pixels of an outline
FEWEST = 100  # pixels that tell something
# Errors expected of the place of a hand on the stick, in lengths of it; those of its
# distance; past how many of them a hand counts little: it has let go
HAND, HAND_DEPTH, OFF = 0.12, 0.10, 2.0
# Pixels of the squares in which the character is the closest to the camera, and error of
# this distance, in lengths of the stick: where it hides the stick, it is in front, and
# where the stick is seen over it, it is behind
CELL, BEHIND = 8, 0.12
# How much the colors tell where along the stick a pixel is; the least difference between
# those of its parts, of 255, in the asset and in a picture; the least share of the changes of
# color along an outline that one border explains
COLORED, PLAIN, FAINT, BORDER = 5.0, 40.0, 15.0, 0.5
FRONT = 0.05  # lengths by which a part of it is in front of another
HUE = 0.3  # share of a difference of color that is not of brightness, to use this alone
GRIPS = (0.03, 0.13), (0.13, 0.32)  # where the two hands may be
GRIPPED = 0.35  # of its length, from the first end: where the hands may be
LEANS = np.radians(np.linspace(-84, 84, 13))  # tried, toward the camera and away
# How much more a place may cost than the best one of its frame to be kept; error of the
# leans that are asked for
KEPT, LEANT = 8.0, 0.02
# Per frame: a turn that is usual in a swing, and a change of it
TURN, CHANGE = np.radians(40.0), np.radians(12.0)
# Pixels by which a free flight may miss the outline, for a picture 1000 pixels high; frames
# that it lasts at least; what a frame may cost to be a part of it: held, or on the ground,
# the stick may be anywhere
MISSED, SHORTEST, WORTH = 1.5, 10, 2.0
EXPECTED = 0.2  # what it costs when the flight already says where the stick is
FALL_ERROR = 0.3  # of the fall, as a share of it, when another object tells it
# Between the hold and the flight: errors of the place, of the axis, and of the turn per
# frame, which the last frames before tell
JOINED, JOINED_TURN, JOINED_SPIN, SPUN = 0.03, 0.4, np.radians(5.0), 6
# Second differences expected, in lengths per frame squared: held, and on the ground
SWING, SETTLE = 0.05, 0.03
# Error of the height of the ground, in lengths of the stick; where it lands, the ground may
# be this much higher or lower than under the character
GROUND, UNEVEN = 0.03, 0.3
OPENS = 0.16  # lengths by which a hand leaves its place on the stick when it opens
# A ball that is hit: frames before and after that tell its ways, least change of its speed,
# as a share of it, and most lengths of the stick between them
HIT, TURNED, BESIDE = 3, 0.5, 0.15


@dataclass
class Stick:
    """The shape of a stick, along its axis.

    Attributes:
        end: (3,) its first end, in the frame of the asset.
        axis: (3,) unit vector to the other one.
        length: Between them.
        stations: (S,) distances from the first end.
        radii: (S,) there.
        balance: That of its center of mass.
        shades: (S,) from 0 to 1 between its two main colors, there. None: it has one.
        contrast: (3,) from the one to the other, in RGB.
    """

    end: np.ndarray
    axis: np.ndarray
    length: float
    stations: np.ndarray
    radii: np.ndarray
    balance: float
    shades: np.ndarray | None = None
    contrast: np.ndarray | None = None

    @staticmethod
    def of(solid: np.ndarray, colors: np.ndarray) -> "Stick | None":
        """That of (N, 3) points, with their colors in RGB up to 255; None if they are not
        one. It is held by its thinner half: this is where its first end is."""
        middle = solid.mean(axis=0)
        axes = np.linalg.svd(solid - middle, full_matrices=False)[2]
        low, high = np.quantile((solid - middle) @ axes.T, [0.002, 0.998], axis=0)
        if (high - low)[1] > SLENDER * (high - low)[0]:
            return None
        axis, length = axes[0], float((high - low)[0])
        end = middle + low[0] * axis
        end = end + axes[1:].T @ ((low + high)[1:] / 2)
        along = (solid - end) @ axis
        away = np.linalg.norm(solid - end - along[:, None] * axis, axis=1)
        stations = np.linspace(0.012, 0.988, STATIONS) * length
        near = np.abs(along[None] - stations[:, None]) < 0.02 * length
        radii = np.array(
            [np.quantile(away[x], 0.8) if x.any() else np.nan for x in near]
        )
        known = np.isfinite(radii)
        radii = np.interp(stations, stations[known], radii[known])
        half = STATIONS // 2
        if radii[:half].mean() > radii[-half:].mean():
            end, axis, along, radii = (
                end + length * axis,
                -axis,
                length - along,
                radii[::-1],
            )
            near = near[::-1]
        balance = float((radii**2 * stations).sum() / (radii**2).sum())
        own = np.array([np.median(colors[x], axis=0) for x in near if x.any()])
        out = Stick(end, axis, length, stations, radii, balance)
        if len(own) < STATIONS:
            return out
        main = np.linalg.svd(own - own.mean(axis=0), full_matrices=False)[2][0]
        low, high = np.quantile(own @ main, [0.1, 0.9])
        if high - low >= PLAIN:
            out.shades = np.clip((own @ main - low) / (high - low), 0, 1)
            out.contrast = main
        return out

    def scaled(self, scale: float) -> "Stick":
        """The same one, larger: only its sizes are."""
        sizes = self.stations * scale, self.radii * scale, self.balance * scale
        colors = self.shades, self.contrast
        return Stick(self.end, self.axis, self.length * scale, *sizes, *colors)


@dataclass
class Swing:
    """The motion of a stick.

    Attributes:
        ends: (T, 3) its first end; axes: (T, 3) unit vectors to the other one.
        released: The last frame at which it is held.
        landed: The first one at which it has touched the ground; T if there is none.
        grips: (K,) the place of each hand on it, from the first end.
        holding: (K, T) booleans: the frames at which each hand holds it.
        seen: (T,) booleans.
        fall: Of its parabola, in units of the scene per frame squared.
        missed: (T,) pixels between it and its outline.
    """

    ends: np.ndarray
    axes: np.ndarray
    released: int
    landed: int
    grips: np.ndarray
    holding: np.ndarray
    seen: np.ndarray
    fall: float
    missed: np.ndarray


class _Outline:
    """How far a stick is from its outline in the picture of a frame."""

    def __init__(
        self,
        stick: Stick,
        mask: np.ndarray,
        hidden: np.ndarray,
        view: np.ndarray,
        intrinsics: np.ndarray,
        points: np.ndarray,
        shades: np.ndarray | None,
    ) -> None:
        rows, columns = np.nonzero(mask)
        some = np.random.default_rng(0).permutation(len(rows))[:SAMPLES]
        self.pixels = np.column_stack([columns, rows])[some].astype(float)
        self.seen = len(some) > 0
        if not self.seen:  # not seen: it is hidden
            self.pixels = np.full((1, 2), np.nan)
        self.shades = None
        if shades is not None and len(some):
            self.shades = shades[rows[some], columns[some]]
        free = ~(mask | hidden)
        # Only what is around it is needed: farther, it grows as from the border.
        self.outside = distance_transform_edt(free).astype(np.float32)
        self.stick, self.view, self.intrinsics = stick, view, intrinsics
        self.unit = mask.shape[0] / 1000
        # Where the character hides it, and how far the character is there.
        self.hides, self.shows = hidden & ~mask, mask
        seen = points @ view[:3, :3].T + view[:3, 3]
        shown = seen[:, :2] / seen[:, 2:] * intrinsics[0, 0] + intrinsics[:2, 2]
        cells = (shown // CELL).astype(int)
        size = np.array(mask.shape[::-1]) // CELL + 1
        inside = ((cells >= 0) & (cells < size)).all(axis=1)
        front = np.full(size[::-1], np.inf)
        columns, rows = cells[inside].T
        np.minimum.at(front, (rows, columns), seen[inside, 2])
        rear = np.full(size[::-1], -np.inf)
        np.maximum.at(rear, (rows, columns), seen[inside, 2])
        self.back = maximum_filter(np.where(np.isfinite(front), front, -np.inf), 3)
        # Its model may be a little beside its picture: the closest of its points counts.
        if inside.any():
            bare = ~np.isfinite(front)
            near = distance_transform_edt(bare, return_indices=True)[1]
            front, rear = front[tuple(near)], rear[tuple(near)]
        # The first part of the stick may be in a hand; the rest is not in a body.
        self.front, self.rear = minimum_filter(front, 3), minimum_filter(rear, 3)

    def __call__(self, end: np.ndarray, axis: np.ndarray) -> np.ndarray:
        """Errors in pixels, for a picture 1000 pixels high, over the root of their
        number: of the outline out of the stick, then of the stick out of it. Then how far
        it is in front of what hides it, or behind what it hides. Then those of the
        colors."""
        turn, shift = self.view[:3, :3], self.view[:3, 3]
        points = end + self.stick.stations[:, None] * axis
        points = points @ turn.T + shift
        depths = np.maximum(points[:, 2], 1e-2 * abs(shift[2]) + 1e-6)
        focal = self.intrinsics[0, 0]
        shown = points[:, :2] / depths[:, None] * focal + self.intrinsics[:2, 2]
        radii = focal * self.stick.radii / depths
        aways = np.linalg.norm(self.pixels[:, None] - shown[None], axis=2) - radii
        weights = np.exp((aways.min(axis=1, keepdims=True) - aways) / 2)
        weights = weights / weights.sum(axis=1, keepdims=True)
        away = (aways * weights).sum(axis=1)
        wrong = np.zeros(len(away))
        if self.shades is not None:
            # Seen from an end, the closest part hides the others.
            covers = 1 / (1 + np.exp(np.clip(2 * aways, -30, 30)))
            covers = covers * np.exp(
                (depths.min() - depths) / (FRONT * self.stick.length)
            )
            covers = covers + 1e-6 * weights
            covers = covers / covers.sum(axis=1, keepdims=True)
            wrong = COLORED * (covers @ self.stick.shades - self.shades)
            wrong = np.nan_to_num(wrong)
        across = turn @ axis
        across = np.array([-across[1], across[0]])
        across = across / (np.linalg.norm(across) + 1e-3) * 0.8 * radii[:, None]
        inside = np.concatenate([shown, shown + across, shown - across])
        height, width = self.outside.shape
        out = map_coordinates(
            self.outside, [inside[:, 1], inside[:, 0]], order=1, mode="nearest"
        )
        out[((inside < 0) | (inside > (width - 1, height - 1))).any(axis=1)] = 0
        away = np.nan_to_num(np.maximum(away - 1, 0)) / np.sqrt(len(away))
        columns, rows = np.clip(shown, 0, (width - 1, height - 1)).astype(int).T
        cells = rows // CELL, columns // CELL
        gripped = self.stick.stations < GRIPPED * self.stick.length
        front = np.where(gripped, self.front[cells], self.rear[cells]) - depths
        back = depths - self.back[cells]
        front = np.where(self.hides[rows, columns] & np.isfinite(front), front, 0)
        back = np.where(self.shows[rows, columns] & np.isfinite(back), back, 0)
        front = np.maximum(front, back) / (BEHIND * self.stick.length)
        front = _less(np.maximum(front, 0), 5.0)
        out, front = out / np.sqrt(len(out)), front / np.sqrt(len(front))
        wrong = wrong / np.sqrt(len(wrong))
        return np.concatenate([away / self.unit, out / self.unit, front, wrong])

    def missed(self, end: np.ndarray, axis: np.ndarray) -> float:
        """About how many pixels it is off."""
        return float(np.linalg.norm(self(end, axis)[: len(self.pixels) + 3 * STATIONS]))


def _unit(vector: np.ndarray) -> np.ndarray:
    return vector / np.linalg.norm(vector, axis=-1, keepdims=True)


def _turn(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """(3,) the rotation vector from a unit vector to another."""
    cross = np.cross(a, b)
    sine = np.linalg.norm(cross)
    return cross / max(sine, 1e-9) * np.arctan2(sine, a @ b)


def _less(errors: np.ndarray, past: float) -> np.ndarray:
    """The same ones, but those past this count little."""
    return past * np.sign(errors) * np.sqrt(np.log1p((errors / past) ** 2))


def follow_stick(
    stick: Stick,
    pictures: list[np.ndarray],
    hidden: list[np.ndarray],
    cameras: "Cameras",
    hands: np.ndarray,
    points: list[np.ndarray],
    ground: float,
    times: np.ndarray,
    fall: float | None,
    height: float,
) -> Swing:
    """The motion of a stick that is held from the first frame.

    Args:
        stick: Of its size in the scene.
        pictures: (T,) (H, W, 4) their alphas, up to 255, tell where they show it.
        hidden: (T,) (H, W) booleans, where something may hide it.
        hands: (K, T, 3) the middle of each hand that may hold it.
        points: (T,) (N, 3) those of the character.
        ground: Height of the ground.
        times: (T,) those of the frames, counting the ones missing from the video.
        fall: That of another object, per frame squared. None: about that of a video at
            its true speed, or up to twice slower.
        height: That of the character, for the fall if it is not known.
    """
    count, masks = len(pictures), [x[..., 3] > 127 for x in pictures]
    seen = np.array([mask.sum() >= FEWEST for mask in masks])
    outlines = {
        t: _Outline(
            stick,
            masks[t],
            hidden[t],
            cameras.viewmats[t],
            cameras.intrinsics,
            points[t],
            _shades(stick, pictures[t], masks[t]),
        )
        for t in range(count)
    }
    known = {t: outlines[t] for t in np.flatnonzero(seen).tolist()}
    error = FALL_ERROR if fall else 1.0
    fall = fall or 9.81 / 40**2 * height / 1.7
    # The two hands may be on it in one order or the other: which one, all the frames tell.
    orders = (
        [np.array([0, 1]), np.array([1, 0])] if len(hands) > 1 else [np.zeros(1, int)]
    )
    frames = range(min(known), max(known) + 1)
    found = []
    for order in orders:
        guesses = _all_guesses(stick, outlines, hands, order, frames)
        found.append((*_chosen(guesses, times), order))
    chosen, _, order = min(found, key=lambda x: x[1])

    flight, released, landed = None, count - 1, count
    free = _free(stick, known, chosen, hands, times, fall, error)
    if free is not None:
        flight, first, last = free
        released, landed = first - 1, last + 1
    ends, axes = _filled(chosen, np.arange(count), times)
    held = stick, outlines, cameras, hands, order, times, released
    grips, _ = _held(*held, ends, axes)
    if flight is not None:
        # Pictures hardly tell a flight from the same one that leans the other way: the
        # stick goes on turning as it did when it was held.
        before = range(max(released - SPUN, 0), released)
        spins = [
            _turn(axes[t], axes[t + 1]) / (times[t + 1] - times[t]) for t in before
        ]
        spin = np.mean(spins, axis=0) if spins else np.zeros(3)
        spin = spin - (spin @ axes[released]) * axes[released]
        join = ends[released], axes[released], spin, times[released]
        shown = [t for t in range(first, last + 1) if t in known]
        middle = (first + last) // 2
        ways = []
        for start in (flight, _mirrored(flight, times[middle], cameras.eyes[middle])):
            way, cost = _refined(stick, known, shown, times, start, fall, error, join)
            own = ends.copy(), axes.copy()
            for t in range(first, last + 1):
                own[0][t], own[1][t] = way(times[t])
            grips, more = _held(*held, *own, after=min(2, last + 1 - first))
            ways.append((cost + more, way, *own, grips))
        logger.info(
            f"Stick: its fall costs {ways[0][0]:.1f}, mirrored {ways[1][0]:.1f}"
        )
        _, flight, ends, axes, grips = min(ways, key=lambda x: x[0])
        fall = flight.fall
        if landed < count:
            eye = cameras.eyes[landed]
            _landed(stick, known, chosen, times, landed, ground, ends, axes, eye)
    missed = np.array(
        [known[t].missed(ends[t], axes[t]) if t in known else 0 for t in range(count)]
    )
    holding = _holding(hands, ends, axes, grips, stick.length, released)
    logger.info(
        f"Stick: held up to frame {released}, on the ground from {landed}; "
        f"{np.median(missed[seen]):.1f} pixels off its outline, {missed.max():.1f} at most"
    )
    return Swing(
        ends, axes, released, landed, grips, holding, seen, float(fall), missed
    )


def _shades(stick: Stick, picture: np.ndarray, mask: np.ndarray) -> np.ndarray | None:
    """0 where a picture shows the part of the stick that has its first main color, 1 where
    it shows the other one, NaN at the border; None if it does not show both."""
    rows, columns = np.nonzero(mask)
    if stick.contrast is None or len(rows) < FEWEST:
        return None
    # The light changes more than the hue.
    hue = stick.contrast - stick.contrast.mean()
    hue = hue if np.linalg.norm(hue) > HUE else stick.contrast
    values = picture[rows, columns, :3] @ (hue / np.linalg.norm(hue))
    pixels = np.column_stack([columns, rows]) - [columns.mean(), rows.mean()]
    along = pixels @ np.linalg.svd(pixels, full_matrices=False)[2][0]
    along = (along - along.min()) / np.ptp(along)
    bins = np.minimum((along * 24).astype(int), 23)
    parts = [values[bins == k] for k in range(24)]
    places = np.array([k for k, x in enumerate(parts) if len(x) > 2])
    line = np.array([np.median(parts[k]) for k in places])
    best = (0.0, 0, 0.0)
    for k in range(2, len(line) - 1):
        gap = line[k:].mean() - line[:k].mean()
        best = max(
            best, (gap**2 * k * (len(line) - k) / len(line), k, gap), key=lambda x: x[0]
        )
    explained, k, gap = best
    if abs(gap) < FAINT or explained < BORDER * ((line - line.mean()) ** 2).sum():
        return None
    out = np.full(mask.shape, np.nan)
    side = (bins >= places[k]) == (gap > 0)
    near = np.abs(along * 24 - places[k]) < 1.5
    out[rows, columns] = np.where(near, np.nan, side)
    return out


# ----------------------------------------------------------------------
# Every picture alone
# ----------------------------------------------------------------------


def _guesses(
    stick: Stick, outline: _Outline, hands: np.ndarray, order: np.ndarray
) -> list[tuple[float, np.ndarray, np.ndarray]]:
    """Places of the stick that match an outline and lie in the hands, which count little
    if they are far, for several leans toward the camera: (cost, first end, axis)."""
    turn, shift = outline.view[:3, :3], outline.view[:3, 3]
    focal, center = outline.intrinsics[0, 0], outline.intrinsics[:2, 2]
    near = hands @ turn.T + shift
    depth = float(near[:, 2].mean())
    middle, long = outline.pixels.mean(axis=0), stick.length
    if outline.seen:
        line = np.linalg.svd(outline.pixels - middle, full_matrices=False)[2][0]
        lines = [line, -line]
    else:  # hidden: what hides it tells where it may be
        middle = (near[:, :2] / near[:, 2:] * focal + center).mean(axis=0)
        lines = [np.array(x, float) for x in ((1, 0), (0, 1), (-1, 0), (0, -1))]

    def errors(params: np.ndarray, lean: float) -> np.ndarray:
        end, axis = params[:3] * long, _unit(params[3:])
        far = ((end + long / 2 * axis) @ turn[2] + shift[2] - depth) / long
        size = np.linalg.norm(params[3:]) - 1
        off = _off(hands, end, axis, long, outline.view, order)
        leant = (axis @ turn[2] - np.sin(lean)) / LEANT
        return np.concatenate([outline(end, axis), off, [0.2 * far, size, leant]])

    place = np.append((middle - center) / focal * depth, depth)
    out = []
    # From across the line of sight to the two ends, each from the one before.
    half = len(LEANS) // 2
    for line in lines:
        first = None
        for leans in (LEANS[half:], LEANS[:half][::-1]):
            begin = first
            for lean in leans:
                axis = np.append(line * np.cos(lean), np.sin(lean))
                start = np.append(
                    (place - long / 2 * axis - shift) @ turn / long, axis @ turn
                )
                starts = [start] if begin is None else [begin, start]
                sums = [np.log1p(errors(x, lean) ** 2).sum() for x in starts]
                fit = least_squares(
                    errors,
                    starts[int(np.argmin(sums))],
                    loss="soft_l1",
                    max_nfev=15,
                    args=(lean,),
                )
                begin = fit.x
                first = fit.x if first is None else first
                out.append((2 * fit.cost, fit.x[:3] * long, _unit(fit.x[3:])))
    least = min(x[0] for x in out)
    return [x for x in out if x[0] < least + KEPT]


def _off(
    hands: np.ndarray,
    end: np.ndarray,
    axis: np.ndarray,
    long: float,
    view: np.ndarray,
    order: np.ndarray,
) -> np.ndarray:
    """(K,) how badly each hand is off its part of the stick: the first one has the hand
    whose order is 0."""
    low, high = np.array(GRIPS)[order].T * long
    along = np.clip((hands - end) @ axis, low, high)
    away = (hands - end - along[:, None] * axis) @ view[:3, :3].T / long
    away = np.linalg.norm(away / np.array([HAND, HAND, HAND_DEPTH]), axis=1)
    return _less(away, OFF)


def _all_guesses(
    stick: Stick,
    outlines: dict[int, _Outline],
    hands: np.ndarray,
    order: np.ndarray,
    frames: range,
) -> dict[int, list]:
    return {t: _guesses(stick, outlines[t], hands[:, t], order) for t in frames}


def _chosen(
    guesses: dict[int, list], times: np.ndarray
) -> tuple[dict[int, tuple[np.ndarray, np.ndarray]], float]:
    """One place for each frame: those that match, and turn steadily, not back and forth.
    With what they cost."""
    frames = sorted(guesses)
    axes = [np.array([x[2] for x in guesses[t]]) for t in frames]
    own = [np.array([x[0] for x in guesses[t]]) for t in frames]
    if len(frames) == 1:
        return {frames[0]: guesses[frames[0]][int(own[0].argmin())][1:]}, own[0].min()
    # The turn from each guess of a frame to each one of the next, per frame.
    turns = []
    for k in range(len(frames) - 1):
        a, b = axes[k][:, None], axes[k + 1][None]
        cross = np.cross(a, b)
        sine = np.linalg.norm(cross, axis=2, keepdims=True)
        angle = np.arctan2(sine, (a * b).sum(axis=2, keepdims=True))
        gap = times[frames[k + 1]] - times[frames[k]]
        turns.append(cross / np.maximum(sine, 1e-9) * angle / gap)

    def speed(k: int) -> np.ndarray:
        gap = times[frames[k + 1]] - times[frames[k]]
        return (np.linalg.norm(turns[k], axis=2) / TURN) ** 2 * gap

    # Of the guesses of two frames in a row: the least cost up to there.
    total, steps = own[0][:, None] + own[1][None] + speed(0), []
    for k in range(1, len(frames) - 1):
        gap = (times[frames[k + 1]] - times[frames[k - 1]]) / 2
        change = turns[k][None] - turns[k - 1][:, :, None]
        change = (np.linalg.norm(change, axis=3) / CHANGE) ** 2 / gap
        cost = total[:, :, None] + 10 * np.log1p(change / 10)
        steps.append(cost.argmin(axis=0))
        total = cost.min(axis=0) + own[k + 1][None] + speed(k)
    before, last = np.unravel_index(int(total.argmin()), total.shape)
    picks = [int(last), int(before)]
    for step in reversed(steps):
        picks.append(int(step[picks[-1], picks[-2]]))
    chosen = zip(frames, picks[::-1], strict=True)
    return {t: guesses[t][pick][1:] for t, pick in chosen}, float(total.min())


# ----------------------------------------------------------------------
# Free
# ----------------------------------------------------------------------


@dataclass
class _Flight:
    """A parabola, of the center of mass, and a steady turn: at a time, the first end and
    the axis."""

    time: float
    place: np.ndarray
    speed: np.ndarray
    axis: np.ndarray
    spin: np.ndarray
    fall: float
    balance: float

    def __call__(self, time: float) -> tuple[np.ndarray, np.ndarray]:
        after = float(time - self.time)
        axis = Rotation.from_rotvec(self.spin * after).apply(self.axis)
        place = self.place + self.speed * after
        place = place - np.array([0, self.fall * after**2 / 2, 0])
        return place - self.balance * axis, axis


def _free(
    stick: Stick,
    known: dict[int, _Outline],
    chosen: dict[int, tuple[np.ndarray, np.ndarray]],
    hands: np.ndarray,
    times: np.ndarray,
    fall: float,
    error: float,
) -> tuple[_Flight, int, int] | None:
    """The longest flight that explains the pictures: with its first and last frames."""
    seen, long = sorted(known), stick.length

    def cost(flight: _Flight, frames: list[int]) -> np.ndarray:
        return np.array([known[t].missed(*flight(times[t])) ** 2 / 2 for t in frames])

    def fit(flight: _Flight, frames: list[int]) -> tuple[_Flight, np.ndarray]:
        flight, _ = _refined(stick, known, frames, times, flight, fall, error)
        return flight, cost(flight, frames)

    def grown(flight: _Flight, a: int, b: int) -> tuple[int, _Flight, int, int]:
        """As long as it goes on: how many frames, the flight, the first and the last."""
        total = cost(flight, seen[a : b + 1]).sum()
        for step in (1, -1):
            while 0 <= (a if step < 0 else b) + step < len(seen):
                c, d = (a - 1, b) if step < 0 else (a, b + 1)
                new, costs = flight, cost(flight, seen[c : d + 1])
                if costs.max() > EXPECTED or costs.sum() > total + EXPECTED:
                    new, costs = fit(flight, seen[c : d + 1])
                if costs.max() > MISSED**2 / 2 or costs.sum() > total + WORTH:
                    break
                total, flight, a, b = costs.sum(), new, c, d
        return b - a, flight, a, b

    def in_hand(flight: _Flight, frames: list[int]) -> bool:
        """Whether a hand stays on it: one that hardly moves looks like a fall too."""
        aways = []
        for t in frames:
            end, axis = flight(times[t])
            along = np.clip((hands[:, t] - end) @ axis, 0, GRIPPED * long)
            away = hands[:, t] - end - along[:, None] * axis
            aways.append(np.linalg.norm(away, axis=1).min() / long)
        return float(np.median(aways)) < OFF * HAND

    # Each that explains a few frames, then as long as it goes on.
    best = None
    for k in range(0, len(seen) - SHORTEST + 1, SHORTEST // 2):
        a, b = k, k + SHORTEST - 1
        if best is not None and best[1] <= a and b <= best[2]:
            continue
        start, ways = _started(stick, chosen, seen[a : b + 1], times, fall), []
        # A few frames hardly tell which way it leans, those after them do.
        middle = seen[(a + b) // 2]
        view = known[middle].view
        eye = -view[:3, :3].T @ view[:3, 3]
        for way in (start, _mirrored(start, times[middle], eye)):
            flight, costs = fit(way, seen[a : b + 1])
            wrong = abs(np.log(flight.fall / fall)) > 3 * error
            if costs.max() <= MISSED**2 / 2 and not wrong:
                ways.append(grown(flight, a, b))
        if not ways:
            continue
        _, flight, a, b = max(ways, key=lambda x: x[0])
        if in_hand(flight, seen[a : b + 1]):
            continue
        logger.info(f"Stick: one flight explains frames {seen[a]}-{seen[b]}")
        flight, _ = fit(flight, seen[a : b + 1])
        if best is None or b - a > best[2] - best[1]:
            best = flight, a, b
    if best is None:
        return None
    return best[0], seen[best[1]], seen[best[2]]


def _started(
    stick: Stick,
    chosen: dict[int, tuple[np.ndarray, np.ndarray]],
    frames: list[int],
    times: np.ndarray,
    fall: float,
) -> _Flight:
    """One near the places of some frames."""
    after = (times[frames] - times[frames[0]]).astype(float)
    ends = np.array([chosen[t][0] for t in frames])
    axes = np.array([chosen[t][1] for t in frames])
    places = ends + stick.balance * axes
    places[:, 1] += fall * after**2 / 2
    line = np.column_stack([np.ones(len(after)), after])
    place, speed = np.linalg.lstsq(line, places, rcond=None)[0]
    turns = np.cross(axes[:-1], axes[1:]) / np.diff(after)[:, None]
    spin = np.median(turns, axis=0)
    return _Flight(times[frames[0]], place, speed, axes[0], spin, fall, stick.balance)


def _refined(
    stick: Stick,
    known: dict[int, _Outline],
    frames: list[int],
    times: np.ndarray,
    start: _Flight,
    fall: float,
    error: float,
    join: tuple[np.ndarray, np.ndarray, np.ndarray, float] | None = None,
) -> tuple[_Flight, float]:
    """The flight that explains the pictures of some frames the best, and what it costs.

    Args:
        fall, error: Its fall, about, and by how much it may be wrong, as a share of it.
        join: The end, the axis and the turn per frame of the stick when it is let go, and
            this time.
    """
    long, slow = stick.length, 0.05

    def flight(params: np.ndarray) -> _Flight:
        place, speed, axis, spin = params[:12].reshape(4, 3)
        return _Flight(
            start.time,
            place * long,
            speed * long * slow,
            _unit(axis),
            spin * slow,
            fall * np.exp(params[12]),
            stick.balance,
        )

    def errors(params: np.ndarray) -> np.ndarray:
        tried = flight(params)
        out = [known[t](*tried(times[t])) for t in frames]
        out.append([params[12] / error, 0.1 * (np.linalg.norm(params[6:9]) - 1)])
        if join is not None:
            end, axis = tried(join[3])
            out.append((end - join[0]) / (JOINED * long))
            out.append((axis - join[1]) / JOINED_TURN)
            # How it rolls about its axis is not seen.
            out.append(
                (tried.spin - (tried.spin @ axis) * axis - join[2]) / JOINED_SPIN
            )
        return np.concatenate(out)

    begin = np.concatenate(
        [
            start.place / long,
            start.speed / long / slow,
            start.axis,
            start.spin / slow,
            [np.log(start.fall / fall)],
        ]
    )
    if join is not None:  # as seen from there, at the distance of the join
        end, _ = start(join[3])
        eye = -known[frames[0]].view[:3, :3].T @ known[frames[0]].view[:3, 3]
        larger = np.linalg.norm(join[0] - eye) / np.linalg.norm(end - eye)
        begin[:3] = (eye + larger * (start.place - eye)) / long
        begin[3:6] *= larger
    fit = least_squares(errors, begin, loss="soft_l1", x_scale="jac", max_nfev=40)
    return flight(fit.x), float(fit.cost)


def _mirrored(flight: _Flight, time: float, eye: np.ndarray) -> _Flight:
    """One that looks about the same: what leans toward the camera leans away from it."""
    place = flight(time)[0] + flight.balance * flight(time)[1]
    ray = _unit(place - eye)
    turn = np.eye(3) - 2 * np.outer(ray, ray)
    # A turn is not mirrored as a direction is.
    axis, spin = turn @ flight.axis, -turn @ flight.spin
    return replace(flight, axis=axis, spin=spin)


# ----------------------------------------------------------------------
# Held, and on the ground
# ----------------------------------------------------------------------


def _together(
    stick: Stick,
    frames: np.ndarray,
    known: dict[int, _Outline],
    ends: np.ndarray,
    axes: np.ndarray,
    times: np.ndarray,
    change: float,
    others: Callable[[int, np.ndarray, np.ndarray, np.ndarray], np.ndarray],
    shared: np.ndarray,
    fixed: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, float]:
    """Places at successive frames that match the outlines, and change steadily: the
    ends, the axes, what is shared, and what it all costs.

    Args:
        frames: (F,) those frames.
        ends, axes: (F, 3) about where it is.
        change: Second difference expected, in lengths per frame squared.
        others: More errors of a frame, always as many, from its end, its axis and the
            unknowns that all frames share.
        shared: About what these are.
        fixed: (F,) booleans: the frames at which it is known.
    """
    long, count = stick.length, len(frames)
    loose = np.flatnonzero(~fixed)
    free = len(loose)
    when = times[frames].astype(float)

    def unpack(params: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        own = params[: 6 * free].reshape(free, 6)
        all_ends, all_axes = ends.copy(), axes.copy()
        all_ends[loose] = own[:, :3] * long
        all_axes[loose] = _unit(own[:, 3:])
        return all_ends, all_axes, params[6 * free :]

    sizes = [
        2 * len(known[t].pixels) + 4 * STATIONS if t in known else 0 for t in frames
    ]
    extra = len(others(int(frames[0]), ends[0], axes[0], shared))
    before, after = np.diff(when)[:-1], np.diff(when)[1:]

    def errors(params: np.ndarray) -> np.ndarray:
        all_ends, all_axes, more = unpack(params)
        out = []
        for k in loose:
            t = int(frames[k])
            if t in known:
                out.append(known[t](all_ends[k], all_axes[k]))
            out.append(others(t, all_ends[k], all_axes[k], more))
        out.append(
            0.1
            * (np.linalg.norm(params[: 6 * free].reshape(free, 6)[:, 3:], axis=1) - 1)
        )
        tips = all_ends + long * all_axes
        for line in (all_ends / long, tips / long):
            rates = np.diff(line, axis=0) / np.diff(when)[:, None]
            changes = 2 * np.diff(rates, axis=0) / (before + after)[:, None]
            out.append(_less(changes / change, 3.0).ravel())
        return np.concatenate(out)

    # What depends on what.
    rows = sum(sizes[k] for k in loose) + extra * free + free + 6 * (count - 2)
    pattern = lil_matrix((rows, 6 * free + len(shared)), dtype=np.int8)
    row = 0
    for k in range(free):
        size = sizes[loose[k]] + extra
        pattern[row : row + size, 6 * k : 6 * k + 6] = 1
        pattern[row + size - extra : row + size, 6 * free :] = 1
        row += size
    for k in range(free):
        pattern[row + k, 6 * k : 6 * k + 6] = 1
    row += free
    for _ in range(2):
        for k in range(count - 2):
            for a in np.flatnonzero((loose >= k) & (loose < k + 3)):
                pattern[row : row + 3, 6 * a : 6 * a + 6] = 1
            row += 3
    begin = np.column_stack([ends[loose] / long, axes[loose]]).ravel()
    begin = np.concatenate([begin, shared])
    fit = least_squares(
        errors,
        begin,
        loss="soft_l1",
        jac_sparsity=pattern,
        x_scale="jac",
        max_nfev=40,
    )
    return *unpack(fit.x), float(fit.cost)


def _filled(
    chosen: dict[int, tuple[np.ndarray, np.ndarray]],
    frames: np.ndarray,
    times: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Places at all frames, from those at which the stick is seen."""
    seen = [t for t in frames if t in chosen]
    ends = np.array([chosen[t][0] for t in seen])
    axes = np.array([chosen[t][1] for t in seen])
    return (
        np.column_stack([np.interp(times[frames], times[seen], x) for x in ends.T]),
        _unit(
            np.column_stack([np.interp(times[frames], times[seen], x) for x in axes.T])
        ),
    )


def _held(
    stick: Stick,
    known: dict[int, _Outline],
    cameras: "Cameras",
    hands: np.ndarray,
    order: np.ndarray,
    times: np.ndarray,
    released: int,
    ends: np.ndarray,
    axes: np.ndarray,
    after: int = 0,
) -> tuple[np.ndarray, float]:
    """Put in ``ends`` and ``axes`` the places up to the frame ``released``, from about
    these, and return (K,) the place of each hand on it, and what they cost. The ``after`` next frames are
    known."""
    long, frames = stick.length, np.arange(released + 1 + after)
    low, high = np.array(GRIPS)[order].T

    def on(t: int, end: np.ndarray, axis: np.ndarray, grips: np.ndarray) -> np.ndarray:
        places = end + np.clip(grips, low, high)[:, None] * long * axis
        away = (places - hands[:, t]) @ cameras.viewmats[t][:3, :3].T / long
        away = away / np.array([HAND, HAND, HAND_DEPTH])
        far = np.linalg.norm(away, axis=1, keepdims=True)
        return (away / np.maximum(far, 1e-9) * _less(far, OFF)).ravel()

    ends[frames], axes[frames], grips, cost = _together(
        stick,
        frames,
        known,
        ends[frames],
        axes[frames],
        times,
        SWING,
        on,
        (low + high) / 2,
        frames > released,
    )
    return np.clip(grips, low, high) * long, cost


def _landed(
    stick: Stick,
    known: dict[int, _Outline],
    chosen: dict[int, tuple[np.ndarray, np.ndarray]],
    times: np.ndarray,
    landed: int,
    ground: float,
    ends: np.ndarray,
    axes: np.ndarray,
    eye: np.ndarray,
) -> None:
    """Put in ``ends`` and ``axes`` the places from the frame ``landed`` on: the lowest
    end is on the ground, unless the stick bounces, and nothing is under it."""
    count, long = len(ends), stick.length
    frames = np.arange(landed - 2, count)
    near = ends[landed - 1] + long / 2 * axes[landed - 1]
    if any(t in chosen for t in frames[2:]):
        rest = frames[2:]
        ends[rest], axes[rest] = _filled(chosen, rest, times)
        # At the distance where it lands, and leaning the same way.
        ray = _unit(near - eye)
        if (axes[landed] @ ray) * (axes[landed - 1] @ ray) < 0:
            middles = ends[rest] + long / 2 * axes[rest]
            axes[rest] -= 2 * np.outer(axes[rest] @ ray, ray)
            ends[rest] = middles - long / 2 * axes[rest]
        for t in rest:
            middle = ends[t] + long / 2 * axes[t]
            larger = np.linalg.norm(near - eye) / np.linalg.norm(middle - eye)
            ends[t] = eye + larger * (middle - eye) - long / 2 * axes[t]
    bottoms = np.array([0.0, long]), stick.radii[[0, -1]]
    # The ground may not be level in the frame of the asset: it is where the stick lands.
    before = ends[landed - 1]
    lands = (before[1] + bottoms[0] * axes[landed - 1, 1] - bottoms[1]).min()
    ground = float(np.clip(lands, ground - UNEVEN * long, ground + UNEVEN * long))

    def lies(t: int, end: np.ndarray, axis: np.ndarray, _: np.ndarray) -> np.ndarray:
        heights = end[1] + bottoms[0] * axis[1] - bottoms[1] - ground
        low = heights.min() / (GROUND * long)
        return np.array([_less(np.array([low]), 2.0)[0], 3 * min(low, 0.0)])

    found = _together(
        stick,
        frames,
        known,
        ends[frames],
        axes[frames],
        times,
        SETTLE,
        lies,
        np.zeros(0),
        np.arange(len(frames)) < 2,
    )
    ends[frames], axes[frames] = found[:2]


def _holding(
    hands: np.ndarray,
    ends: np.ndarray,
    axes: np.ndarray,
    grips: np.ndarray,
    long: float,
    released: int,
) -> np.ndarray:
    """(K, T) the frames at which each hand holds the stick: from the first one until it
    leaves its place on it for good, or lets go."""
    out = np.zeros(hands.shape[:2], bool)
    for k, (hand, grip) in enumerate(zip(hands, grips, strict=True)):
        away = np.linalg.norm(hand - ends - grip * axes, axis=1)[: released + 1] / long
        # The hands of the character are a little off, about as much at all frames.
        close = np.flatnonzero(away < np.median(away) + OPENS)
        last = close[-1] if len(close) else -1
        out[k, : last + 1] = True
    if len(out):  # one of them holds it to the end
        gaps = [
            np.linalg.norm(h[released] - ends[released] - g * axes[released])
            for h, g in zip(hands, grips, strict=True)
        ]
        out[int(np.argmin(gaps)), : released + 1] = True
    return out


# ----------------------------------------------------------------------
# What it hits
# ----------------------------------------------------------------------


def strike(
    places: np.ndarray,
    radius: float,
    seen: np.ndarray,
    times: np.ndarray,
    stick: Stick,
    ends: np.ndarray,
    axes: np.ndarray,
    cameras: "Cameras",
) -> tuple[np.ndarray, float, float] | None:
    """The motion of a ball that a stick hits: it turns where it touches it. None if it does
    not.

    A ball that comes to the camera or goes away is known well in the pictures, not so well
    along the line of sight: it moves along this line, to where the stick is.

    Args:
        places: (T, 3) the middles of the ball.
        seen: (T,) booleans: where the pictures show it.
        ends, axes: (T, 3) those of the stick.

    Returns:
        (T, 3) places, the time of the hit in frames, and how far the ball still is from the
        surface of the stick then.
    """
    pixels, depths = cameras.project(places, np.arange(len(places)))
    frames, best = np.flatnonzero(seen), None
    for k in range(HIT, len(frames) - HIT + 1):
        old, new = frames[k - HIT : k], frames[k : k + HIT]
        if np.ptp(times[old]) > 2 * HIT or np.ptp(times[new]) > 2 * HIT:
            continue
        ways = [np.polyfit(times[x], pixels[x], 1) for x in (old, new)]
        turned = np.linalg.norm(ways[1][0] - ways[0][0])
        if turned < TURNED * max(np.linalg.norm(x[0]) for x in ways):
            continue
        when = np.linspace(times[old[-1]], times[new[0]], 41)
        lines = [np.outer(when, x[0]) + x[1] for x in ways]
        apart = np.linalg.norm(lines[0] - lines[1], axis=1)
        moment = int(apart.argmin())
        if best is None or turned > best[0]:
            best = turned, old, new, when[moment], ways
    if best is None:
        return None
    _, old, new, time, ways = best

    def at(values: np.ndarray) -> np.ndarray:
        return np.array([np.interp(time, times, x) for x in values.T])

    end, axis, eye = at(ends), _unit(at(axes)), at(cameras.eyes)
    # The two sides, from what they do before and after: their places at the hit.
    sides = [
        _extended(places, times, old, time),
        _extended(places, times, new, time),
    ]
    # Along the line of sight of the first one, the closest that it gets without going
    # through, on the side from which it comes.
    ray = _unit(sides[0] - eye)
    far = np.linalg.norm(end + 0.7 * stick.length * axis - eye)
    steps = np.linspace(-1, 1, 801) * stick.length + far
    line = eye + steps[:, None] * ray
    along = np.clip((line - end) @ axis, 0, stick.length)
    gaps = np.linalg.norm(line - end - along[:, None] * axis, axis=1)
    gaps -= radius + np.interp(along, stick.stations, stick.radii)
    if gaps.min() > BESIDE * stick.length:
        return None
    if gaps.min() < 0:
        crossed = np.flatnonzero(gaps < 0)
        came = np.linalg.norm(places[old[0]] - eye) < np.linalg.norm(sides[0] - eye)
        touch = max(crossed[0] - 1, 0) if came else min(crossed[-1] + 1, len(line) - 1)
    else:
        touch = int(gaps.argmin())
    out = places.copy()
    factors = [steps[touch] / np.linalg.norm(x - eye) for x in sides]
    start = frames[0]
    for t in range(len(places)):
        before = times[t] <= time
        # Its size tells its distance better the closer it is.
        share = 1.0
        if before:
            share = (times[t] - times[start]) / max(time - times[start], 1e-6)
        place = places[t]
        if not seen[t] and old[-1] < t < new[0]:
            place = _extended(places, times, old if before else new, times[t])
        factor = 1 + np.clip(share, 0, 1) * (factors[0 if before else 1] - 1)
        out[t] = cameras.eyes[t] + factor * (place - cameras.eyes[t])
    frame = float(np.interp(time, times, np.arange(len(times))))
    logger.info(
        f"The ball is hit at {frame:.1f}, {along[touch] / stick.length:.2f} of the way "
        f"along the stick; it was {abs(1 - factors[0]):.1%} too near or too far"
    )
    return out, frame, float(max(gaps[touch], 0.0))


def _extended(
    places: np.ndarray, times: np.ndarray, frames: np.ndarray, time: float
) -> np.ndarray:
    """(3,) the place at a time, from those at a few frames close to it."""
    way = np.polyfit(times[frames] - time, places[frames], 1)
    return way[1]
