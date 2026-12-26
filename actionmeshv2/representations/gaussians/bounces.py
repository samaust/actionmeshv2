"""When a rigid object is held, and when it is free, over a whole video: a ball may be
thrown, bounce on the ground, be caught, and leave the hand again.

Free, it follows a parabola, with the same fall every time. Two of them meet where it
bounces, on the ground. Between the others, something holds it, which is close to it:

1. ``find_phases``: among all the ways to cut the video, the one that explains best where
   the object is seen;
2. ``fit_flights``: then all parabolas at once, through the points where it is released,
   bounces and is caught. The ground tells how far the object is when it bounces, much
   better than its size in the picture.
"""

import logging
from dataclasses import dataclass

import numpy as np
from actionmeshv2.representations.gaussians.cameras import Cameras
from scipy.optimize import least_squares

logger = logging.getLogger("actionmeshv2")

UP = np.array([0.0, 1.0, 0.0])
# Errors expected of the place of a free object, in lengths of it: across the view, and
# of the depth, as a share of it, which comes from its size in the picture
ACROSS, DEPTH = 0.05, 0.04
HELD = 0.3  # of what holds it, in lengths of the object
FALLS = np.geomspace(
    0.002, 0.4, 22
)  # tried, in lengths of the object per frame squared
LONGEST = 90  # frames of a parabola
FLIGHT, BOUNCE = 22.0, 10.0  # what one more flight, or bounce, has to explain
NEAR = 0.25  # gap to what holds it, in lengths of the object
CLOSE, SLIP = 0.15, 0.25  # what is about as close, and how much it slips on it, a frame
JOIN = 0.25  # between a parabola and the last place held
MEET, GROUND = (
    0.2,
    0.4,
)  # between two parabolas at a bounce, and from there to the ground
TOGETHER = 7.0  # loss of a frame where it is free, yet goes with what is around
FAR = 36.0  # largest loss of a frame
SIZE_BIAS = 0.02  # error of the size of the object in all frames, as a share of it
# Slope of the ground in the frame of the asset; loss under which it is not level, as a
# share of that of a level one
SLOPE, CLEARLY = 0.2, 0.7
HAND_DEPTH = 0.4  # error of the depth of what holds it, in lengths of the object


@dataclass
class Phases:
    """How a video is cut.

    Attributes:
        arcs: (T,) number of the parabola of each frame, from 1; 0 where it is held.
        bounced: The parabolas that start with a bounce.
        fall: Of the parabolas, in units of the scene per frame squared.
    """

    arcs: np.ndarray
    bounced: list[int]
    fall: float

    @property
    def held(self) -> np.ndarray:
        """(T,) booleans."""
        return self.arcs == 0

    def frames(self, arc: int) -> np.ndarray:
        """Those of a parabola."""
        return np.flatnonzero(self.arcs == arc)

    def holds(self) -> list[np.ndarray]:
        """The frames of every hold."""
        frames = np.flatnonzero(self.held)
        return [x for x in np.split(frames, np.flatnonzero(np.diff(frames) > 1) + 1)]


@dataclass
class Seen:
    """Where the pictures show an object.

    Attributes:
        frames: (F,) those that show it, in order.
        pixels, depths: (F, 2) its middle, and (F,) how far it is, from its size.
        shares: (F,) the part of it that they show.
        gaps: (F,) from it to the closest of what may hold it, in lengths of it.
        slips: (F,) how much more it moves than this, in lengths of it per frame.
    """

    frames: np.ndarray
    pixels: np.ndarray
    depths: np.ndarray
    shares: np.ndarray
    gaps: np.ndarray
    slips: np.ndarray


def look_around(
    frames: np.ndarray,
    pixels: np.ndarray,
    depths: np.ndarray,
    shares: np.ndarray,
    cameras: Cameras,
    others: list[np.ndarray],
    length: float,
) -> Seen:
    """What is close to an object where it is seen, and whether it goes with it.

    Args:
        frames, pixels, depths, shares: See ``Seen``.
        others: (T,) (N, 3) points of what may hold it, the same ones at every frame.
        length: Longest dimension of the object.
    """
    places = cameras.lift(pixels, depths, frames)
    eyes = cameras.eyes[frames]
    rays = places - eyes
    rays /= np.linalg.norm(rays, axis=1, keepdims=True)
    gaps, slips = np.zeros(len(frames)), np.zeros(len(frames))
    for k, t in enumerate(frames):
        away = others[t] - places[k]
        along = np.abs(away @ rays[k])
        across = np.sqrt(np.maximum((away**2).sum(axis=1) - along**2, 0))
        # The depth of the object is not precise, and counts less.
        along = np.minimum(along, length / 2) + np.maximum(along - length, 0) / 3
        apart = np.maximum(np.hypot(across, along) / length - 0.5, 0)
        gaps[k] = apart.min()
        if k:
            close = apart < gaps[k] + CLOSE
            before = frames[k - 1]
            steps = places[k] - places[k - 1] - (others[t] - others[before])[close]
            steps -= (steps @ rays[k])[:, None] * rays[k]
            steps = np.linalg.norm(steps, axis=1) / length / (t - before)
            slips[k] = np.quantile(steps, 0.1)
    return Seen(frames, pixels, depths, shares, gaps, slips)


def find_phases(
    seen: Seen, cameras: Cameras, count: int, length: float, ground: float
) -> Phases:
    """When an object is held, free, and bounces, in ``count`` frames.

    Args:
        length: Its longest dimension.
        ground: Height of its middle when it is on the ground.
    """
    # Weighted sums over the frames, for the parabolas of all intervals at once: what is
    # unknown is the place and the speed at the middle of the video, then the fall.
    times = (np.arange(count) - count / 2) / 10
    design = np.zeros((count, 3, 7))
    design[:, :, :3], design[:, :, 3:6] = np.eye(3), times[:, None, None] * np.eye(3)
    design[:, :, 6] = -UP * (10 * times[:, None]) ** 2 / 2
    places = np.zeros((count, 3))
    places[seen.frames] = cameras.lift(seen.pixels, seen.depths, seen.frames)
    rays = places - cameras.eyes
    rays /= np.linalg.norm(rays, axis=1, keepdims=True)
    depth_errors = np.full(count, np.inf)
    depth_errors[seen.frames] = DEPTH * seen.depths
    weights = np.zeros((count, 3, 3))
    along = np.einsum("ti,tj->tij", rays, rays)
    for t, share in zip(seen.frames, seen.shares, strict=True):
        weights[t] = (np.eye(3) - along[t]) / (ACROSS * length) ** 2
        weights[t] += along[t] / depth_errors[t] ** 2
        weights[t] *= min(share, 1.0) ** 2
    shown = np.zeros(count)
    shown[seen.frames] = 1
    # In a hand that stops it and pushes it back, it moves about as in the air.
    together = np.zeros(count)
    together[seen.frames] = TOGETHER * np.exp(-((seen.slips / SLIP) ** 2))
    squares = np.einsum("tia,tij,tjb->tab", design, weights, design)
    sides = np.einsum("tia,tij,tj->ta", design, weights, places)
    norms = np.einsum("ti,tij,tj->t", places, weights, places)

    def total(values: np.ndarray) -> np.ndarray:
        return np.concatenate([np.zeros_like(values[:1]), np.cumsum(values, axis=0)])

    first, last = np.triu_indices(count, 1)
    keep = (last - first < LONGEST) & (first > 0)  # it is known in the first frame
    first, last = first[keep], last[keep]
    parts = [total(x) for x in (squares, sides, norms, shown, together)]
    square, side, norm, number, touch = (x[last + 1] - x[first] for x in parts)
    keep = number >= 2
    first, last, number = first[keep], last[keep], number[keep]
    square, side, norm, touch = square[keep], side[keep], norm[keep], touch[keep]
    moves = square[:, :6, :6]  # and a little more, for them to have an inverse
    loose = 1e-9 * np.trace(moves, axis1=1, axis2=2)[:, None, None] * np.eye(6)
    inverse = np.linalg.inv(moves + loose)
    at = np.full((count, count), -1)
    at[first, last] = np.arange(len(first))

    held = np.zeros(count)
    held[seen.frames] = 4 * np.log(HELD) + np.minimum((seen.gaps / NEAR) ** 2, FAR)
    slips = np.zeros(count)
    slips[seen.frames] = np.minimum((seen.slips / SLIP) ** 2, FAR / 2)
    precise = 4 * np.log(ACROSS)

    def off(places_: np.ndarray, t: np.ndarray, error: float) -> np.ndarray:
        """(N,) losses of places at frames where the object is seen."""
        away = places_ - places[t]
        deep = np.einsum("ni,ni->n", away, rays[t])
        across = (away**2).sum(axis=1) - deep**2
        out = across / (error * length) ** 2 + (deep / depth_errors[t]) ** 2
        return np.where(shown[t] > 0, np.minimum(out, FAR), 0)

    best = (np.inf, None, 0.0)
    for fall in FALLS * length:
        right = side[:, :6] - square[:, :6, 6] * fall
        rest = norm - 2 * fall * side[:, 6] + fall**2 * square[:, 6, 6]
        params = np.einsum("nab,nb->na", inverse, right)
        losses = np.maximum(rest - np.einsum("na,na->n", right, params), 0)
        losses += number * precise + touch

        def path(n: np.ndarray, t: np.ndarray) -> np.ndarray:
            when = (t - count / 2)[:, None]
            drop = fall * when**2 / 2
            return params[n, :3] + params[n, 3:] * when / 10 - drop * UP

        def rising(n: np.ndarray, t: np.ndarray) -> np.ndarray:
            return params[n, 4] / 10 - fall * (t - count / 2)

        release = off(path(np.arange(len(first)), first - 1), first - 1, JOIN)
        after = np.minimum(last + 1, count - 1)
        catch = off(path(np.arange(len(first)), after), after, JOIN)
        catch[last == count - 1] = 0

        arc = np.full(len(first), np.inf)  # all up to its end, if it is the last one
        came = np.full(len(first), -1)  # the arc before, or -1: held
        rest_ = np.full(count, np.inf)  # all up to there, held there
        before = np.full(count, -1)  # the arc that ends just before, or -1: held
        rest_[0] = held[0]
        for t in range(1, count):
            # Free from t on: all arcs that start there.
            new = np.flatnonzero(first == t)
            if len(new):
                arc[new] = rest_[t - 1] + release[new] + FLIGHT
                old = at[:t, t - 1]
                old = old[old >= 0]
                old = old[np.isfinite(arc[old])]
                if len(old):
                    cost = _bounces(old, new, t, path, rising, length, ground)
                    cost += arc[old][:, None] + BOUNCE
                    pick = cost.argmin(axis=0)
                    cost = cost[pick, np.arange(len(new))]
                    better = cost < arc[new]
                    arc[new[better]] = cost[better]
                    came[new[better]] = old[pick[better]]
                arc[new] += losses[new]
            # Held at t.
            rest_[t] = rest_[t - 1] + slips[t]
            ends = at[:t, t - 1]
            ends = ends[ends >= 0]
            if len(ends):
                cost = arc[ends] + catch[ends]
                if cost.min() < rest_[t]:
                    rest_[t], before[t] = cost.min(), ends[cost.argmin()]
            rest_[t] += held[t]

        ends = np.flatnonzero(last == count - 1)
        final, now = rest_[-1], -1
        if len(ends) and arc[ends].min() < final:
            final, now = arc[ends].min(), int(ends[arc[ends].argmin()])
        if final < best[0]:
            cuts, t = [], count - 1
            while t > 0:
                if now < 0:  # held
                    now = before[t]
                    t -= 1
                    continue
                t = first[now] - 1
                cuts.append((first[now], last[now], came[now] >= 0))
                now = came[now]
            best = (final, cuts[::-1], fall)

    arcs, bounced = np.zeros(count, int), []
    for number_, (a, b, bounce) in enumerate(best[1], start=1):
        arcs[a : b + 1] = number_
        if bounce:
            bounced.append(number_)
    return Phases(arcs, bounced, best[2])


def _bounces(old, new, t, path, rising, length, ground) -> np.ndarray:
    """(A, B) losses of parabolas that end just before frame t, followed by others that
    start there: they meet on the ground, coming down, and going up."""
    best = np.full((len(old), len(new)), np.inf)
    for when in t - 1 + np.linspace(-0.25, 1.25, 7):
        a = path(old, np.full(len(old), when))
        b = path(new, np.full(len(new), when))
        apart = ((a[:, None] - b[None]) ** 2).sum(axis=2) / (MEET * length) ** 2
        high = (((a[:, None, 1] + b[None, :, 1]) / 2 - ground) / length / GROUND) ** 2
        best = np.minimum(best, apart / 4 + high)
    down = rising(old, np.full(len(old), t - 0.5))[:, None] < 0
    up = rising(new, np.full(len(new), t - 0.5))[None] > 0
    return np.where(down & up, best, np.inf)


@dataclass
class Flights:
    """The parabolas, fitted together.

    Attributes:
        places: (T, 3) of the object while it is free, and at the frames held just before
            and after; NaN elsewhere.
        bounces: The times when it bounces, in frames.
        fall: In units of the scene per frame squared.
        up: (3,) the normal of the ground.
    """

    places: np.ndarray
    bounces: list[float]
    fall: float
    up: np.ndarray


def fit_flights(
    phases: Phases,
    seen: Seen,
    cameras: Cameras,
    length: float,
    ground: float,
    start: np.ndarray | None,
    hands: np.ndarray,
    feet: np.ndarray,
) -> Flights:
    """The parabolas of all flights at once, and how the ground slopes. An asset stands
    upright in its frame, even if the picture that it comes from is taken from below: seen
    from its camera, the ground is then not level.

    Args:
        phases, seen, cameras, length, ground: See ``find_phases``.
        start: (3,) the place where it is first released, if it is known.
        hands: (T,) depths of what holds the object, where it is held.
        feet: (3,) where the ground is known to be, at the height ``ground``.
    """
    count = len(phases.arcs)
    index = np.full(count, -1)
    index[seen.frames] = np.arange(len(seen.frames))

    # The points between parabolas, each with a time, and the parabolas between them.
    times, moving, kinds, arcs = [], [], [], []
    for arc in range(1, phases.arcs.max() + 1):
        frames = phases.frames(arc)
        if arc not in phases.bounced:
            times.append(float(frames[0] - 1))
            moving.append(False)
            kinds.append("held")
        ends = arc + 1 in phases.bounced
        final = frames[-1] == count - 1
        times.append(frames[-1] + 0.5 if ends else frames[-1] + (0.0 if final else 1.0))
        moving.append(ends)
        kinds.append("ground" if ends else "end" if final else "held")
        arcs.append(len(times) - 2)
    times, moving, kinds = np.array(times), np.array(moving), np.array(kinds)
    grounded = kinds == "ground"

    # Where each frame is: on a parabola, or at one of its ends.
    known = [(t, arcs[phases.arcs[t] - 1]) for t in np.flatnonzero(phases.arcs)]
    known += [(int(times[k]), int(k)) for k in np.flatnonzero(kinds == "held")]
    where = np.array([k if k in arcs else k - 1 for _, k in known])
    frames = np.array([t for t, _ in known], dtype=int)
    order = np.argsort(frames, kind="stable")
    frames, where = frames[order], where[order]

    slopes = False

    def unpack(params: np.ndarray) -> tuple:
        points = params[4 : 4 + 3 * len(times)].reshape(-1, 3).copy()
        up = np.array([params[2], 1.0, params[3]]) if slopes else UP
        aside = (points[grounded] - feet)[:, [0, 2]] @ up[[0, 2]]
        points[grounded, 1] = ground - aside
        when = times.copy()
        when[moving] += params[4 + 3 * len(times) :]
        return np.exp(params[0]), up / np.linalg.norm(up), points, when

    def path(params: np.ndarray) -> np.ndarray:
        fall, up, points, when = unpack(params)
        a, b = when[where], when[where + 1]
        share = ((frames - a) / (b - a))[:, None]
        out = points[where] * (1 - share) + points[where + 1] * share
        return out + (fall * (frames - a) * (b - frames) / 2)[:, None] * up

    shown = index[frames] >= 0
    which = index[frames[shown]]
    shares = np.minimum(seen.shares[which], 1.0)
    held = phases.held[frames]
    first = start is not None and kinds[0] == "held"

    def misfit(params: np.ndarray) -> np.ndarray:
        places = path(params)
        pixels, depths = cameras.project(places, frames)
        size = cameras.intrinsics[0, 0] * length / depths[shown]
        across = (pixels[shown] - seen.pixels[which]) / (ACROSS * size)[:, None]
        # Where it leaves the hand, or meets it, is between two frames.
        across /= np.where(held[shown], 3, 1)[:, None]
        away = np.log(seen.depths[which] / depths[shown]) - params[1]
        out = [np.column_stack([across, away / DEPTH]) * shares[:, None]]
        near = (depths[held] - hands[frames[held]]) / (HAND_DEPTH * length)
        out = [out[0].ravel(), near, [params[1] / SIZE_BIAS], params[2:4] / SLOPE]
        if first:
            out.append((places[0] - start) / (0.3 * length))
        out.append(2 * params[4 + 3 * len(times) :])
        out.append(1e-3 * params[4 : 4 + 3 * len(times)][np.repeat(grounded, 3)])
        return np.concatenate(out)

    lifted = cameras.lift(seen.pixels, seen.depths, seen.frames)
    guesses = np.column_stack(
        [np.interp(times, seen.frames, column) for column in lifted.T]
    )
    begin = np.concatenate(
        [[np.log(phases.fall), 0.0, 0.0, 0.0], guesses.ravel(), np.zeros(moving.sum())]
    )
    low, high = np.full(len(begin), -np.inf), np.full(len(begin), np.inf)
    if moving.any():
        low[-moving.sum() :], high[-moving.sum() :] = -0.75, 0.75
    options = dict(bounds=(low, high), loss="soft_l1", f_scale=2.0, max_nfev=100)
    fit = least_squares(misfit, begin, **options)
    if grounded.any():
        # Level, unless the pictures clearly tell that it is not.
        slopes = True
        sloping = least_squares(misfit, fit.x, **options)
        slopes = sloping.cost < CLEARLY * fit.cost
        fit = sloping if slopes else fit
    found = fit.x
    fall, up, _, when = unpack(found)
    places = np.full((count, 3), np.nan)
    places[frames] = path(found)
    return Flights(places, when[grounded].tolist(), float(fall), up)
