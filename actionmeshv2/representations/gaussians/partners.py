"""Two people in one scene, who may touch each other with their hands.

Each of them is animated alone, in a scene of its own that the camera sees as in the video.
From this camera both are right already; what the pictures do not tell is how much farther
one is than the other, a single number. It comes from their size, if a model of the body
tells it, from the ground, on which both stand, and from their hands, where they meet. And
each of them drifts, nearer and farther, which hardly shows alone, but does beside someone
else: the same hints tell by how much.

Hands meet where the pictures show no gap between the two people, next to a hand of each,
and where both are about as far. There, the arms are turned for the hands to touch: half of
the way each. A few frames before and after, they come and go: hands part when the pictures
show it.
"""

import logging
from collections.abc import Sequence
from dataclasses import dataclass, field, replace

import numpy as np
import torch
from actionmeshv2.representations.gaussians.bodies import (
    _fades,
    _placed_at,
    _reached,
    _swung,
    Arm,
    bend_all,
    BodyMotion,
    forearm_turn,
    welded,
)
from actionmeshv2.representations.gaussians.cameras import Cameras
from actionmeshv2.representations.gaussians.clasps import HandMotion, lay_on, press
from actionmeshv2.representations.gaussians.gaussians import Gaussians
from actionmeshv2.representations.gaussians.hands import (
    bent,
    pose,
    posed_as,
    skin_of,
    wrap,
    wrist,
)
from actionmeshv2.representations.gaussians.holds import HeldHand, find_hold
from actionmeshv2.representations.gaussians.resting import lie_on, palm_way
from actionmeshv2.representations.gaussians.steady import slowly
from actionmeshv2.representations.gaussians.unseen import UnseenHand, find_unseen
from scipy.ndimage import (
    distance_transform_edt,
    gaussian_filter1d,
    median_filter,
)
from scipy.spatial import cKDTree
from scipy.spatial.distance import cdist
from scipy.spatial.transform import Rotation

logger: logging.Logger = logging.getLogger("actionmeshv2")

SOLID = 0.5  # opacity of the Gaussians that show where someone is
# How wrong the distance is, as a share of it, from the size of the bodies; and what the
# distance from the ground depends on: degrees of its slope, height of a foot (in heights
# of a person)
BODY, SLOPE, FOOT, LOWEST = 0.07, 2.0, 0.015, 0.2
# Frames of a drift in depth; nodes next to one that tell of its size, and the part of the
# way to them that is along the line of sight, at most
SLOW, TIES, ACROSS = 4.0, 6, 0.6
MEETING = 0.06  # heights that the depths of two hands that meet are off
# Heights between two hands that meet, at most: from one outline to the other in the
# pictures; from one hand to the other there; in depth, once the scale is known
GAP, BESIDE, DEEP = 0.012, 0.035, 0.12
# While they still touch: times as much in depth; if they hardly slide in the pictures, times
# as much there too, and as far as this in depth, which is less sure
KEPT, WIDEST, SLIDE = 1.6, 0.35, 0.02
AROUND = 0.08  # heights around the hands where the outlines are compared
STEADY = 0.045  # heights that a hand moves past another one in a frame, at most
FURTHEST, TOUCH = 0.2, 0.1  # heights to look for a hand; share of it that touches
RATHER = 0.02  # weight of the move of a hand, against how far it stays from the other
SHORT = 3  # frames of a contact that count half
# A hand that lies on someone: heights that it may be off, that it slides in a frame, and
# frames that it stays
ON, STICKS, LONG = 0.2, 0.02, 8
FOREARM = 0.12  # heights from the hand
# Gaussians that show where a hand is, and where someone is under one
HANDFUL, SOME = 500, 20_000
ROUNDS = 5  # of looks at the hands, to place someone
SHORTEST = 3  # frames of a contact, less is a hand that passes
AWAY = 5  # frames before and after a contact where hands must not go through each other
BY = 0.25  # meters around a hand where the rest of someone may cover it
HOLE = 3  # frames that a contact may be lost for
HOLDING = (
    40.0  # degrees that the fingers of a hand that holds another one are bent, at least
)
HELD = 24  # frames of a contact, from which two hands may keep the same hold
AROUND_IT = np.radians(24)  # how much more it bends at each joint around a hidden one
# Share of a hand that a picture shows at least, to tell what it touches; and how close to it
# in a picture, in sizes of the hand, something hides it
SHOWN, CLOSE = 0.15, 0.1
# How much more than usual a hand bends at the wrist where no picture shows it
BENDS = np.radians(35)
REACHES = 0.2  # share of these where a finger reaches the other hand, to close on it
# Frames of the shortest change of how a hand is moved to touch; weight of the other frames
LINGER, APART = 7.0, 0.02


@dataclass
class Person:
    """Someone of a video, animated.

    Attributes:
        frames: (T,) the same Gaussians at every frame.
        nodes: (T, K, 3) those that moved them.
        cameras: Those of the video, in the scene of these Gaussians, Y-up.
        masks: (T,) (H, W) booleans, where the pictures show this person.
        arms: See ``follow_arms``; empty if no body tells.
        body: What a model of the body sees of this person.
        asset_frame: The frame that shows the pose of the asset.
        unseen: The hands that the asset does not have, for these arms.
    """

    frames: list[Gaussians]
    nodes: np.ndarray
    cameras: Cameras
    masks: list[np.ndarray]
    arms: list[Arm]
    body: BodyMotion | None
    asset_frame: int = 0
    unseen: dict[int, UnseenHand] = field(default_factory=dict)

    def with_all_hands(self) -> "Person":
        """The same, with the hands that the asset does not have."""
        if not self.arms or self.body is None:
            return self
        arms, unseen = find_unseen(
            self.frames, self.arms, self.body, self.cameras, self.asset_frame
        )
        return replace(self, arms=arms, unseen=unseen)


@dataclass
class Contact:
    """Two hands that touch, or one that lies on the other person.

    Attributes:
        arms: Which arm of the first person, and of the second. None: the body.
        frames: The first and the last frame.
    """

    arms: tuple[int | None, int | None]
    frames: tuple[int, int]


def without_drift(person: Person) -> np.ndarray:
    """(T, 4, 4) similarities that take someone nearer to the camera or farther, seen the
    same by it, to where the size and the feet are as in the other frames."""
    count = len(person.frames)
    depths = np.array(
        [
            np.median(_seen(person, _solid(f), t)[:, 2])
            for t, f in enumerate(person.frames)
        ]
    )
    hints = [_shrunk(person)]
    if person.body is not None:
        # Any size, but the same one.
        fars = np.median(person.body.vertices[:, :, 2], axis=1) / person.body.focals
        hints.append(np.log(fars / depths))
    lows = _lows(person, person.cameras.axes[:, :, 1])
    if lows is not None:
        hints.append(-np.log(lows))
    hints = [gaussian_filter1d(h - np.median(h), SLOW, mode="nearest") for h in hints]
    drift = np.mean(hints, axis=0)
    factors = np.exp(drift - drift[person.asset_frame])
    logger.info(
        f"Drift in depth: {100 * np.abs(factors - 1).max():.1f}% of the distance at most"
    )
    out = np.tile(np.eye(4), (count, 1, 1))
    out[:, :3, :3] *= factors[:, None, None]
    out[:, :3, 3] = (1 - factors[:, None]) * person.cameras.eyes
    return out


def place_partner(first: Person, second: Person) -> np.ndarray:
    """(T, 4, 4) similarities that take the second person to the scene of the first."""
    height = _height(first)
    guess, sigma = _farther(first, second, height)
    pairs = _pairs(first, second)
    distance = _distance(first)
    own = MEETING * height / distance
    log, told = guess, []
    for step in range(ROUNDS if pairs else 0):
        # Hands that meet tell best how far they are from each other.
        seen = _to_first(first, second, np.exp(log))
        reach = FURTHEST if step == 0 else DEEP + MEETING
        told = []
        for a, b in pairs:
            meets, shifts = _meetings(first, seen, a, b, height, reach)
            for run in _runs(meets):
                known = shifts[run][np.isfinite(shifts[run])]
                told.append((np.median(known) / distance, len(known)))
        if not told:
            break
        # An arm that is wrong is so all along: a contact counts once. And some hands only
        # pass each other: those that the others do not confirm count less.
        logs = log + np.array([x[0] for x in told])
        sure = np.array([x[1] / (x[1] + SHORT) for x in told])
        tried = np.linspace(logs.min(), logs.max(), 101)
        apart = np.exp(-(((tried[:, None] - logs) / (2 * own)) ** 2) / 2)
        score = (apart * sure).sum(axis=1) - ((tried - guess) / sigma) ** 2 / 2
        sure = sure * apart[score.argmax()] / own**2
        log = (guess / sigma**2 + sure @ logs) / (1 / sigma**2 + sure.sum())
        left = (1 / sigma**2 + sure.sum()) ** -0.5
    logger.info(
        f"The second person is {np.exp(log):.3f} times as far as in its own scene, "
        f"within {100 * (left if told else sigma):.0f}%"
        + (f", also from {len(told)} contacts of hands" if told else "")
    )
    return _matrices(first, second, np.exp(log))


def meet(first: Person, second: Person) -> tuple[np.ndarray, np.ndarray]:
    """(T, 4, 4) similarities for each of two people of the same scene, seen the same by the
    camera: where their hands touch, half of the way each to be as far as the other. Only
    what changes slowly: the arms do the rest (``join_hands``), and more of it for a short
    contact, which tells less."""
    height, count = _height(first), len(first.frames)
    contacts = _contacts(first, second, height)
    out = [np.tile(np.eye(4), (count, 1, 1)) for _ in range(2)]
    if not contacts:
        return out[0], out[1]
    sums = np.zeros((2, count))
    for _, _, run, shifts in contacts:
        sums[0, run] += shifts * len(run) / (len(run) + LONG)
        sums[1, run] += 1
    known = np.flatnonzero(sums[1])
    shifts = np.interp(np.arange(count), known, sums[0, known] / sums[1, known])
    shifts = gaussian_filter1d(shifts, SLOW, mode="nearest")
    logger.info(
        f"Hands that touch bring the two nearer in depth, by "
        f"{100 * np.abs(shifts[known]).mean() / height:.1f}% of the height"
    )
    for matrices, person, sign in zip(out, (first, second), (-1, 1), strict=True):
        factors = 1 + sign * shifts / 2 / _distance(person)
        matrices[:, :3, :3] *= factors[:, None, None]
        matrices[:, :3, 3] = (1 - factors[:, None]) * person.cameras.eyes
    return out[0], out[1]


def join_hands(
    first: Person, second: Person
) -> tuple[list[Gaussians], list[Gaussians], list[Contact]]:
    """The Gaussians of two people of the same scene, the arms turned where their hands
    touch, or lie on the other, and when they do."""
    height, count = _height(first), len(first.frames)
    first, second = _calm(first), _calm(second)
    people = [first, second]
    contacts = []
    moves = [np.full((len(p.arms), count, 3), np.nan) for p in people]
    spins = [np.zeros((len(p.arms), count, 3)) for p in people]
    clasped, holding, held = [], [], []
    for a, b, run, shifts in _contacts(first, second, height):
        contacts.append(Contact((a, b), (int(run[0]), int(run[-1]))))
        hold = _one_hold(people, (a, b), run, height)
        if hold is not None:
            for k, (arm, move, spin) in enumerate(hold):
                moves[k][arm, run], spins[k][arm, run] = move, spin
            held.append(((a, b), run))
            continue
        if _known(first, a) and _known(second, b):
            for k, (arm, frames, move, spin) in enumerate(
                _clasped(people, (a, b), run, shifts, height)
            ):
                moves[k][arm, frames], spins[k][arm, frames] = move, spin
            if a not in first.unseen and b not in second.unseen:
                clasped.append(((a, b), run, frames))
            else:
                holding.append(((a, b), run))
            continue
        for t, value in zip(run, median_filter(shifts, 5, mode="nearest"), strict=True):
            hand, other = _hand(first, a, t), _hand(second, b, t)
            away = value * _ray(first.cameras, other.mean(axis=0), t)
            away = away + _to_touch(hand, other + away)
            moves[0][a, t], moves[1][b, t] = -away / 2, away / 2
    joined = [np.isfinite(move[:, :, 0]) for move in moves]
    told = []
    for k in range(2):
        exact = [arms[k] for arms, _ in held]
        people[k] = _with_hands(people[k], moves[k], told, spins=spins[k], exact=exact)
    for arms, run in held:
        _pressed(people, arms, run, height / 1.7)
    for arms, run, frames in clasped:
        _wrapped(people, arms, run, height / 1.7)
        _pressed(people, arms, frames, height / 1.7)
    for arms, run in holding:
        for k in range(2):
            person, other = people[k], people[1 - k]
            if arms[k] in person.unseen and arms[1 - k] not in other.unseen:
                more = np.full_like(moves[k], np.nan)
                more[arms[k], run] = _held(person, other, arms[:: 1 - 2 * k], run)
                people[k] = _with_hands(person, more, [])

    # The other hands may lie on the body, which does not move for them.
    for k in range(2):
        person, other = people[k], people[1 - k]
        moves[k][:], spins[k][:] = np.nan, 0
        for arm in _with_a_hand(person):
            for run, ways in _rests(person, other, arm, ~joined[k][arm], height):
                arms = (arm, None) if k == 0 else (None, arm)
                contacts.append(Contact(arms, (int(run[0]), int(run[-1]))))
                moves[k][arm, run] = _lying(person, other, arm, run, ways, height)
    for k in range(2):
        people[k] = _with_hands(people[k], moves[k], told, joined[k])
        people[k] = replace(
            people[k],
            frames=welded(people[k].frames, people[k].arms),
        )
    contacts.sort(key=lambda contact: contact.frames)
    for contact in contacts:
        names = ["the body" if arm is None else f"hand {arm}" for arm in contact.arms]
        logger.info(
            f"{names[0]} of the first person and {names[1]} of the second touch from "
            f"frame {contact.frames[0]} to {contact.frames[1]}".capitalize()
        )
    if told:
        logger.info(
            f"Hands moved by {100 * np.mean(told) / height:.1f}% of the height on "
            f"average to touch, {100 * np.max(told) / height:.1f}% at most"
        )
    return people[0].frames, people[1].frames, contacts


def _clasped(
    people: list[Person],
    arms: tuple[int, int],
    run: np.ndarray,
    shifts: np.ndarray,
    height: float,
) -> list[tuple[int, np.ndarray, np.ndarray, np.ndarray]]:
    """For each of two hands that touch over a run of frames: the arm, the frames where it
    moves, a bit more than these, and (K, 3) the moves of its wrist and its spins there.
    """
    count, unit = len(people[0].frames), height / 1.7
    frames = np.arange(max(run[0] - AWAY, 0), min(run[-1] + AWAY + 1, count))
    hands = [
        _in_motion(person, arm, frames, unit)
        for person, arm in zip(people, arms, strict=True)
    ]
    cameras = people[0].cameras
    moves, turns = lay_on(
        hands,
        replace(cameras, viewmats=cameras.viewmats[frames]),
        np.isin(frames, np.arange(run[0], run[-1] + 1)).astype(float),
        np.interp(frames, run, median_filter(shifts, 5, mode="nearest")),
        unit,
        not any(arm in p.unseen for p, arm in zip(people, arms, strict=True)),
    )
    limbs = [person.arms[arm] for person, arm in zip(people, arms, strict=True)]
    for n, t in enumerate(frames):
        for k, (person, limb) in enumerate(zip(people, limbs, strict=True)):
            points = _points(person.frames[t])
            now = points[limb.index]
            if limb.fingers is None:
                # The end of the arm goes to the wrist, which it may not reach.
                end = now[limb.hand].mean(axis=0)
                joint = person.unseen[arms[k]].wrist(t, points, person.cameras)
            else:
                end = joint = wrist(now, limb.fingers)
            away = joint - hands[k].middles[n]
            turned = Rotation.from_rotvec(turns[k, n]).apply(away)
            moves[k, n] += turned - away + joint - end
        # Where an arm is too short, that of the other person does the rest.
        for k in (0, 1, 0):
            now = _points(people[k].frames[t])[limbs[k].index]
            short = moves[k, n] - _reached(now, limbs[k], moves[k, n])
            moves[k, n] -= short
            moves[1 - k, n] -= short
    return [(arm, frames, moves[k], turns[k]) for k, arm in enumerate(arms)]


def _one_hold(
    people: list[Person], arms: tuple[int, int], run: np.ndarray, height: float
) -> list[tuple[int, np.ndarray, np.ndarray]] | None:
    """For each of two hands of which one holds the other, that it hides, over a long run of
    frames: the arm, and (K, 3) the moves of its wrist and its spins there, for both to stay
    in the same hold. Their fingers are bent for it, in place. None if they do not look like
    it: they are then laid on each other as they are."""
    limbs = [person.arms[arm] for person, arm in zip(people, arms, strict=True)]
    if len(run) < HELD or any(limb.fingers is None for limb in limbs):
        return None
    if limbs[0].hidden == limbs[1].hidden:
        return None
    first = 0 if limbs[0].hidden else 1  # the hidden one
    hands = []
    for person, limb in zip(people, limbs, strict=True):
        points = np.stack([_points(person.frames[t])[limb.index] for t in run])
        hands.append(
            HeldHand(
                points,
                limb.fingers,
                _elbows(points, limb),
                [person.masks[t] for t in run],
                None if limb.bare is None else [limb.bare[t] for t in run],
            )
        )
    holder = hands[1 - first]
    if np.median([bent(x, holder.fingers) for x in holder.points]) < HOLDING:
        return None
    cameras = people[0].cameras
    cameras = replace(cameras, viewmats=cameras.viewmats[run])
    hold = find_hold(hands[first], holder, cameras, height / 1.7)
    if hold is None:
        return None
    out = []
    _, _, parts = _fades(len(people[0].frames), run)
    for k, (person, limb) in enumerate(zip(people, limbs, strict=True)):
        i = k if first == 0 else 1 - k
        index = torch.from_numpy(limb.index)
        for t, frame in enumerate(person.frames):
            much = parts[:, t].sum()
            if not much:
                continue
            points = _points(frame)[limb.index]
            posed, turned = posed_as(points, limb.fingers, *hold.bones[i], much)
            person.frames[t] = _placed_at(frame, index, posed, turned)
        out.append((arms[k], hold.moves[i].copy(), hold.turns[i]))
    # Where an arm is too short, that of the other person does the rest.
    for n, t in enumerate(run):
        for k in (0, 1, 0):
            now = _points(people[k].frames[t])[limbs[k].index]
            move = out[k][1][n]
            short = move - _reached(now, limbs[k], move)
            out[0][1][n] -= short
            out[1][1][n] -= short
    return out


def _elbows(points: np.ndarray, limb: Arm) -> np.ndarray:
    """(T, 3) where the forearm of an arm starts, from its (T, N, 3) points."""
    lower = limb.share > 0.5 if limb.lower is None else limb.lower > 0.9
    lower = np.flatnonzero(lower & (limb.fingers.whole <= 0))
    if not len(lower):
        lower = np.flatnonzero(limb.fingers.whole <= 0)
    away = np.linalg.norm(limb.fingers.rest[lower] - limb.fingers.wrist, axis=1)
    return points[:, lower[away >= np.quantile(away, 0.9)]].mean(axis=1)


def _held(
    person: Person, other: Person, arms: tuple[int, int], run: np.ndarray
) -> np.ndarray:
    """(K, 3) how much farther than the wrist the arm of someone goes, whose hand is not
    drawn, in the frames of a contact: until the hand that holds it, as nothing else would
    fill the gap."""
    end = person.unseen[arms[0]].stump
    limb = other.arms[arms[1]]
    hand = limb.index[limb.fingers.whole > 0.5]
    hand = hand[_solid_ones(other.frames[0])[hand]]
    out = np.empty((len(run), 3))
    for n, t in enumerate(run):
        place = _points(person.frames[t])[end].mean(axis=0)
        points = _points(other.frames[t])
        near = cKDTree(points[hand]).query(place, k=min(TIES, len(hand)))[1]
        out[n] = points[hand[near]].mean(axis=0) - place
    return gaussian_filter1d(out, 1, axis=0, mode="nearest")


def _wrapped(
    people: list[Person], arms: tuple[int, int], run: np.ndarray, unit: float
) -> None:
    """Close the fingers of two hands that touch, where they are around each other: a model
    of the body, that sees one person at a time, leaves them too open."""
    limbs = [person.arms[arm] for person, arm in zip(people, arms, strict=True)]
    told = []
    for k in range(2):
        person, limb, other = people[k], limbs[k], limbs[1 - k]
        other_frames = people[1 - k].frames
        angles, axes = np.empty((len(run), len(limb.fingers.bones))), []
        bent = np.empty(len(run))
        for n, t in enumerate(run):
            skin = skin_of(_points(other_frames[t])[other.index], other.fingers)
            points = _points(person.frames[t])[limb.index]
            angles[n], axis, bent[n] = wrap(points, limb.fingers, *skin, unit)
            axes.append(axis)
        if np.median(bent) < HOLDING:
            continue
        # A hand that no picture shows is not exactly there: it does not tell enough.
        usual = AROUND_IT if other.hidden else None
        spins = _together_bent(angles, usual)[..., None] * np.stack(axes)
        if not spins.any():
            continue
        bend_all(
            person.frames,
            limb.index,
            limb.fingers,
            spins,
            *_fades(len(person.frames), run),
        )
        told.append(np.degrees(np.linalg.norm(spins, axis=2)))
    if told:
        logger.info(
            f"Fingers bent by {np.mean(told):.0f} degrees more at each joint, on average, "
            f"to close on the other hand, {np.max(told):.0f} at most"
        )


def _together_bent(angles: np.ndarray, usual: float | None = None) -> np.ndarray:
    """(T, F) the angles that close the fingers of a hand, without jumps: those that are not
    known are as in the frames around, or as those of the other fingers, or ``usual``.
    """
    count = len(angles)
    out = np.full_like(angles, np.nan)
    for f, values in enumerate(angles.T):
        known = np.flatnonzero(np.isfinite(values))
        if len(known) >= max(REACHES * count, 1):
            out[:, f] = np.interp(np.arange(count), known, values[known])
    known = np.isfinite(out[0])
    if known.sum() >= 2:
        out[:, ~known] = out[:, known].mean(axis=1, keepdims=True)
    elif usual is not None:
        out[:] = usual
    else:
        return np.zeros_like(angles)
    out = median_filter(out, (5, 1), mode="nearest")
    return gaussian_filter1d(out, 2, axis=0, mode="nearest")


def _pressed(
    people: list[Person], arms: tuple[int, int], frames: np.ndarray, unit: float
) -> None:
    """Press in the skin of two hands where one is still in the other."""
    limbs = [person.arms[arm] for person, arm in zip(people, arms, strict=True)]
    owns = [limb.index[limb.fingers.whole > 0.5] for limb in limbs]
    for t in frames:
        points = [_points(person.frames[t]) for person in people]
        skins = [
            skin_of(x[limb.index], limb.fingers)
            for x, limb in zip(points, limbs, strict=True)
        ]
        found = press(
            [x[own] for x, own in zip(points, owns, strict=True)], skins, unit
        )
        for person, own, places in zip(people, owns, found, strict=True):
            frame = person.frames[t]
            positions = frame.positions.clone()
            index = torch.from_numpy(own).to(positions.device)
            positions[index] = torch.from_numpy(places).to(positions)
            person.frames[t] = replace(frame, positions=positions)


def _in_motion(person: Person, arm: int, frames: np.ndarray, unit: float) -> HandMotion:
    """A hand at some frames, and what is around it of the same person."""
    limb = person.arms[arm]
    solid = _solid_ones(person.frames[0])
    # For an unseen hand, the end of the arm goes with it.
    whole = np.zeros(len(solid))
    whole[limb.index] = limb.hand / 2 if limb.fingers is None else limb.fingers.whole
    cuff = _some(np.flatnonzero(solid & (whole > 0) & (whole < 1)), HANDFUL)
    others = solid & (whole <= 0)
    skins, cuffs, rests = [], [], []
    for t in frames:
        points = _points(person.frames[t])
        if limb.fingers is None:
            skins.append(person.unseen[arm].at(t, points, person.cameras))
        else:
            skins.append(skin_of(points[limb.index], limb.fingers))
        cuffs.append(points[cuff])
        away = np.linalg.norm(points - skins[-1][0].mean(axis=0), axis=1)
        rests.append(points[_some(np.flatnonzero(others & (away < BY * unit)), SOME)])
    return HandMotion(
        np.array([x[0] for x in skins]),
        np.array([x[1] for x in skins]),
        np.array(cuffs),
        rests,
        [person.masks[t] for t in frames],
        limb.hidden,
        None if limb.bare is None else [limb.bare[t] for t in frames],
        limb.fingers is not None
        and np.median(
            [bent(_points(person.frames[t])[limb.index], limb.fingers) for t in frames]
        )
        >= HOLDING,
    )


def _with_hands(
    person: Person,
    moves: np.ndarray,
    told: list[float],
    kept: np.ndarray | None = None,
    spins: np.ndarray | None = None,
    exact: Sequence[int] = (),
) -> Person:
    """Someone whose hands moved, slowly before and after.

    Args:
        moves: (A, T, 3) that of each hand, not a number where it does not have to.
        told: The lengths of these moves are added to it.
        kept: (A, T) booleans, where a hand has to stay.
        spins: (A, T, 3) how each hand turns about the wrist, there.
        exact: The arms whose moves are not to be changed at all.
    """
    frames = list(person.frames)
    for k, arm in enumerate(person.arms):
        known = np.flatnonzero(np.isfinite(moves[k, :, 0]))
        if not len(known):
            continue
        before, after, parts = _fades(len(frames), known)
        values = np.stack([moves[k, known[x]] for x in (before, after)])
        # No jumps: the animation has the fast part of the motion already.
        trust = np.full(len(frames), APART)
        trust[known] = 1
        total = slowly((parts[..., None] * values).sum(axis=0), LINGER, trust)
        if kept is not None:
            total[kept[k]] = 0
        turns = np.zeros_like(total)
        along = np.zeros(len(frames))
        if arm.fingers is not None and (spins is None or not spins[k].any()):
            along = _out_of_sight(person, k)
        if spins is not None:
            values = np.stack([spins[k, known[x]] for x in (before, after)])
            turns = slowly((parts[..., None] * values).sum(axis=0), LINGER, trust)
        if k in exact:
            total[known], turns[known] = moves[k, known], spins[k, known]
        for t in np.flatnonzero(total.any(axis=1)):
            frames[t] = _swung(
                frames[t], _points(frames[t]), arm, total[t], turns[t], along[t]
            )
        told += list(np.linalg.norm(total[known], axis=1))
    return replace(person, frames=frames)


# ----------------------------------------------------------------------
# How far
# ----------------------------------------------------------------------


def _farther(first: Person, second: Person, height: float) -> tuple[float, float]:
    """The logarithm of how many times farther the second person is than in its own scene,
    in units of the first, and how wrong it may be."""
    logs, sigmas = [], []
    people = (first, second)
    if first.body is not None and second.body is not None:
        units = [_unit(p) for p in people]
        logs.append(np.log(units[0] / units[1]))
        sigmas.append(BODY)
        logger.info(f"Bodies: {np.exp(logs[-1]):.3f} times as far")
    # Both stand on the same ground, but the cameras found from each differ a little.
    ups = first.cameras.axes[:, :, 1] + second.cameras.axes[:, :, 1]
    ups /= np.linalg.norm(ups, axis=1, keepdims=True)
    angle = np.arccos(np.clip(ups[0] @ first.cameras.axes[0][:, 1], -1, 1))
    grounds = [_ground(p, ups) for p in people]
    if all(g is not None for g in grounds):
        (low, far), (other_low, other_far) = grounds
        slope = np.hypot(np.radians(SLOPE), angle)
        # An error of the slope moves both, by as much if they are as far.
        sigma = np.hypot(
            slope * (far / low - other_far / other_low), 2 * FOOT * height / abs(low)
        )
        logs.append(np.log(low / other_low))
        sigmas.append(max(float(sigma), 0.01))
        logger.info(
            f"Ground: {np.exp(logs[-1]):.3f} times as far, within {100 * sigmas[-1]:.0f}%"
        )
    if not logs:
        logger.warning(
            "Neither bodies nor feet tell how far the second person is from the first: as "
            "if both were as tall"
        )
        return float(np.log(height / _height(second))), 0.1
    weights = 1 / np.square(sigmas)
    return float(np.average(logs, weights=weights)), float(weights.sum() ** -0.5)


def _unit(person: Person) -> float:
    """Units of the scene in one of the model of the body, from how far both are."""
    assert person.body is not None
    focal = person.cameras.intrinsics[0, 0]
    ratios = []
    for t, frame in enumerate(person.frames):
        depth = np.median(_seen(person, _solid(frame), t)[:, 2])
        far = np.median(person.body.vertices[t][:, 2]) * focal / person.body.focals[t]
        ratios.append(depth / far)
    return float(np.median(ratios))


def _shrunk(person: Person) -> np.ndarray:
    """(T,) the logarithm of how much smaller someone is than in the frame of the asset.
    Limbs keep their length: to match the pictures, too near means too small."""
    nodes = person.nodes.astype(float)
    count = len(nodes)
    furthest = np.max([cdist(n, n) for n in nodes], axis=0)
    np.fill_diagonal(furthest, np.inf)
    ties = np.argsort(furthest, axis=1)[:, :TIES]
    seen = np.einsum("tij,tkj->tki", person.cameras.axes, nodes)
    ways = seen[:, ties] - seen[:, :, None]
    lengths = np.linalg.norm(ways[person.asset_frame], axis=2)
    deep = np.abs(ways[..., 2])
    ratios = np.sqrt(
        np.maximum(lengths**2 - deep**2, 1e-12) / ((ways[..., :2] ** 2).sum(3) + 1e-12)
    )
    tells = deep < ACROSS * np.linalg.norm(ways, axis=3)
    return np.log([np.median(ratios[t][tells[t]]) for t in range(count)])


def _lows(person: Person, ups: np.ndarray) -> np.ndarray | None:
    """(T,) how far below the camera the feet are. None: not in the pictures.

    Args:
        ups: (T, 3) the normal of the ground, seen from the camera.
    """
    known, lows = [], []
    for t, frame in enumerate(person.frames):
        mask = person.masks[t]
        if mask.any() and not mask[-2:].any():
            points = _seen(person, _solid(frame), t)
            known.append(t)
            lows.append(np.quantile(-points @ ups[t], 0.999))
    if len(known) < len(person.frames) / 4 or min(lows) < LOWEST * _height(person):
        return None
    return np.interp(np.arange(len(person.frames)), known, lows)


def _ground(person: Person, ups: np.ndarray) -> tuple[float, float] | None:
    """How far below the camera someone stands, and how far along the ground. None: the
    feet are not in the pictures. See ``_lows``."""
    lows = _lows(person, ups)
    if lows is None:
        return None
    fars = []
    for t, frame in enumerate(person.frames):
        middle = np.median(_seen(person, _solid(frame), t), axis=0)
        fars.append(np.linalg.norm(middle - (middle @ ups[t]) * ups[t]))
    return float(np.median(lows)), float(np.median(fars))


def _matrices(first: Person, second: Person, ratio: float) -> np.ndarray:
    """See ``place_partner``: what a camera sees of the second one, farther by a ratio."""
    views = second.cameras.viewmats.copy()
    views[:, :3] *= ratio
    return np.linalg.inv(first.cameras.viewmats) @ views


def _to_first(first: Person, second: Person, ratio: float) -> Person:
    """The second person in the scene of the first: only where the Gaussians are."""
    frames = []
    for frame, matrix in zip(
        second.frames, _matrices(first, second, ratio), strict=True
    ):
        points = _points(frame) @ matrix[:3, :3].T + matrix[:3, 3]
        frames.append(replace(frame, positions=frame.positions.new_tensor(points)))
    return replace(second, frames=frames, cameras=first.cameras)


# ----------------------------------------------------------------------
# When hands touch
# ----------------------------------------------------------------------


def _contacts(
    first: Person, second: Person, height: float
) -> list[tuple[int, int, np.ndarray, np.ndarray]]:
    """The contacts of hands of two people of the same scene: which arm of each, the frames,
    and how much farther the second one has to be there for the hands to touch. A hand
    touches one other at a time."""
    found = []
    for a, b in _pairs(first, second):
        meets, shifts = _meetings(first, second, a, b, height, DEEP)
        for run in _runs(meets):
            known = np.isfinite(shifts[run])
            found.append((a, b, run, np.interp(run, run[known], shifts[run][known])))
    taken = np.zeros(
        (2, max(len(first.arms), len(second.arms)), len(first.frames)), bool
    )
    out = []
    for a, b, run, shifts in sorted(found, key=lambda x: -len(x[2])):
        free = ~(taken[0, a, run] | taken[1, b, run])
        if not free.all():
            # What is left beside a longer contact is most often the same hands, passing.
            continue
        taken[0, a, run] = taken[1, b, run] = True
        out.append((a, b, run, shifts))
    return sorted(out, key=lambda x: tuple(x[2][[0, -1]]))


def _meetings(
    first: Person, second: Person, a: int, b: int, height: float, reach: float
) -> tuple[np.ndarray, np.ndarray]:
    """(T,) booleans, whether a hand of each of two people of the same scene seem to touch,
    and (T,) how much farther the second one has to be for it, where it is known.

    Args:
        reach: Heights that they may be off in depth.
    """
    count = len(first.frames)
    cameras = first.cameras
    shifts = np.full(count, np.nan)
    middles = np.full((count, 2, 3), np.nan)
    apart, closed = np.full(count, np.inf), np.zeros(count, bool)
    for t in range(count):
        hands = _hand(first, a, t), _hand(second, b, t)
        seen = [cameras.project(hand, np.full(len(hand), t)) for hand in hands]
        size = cameras.intrinsics[0, 0] * height / np.median(seen[0][1])
        middles[t] = [
            [*np.median(pixels, axis=0) / size, np.median(depths) / height]
            for pixels, depths in seen
        ]
        apart[t] = cKDTree(seen[0][0]).query(seen[1][0])[0].min() / size
        if apart[t] > KEPT * BESIDE:
            continue
        closed[t] = _gap(first.masks[t], second.masks[t], seen, AROUND * size) <= max(
            2.0, GAP * size
        )
        if closed[t]:
            shifts[t] = _shift(hands, _ray(cameras, hands[1].mean(axis=0), t), height)
    # Hands that touch go together, those that pass each other do not, in depth neither.
    between = middles[:, 1] - middles[:, 0]
    off = np.nan_to_num(np.abs(shifts), nan=np.inf) / height
    beside = closed & (apart < BESIDE) & (_slowest(between) < STEADY)
    maybe = beside & (off < KEPT * reach)
    # Hands that touch do so until the picture, or a sudden move, tells that they part.
    maybe |= closed & (off < WIDEST) & (_slowest(between[:, :2]) < SLIDE)
    sure = beside & (off < min(reach, FURTHEST))
    meets = np.zeros(count, bool)
    for run in _runs(maybe):
        meets[run] = maybe[run] & (sure[run].sum() >= SHORTEST)
    return meets, shifts


def _slowest(places: np.ndarray) -> np.ndarray:
    """(T,) how far something goes to the frame before or after, whichever is less."""
    gone = np.linalg.norm(np.diff(places, axis=0), axis=1)
    return np.fmin(np.append(np.inf, gone), np.append(gone, np.inf))


def _rests(
    person: Person, other: Person, arm: int, free: np.ndarray, height: float
) -> list[tuple[np.ndarray, np.ndarray]]:
    """When a hand lies on the other person: the frames, and the (R, 3) moves that take it
    there. It does if it is close, on the side that the pictures tell (it hides the other,
    or is hidden), and goes with what is under it for some time.

    Args:
        free: (T,) booleans, where the hand does not touch another one.
    """
    count, cameras = len(person.frames), person.cameras
    moves = np.full((count, 3), np.nan)
    index = _body_of(other, height)
    middles, spots = np.empty((count, 3)), np.empty((count, len(index), 3))
    for t in range(count):
        hand, body = _hand(person, arm, t), _points(other.frames[t])[index]
        middles[t], spots[t] = hand.mean(axis=0), body
        if not free[t]:
            continue
        pixels, depths = cameras.project(hand, np.full(len(hand), t))
        around, deep = cameras.project(body, np.full(len(body), t))
        size = cameras.intrinsics[0, 0] * height / np.median(depths)
        away, _ = cKDTree(pixels).query(around, distance_upper_bound=BESIDE * size)
        under = np.isfinite(away)
        if under.sum() < 3:
            continue
        x, y = np.round(pixels).astype(int).T
        mask = other.masks[t]
        inside = (x >= 0) & (y >= 0) & (x < mask.shape[1]) & (y < mask.shape[0])
        behind = inside.any() and mask[y[inside], x[inside]].mean() > 0.5
        ray = _ray(cameras, middles[t], t)
        steps = np.linspace(-ON, ON, 49) * height
        gaps, _ = cKDTree(body[under]).query(hand[None] + steps[:, None, None] * ray)
        cost = (np.quantile(gaps, TOUCH, axis=1) / height) ** 2
        cost += RATHER * (steps / height) ** 2
        near, far = np.quantile(deep[under], [0.05, 0.95])
        middle = np.median(depths) + steps
        wrong = near - middle if behind else middle - (near + far) / 2
        cost += (np.maximum(wrong, 0) / height) ** 2
        best = cost.argmin()
        if 0 < best < len(steps) - 1:
            moves[t] = steps[best] * ray
            moves[t] += _to_touch(body[under], hand + moves[t])
    # Going with the spot that it is on.
    slow = np.zeros(count, bool)
    for t in np.flatnonzero(np.isfinite(moves[:, 0])):
        near = np.argsort(((spots[t] - middles[t] - moves[t]) ** 2).sum(axis=1))[:TIES]
        for s in (t - 1, t + 1):
            if 0 <= s < count:
                gone = middles[s] - middles[t]
                gone = gone - (spots[s, near] - spots[t, near]).mean(axis=0)
                slow[t] |= np.linalg.norm(gone) < STICKS * height
    out = []
    for run in _runs(slow & np.isfinite(moves[:, 0])):
        if len(run) < LONG or not free[run].all():
            continue
        # Next to the start or the end of the video, it lies there from or up to it.
        first = 0 if run[0] < LONG and free[: run[0]].all() else run[0]
        last = (
            count - 1 if count - run[-1] <= LONG and free[run[-1] :].all() else run[-1]
        )
        run = np.arange(first, last + 1)
        known = np.isfinite(moves[run, 0])
        ways = [np.interp(run, run[known], moves[run, i][known]) for i in range(3)]
        out.append((run, median_filter(np.stack(ways, 1), (5, 1), mode="nearest")))
    return out


def _lying(
    person: Person,
    other: Person,
    arm: int,
    run: np.ndarray,
    moves: np.ndarray,
    height: float,
) -> np.ndarray:
    """(R, 3) the moves of a hand for it to lie on the skin of the other person, not in it.

    Args:
        run, moves: See ``_rests``, whose moves only go to about where it touches.
    """
    limb = person.arms[arm]
    if limb.fingers is None:
        return moves
    solid = _solid_ones(other.frames[0])
    points = [_points(person.frames[t])[limb.index] for t in run]
    # It turns with the forearm, about as much as if it went to where it first seems to.
    along = _out_of_sight(person, arm)[run]
    points = [
        _turned_hand(now, limb, move, share) if share else now
        for now, move, share in zip(points, moves, along, strict=True)
    ]
    ways = palm_way(
        *(np.stack(x) for x in zip(*(pose(p, limb.fingers) for p in points)))
    )
    skins, outs = zip(*(skin_of(p, limb.fingers) for p in points))
    surfaces = [_points(other.frames[t])[solid] for t in run]
    sight = [_ray(person.cameras, x.mean(axis=0), t) for x, t in zip(skins, run)]
    # The hand is not quite where the picture has it yet: some of it is enough.
    shown = median_filter(_shares_shown(person, arm), 5, mode="nearest")[run]
    shown = np.clip(shown / SHOWN, 0, 1)

    def drawn(n: int, places: np.ndarray) -> np.ndarray:
        mask = person.masks[run[n]]
        pixels, _ = person.cameras.project(places, np.full(len(places), run[n]))
        x, y = np.round(pixels).astype(int).T
        x, y = np.clip(x, 0, mask.shape[1] - 1), np.clip(y, 0, mask.shape[0] - 1)
        return mask[y, x]

    return lie_on(
        skins, outs, ways, surfaces, np.stack(sight), shown, drawn, height / 1.7
    )


def _calm(person: Person) -> Person:
    """Someone whose hands, where no picture shows them, do not bend much more at the wrist
    than they do most of the time: there, a model of the body only guesses."""
    frames = list(person.frames)
    for k, arm in enumerate(person.arms):
        if arm.fingers is None or not arm.hand.any():
            continue
        along = _out_of_sight(person, k)
        whole = arm.fingers.whole
        hand = whole > 0.9
        joint = arm.fingers.wrist
        rest = arm.fingers.rest
        away = np.linalg.norm(rest - joint, axis=1)
        old = np.flatnonzero((whole < 0.02) & (arm.share > 0.5))
        end = old[np.argsort(away[old])[: hand.sum() // 4]]
        if len(end) < 50 or not along.any():
            continue
        every = [_points(frame)[arm.index] for frame in frames]
        fore = [_turned(rest[end], x[end]) for x in every]
        bends = np.stack(
            [
                a.T @ _turned(rest[hand], x[hand])
                for a, x in zip(fore, every, strict=True)
            ]
        )
        bends = Rotation.from_matrix(bends)
        usual = bends.mean()
        for _ in range(5):  # their median
            far = (usual.inv() * bends).magnitude()
            usual = bends.mean(weights=1 / np.maximum(far, 0.05))
        off = (usual.inv() * bends).as_rotvec()
        far = np.linalg.norm(off, axis=1)
        kept = np.minimum(1, BENDS / np.maximum(far, 1e-6))
        kept = gaussian_filter1d(1 - along * (1 - kept), 2, mode="nearest")
        calm = usual * Rotation.from_rotvec(kept[:, None] * off)
        for t in np.flatnonzero(kept < 0.99):
            spin = fore[t] @ (calm[t] * bends[t].inv()).as_matrix() @ fore[t].T
            spin = Rotation.from_matrix(spin).as_rotvec()
            frames[t] = _swung(frames[t], _points(frames[t]), arm, np.zeros(3), spin)
    return replace(person, frames=frames)


def _turned(before: np.ndarray, after: np.ndarray) -> np.ndarray:
    """(3, 3) the turn that takes (N, 3) points to others, about."""
    a, b = before - before.mean(axis=0), after - after.mean(axis=0)
    u, _, vt = np.linalg.svd(b.T @ a)
    u[:, 2] *= np.linalg.det(u @ vt)
    return u @ vt


def _out_of_sight(person: Person, arm: int) -> np.ndarray:
    """(T,) from 0, where the picture shows how a hand is turned, to 1, where it does not:
    the hand then goes with the forearm."""
    shown = median_filter(_shares_shown(person, arm), 5, mode="nearest")
    return 1 - np.clip(gaussian_filter1d(shown, 3, mode="nearest") / SHOWN, 0, 1)


def _turned_hand(
    now: np.ndarray, arm: Arm, move: np.ndarray, along: float
) -> np.ndarray:
    """(N, 3) the Gaussians of an arm, its hand turned as the forearm would for it to move,
    or a part of it."""
    joint = wrist(now, arm.fingers)
    turn = Rotation.from_matrix(forearm_turn(now, arm, move)).as_rotvec()
    turned = joint + (now - joint) @ Rotation.from_rotvec(along * turn).as_matrix().T
    return now + arm.fingers.whole[:, None] * (turned - now)


def _body_of(other: Person, height: float) -> np.ndarray:
    """Some Gaussians of the body and the upper arms of someone: a hand does not stay on a
    forearm, which moves too much."""
    solid = _solid_ones(other.frames[0])
    posed = _points(other.frames[other.asset_frame])
    for limb in other.arms:
        solid[limb.index[limb.hand]] = False
        if limb.hand.any():
            points = posed[limb.index]
            away = cKDTree(points[limb.hand]).query(points)[0]
            solid[limb.index[away < FOREARM * height]] = False
    index = np.flatnonzero(solid)
    return index[:: max(1, len(index) // SOME)]


def _gap(
    mask: np.ndarray,
    other: np.ndarray,
    seen: list[tuple[np.ndarray, np.ndarray]],
    around: float,
) -> float:
    """Pixels between the outlines of two people next to their hands; 0 if one of them hides
    the hand of the other: the picture does not tell."""
    for (pixels, _), over in zip(seen, (other, mask), strict=True):
        x, y = np.round(pixels).astype(int).T
        inside = (x >= 0) & (y >= 0) & (x < over.shape[1]) & (y < over.shape[0])
        if not inside.any():
            return np.inf
        if over[y[inside], x[inside]].mean() > 0.5:
            return 0.0
    middle = np.mean([np.median(pixels, axis=0) for pixels, _ in seen], axis=0)
    span = max(np.ptp(np.concatenate([p for p, _ in seen]), axis=0).max() / 2, around)
    left, top = np.maximum(np.floor(middle - span).astype(int), 0)
    right, bottom = np.ceil(middle + span).astype(int) + 1
    parts = [m[top:bottom, left:right] for m in (mask, other)]
    if not all(part.any() for part in parts):
        return np.inf
    return float(distance_transform_edt(~parts[1])[parts[0]].min())


def _shift(
    hands: tuple[np.ndarray, np.ndarray], ray: np.ndarray, height: float
) -> float:
    """How far to move the second hand along a line of sight for it to touch the first;
    not a number if it is farther than what is looked at."""
    steps = np.linspace(-WIDEST, WIDEST, 71) * height
    tree = cKDTree(hands[0])
    moved = hands[1][None] + steps[:, None, None] * ray
    gaps = np.quantile(tree.query(moved)[0], TOUCH, axis=1) / height
    best = (gaps**2 + RATHER * (steps / height) ** 2).argmin()
    return float(steps[best]) if 0 < best < len(steps) - 1 else np.nan


def _to_touch(hand: np.ndarray, other: np.ndarray) -> np.ndarray:
    """(3,) the shortest move of the second hand for some of it to lie on the first."""
    gaps, nearest = cKDTree(hand).query(other)
    some = gaps <= np.quantile(gaps, TOUCH)
    return (hand[nearest[some]] - other[some]).mean(axis=0)


def _runs(meets: np.ndarray) -> list[np.ndarray]:
    """The frames of each contact, without the holes."""
    known = np.flatnonzero(meets)
    if not len(known):
        return []
    parts = np.split(known, np.flatnonzero(np.diff(known) > HOLE + 1) + 1)
    parts = [np.arange(part[0], part[-1] + 1) for part in parts]
    return [part for part in parts if len(part) >= SHORTEST]


def _pairs(first: Person, second: Person) -> list[tuple[int, int]]:
    """The hands of two people that may touch each other as far as the pictures tell: not two
    that something hides both, most of the time."""
    shares = [
        {arm: _shares_shown(person, arm) for arm in _with_a_hand(person)}
        for person in (first, second)
    ]
    return [
        (a, b)
        for a, one in shares[0].items()
        for b, other in shares[1].items()
        if np.median(np.maximum(one, other)) > SHOWN
    ]


def _shares_shown(person: Person, arm: int) -> np.ndarray:
    """(T,) how much of a hand each picture shows: what is in the mask of the person, and not
    behind the rest of this person."""
    cameras, out = person.cameras, np.zeros(len(person.frames))
    solid = _solid_ones(person.frames[0])
    solid[person.arms[arm].index] = False
    others = np.flatnonzero(solid)
    others = others[:: max(1, len(others) // SOME)]
    for t in range(len(out)):
        hand, body = _hand(person, arm, t), _points(person.frames[t])[others]
        if not len(hand):
            continue
        pixels, depths = cameras.project(hand, np.full(len(hand), t))
        around, deep = cameras.project(body, np.full(len(body), t))
        x, y = np.round(pixels).astype(int).T
        mask = person.masks[t]
        inside = (x >= 0) & (y >= 0) & (x < mask.shape[1]) & (y < mask.shape[0])
        size = np.ptp(pixels, axis=0).max()
        away, near = cKDTree(around).query(pixels, k=TIES)
        front = np.where(away < CLOSE * size, deep[near], np.inf).min(axis=1)
        inside &= depths < front
        out[t] = mask[y[inside], x[inside]].sum() / len(hand)
    return out


def _known(person: Person, arm: int) -> bool:
    """Whether the skin of the hand is known, not only some points of it."""
    return person.arms[arm].fingers is not None or arm in person.unseen


def _with_a_hand(person: Person) -> list[int]:
    """The arms whose hand the asset shows."""
    return [arm for arm in range(len(person.arms)) if len(_hand(person, arm, 0))]


# ----------------------------------------------------------------------
# Points
# ----------------------------------------------------------------------


def _points(frame: Gaussians) -> np.ndarray:
    return frame.positions.double().cpu().numpy()


def _some(index: np.ndarray, count: int) -> np.ndarray:
    """About as many of them as told, at most."""
    return index[:: max(1, len(index) // count)]


def _solid_ones(frame: Gaussians) -> np.ndarray:
    """(N,) booleans: the Gaussians that show."""
    return (frame.opacities > SOLID).cpu().numpy()


def _solid(frame: Gaussians) -> np.ndarray:
    return _points(frame)[(frame.opacities > SOLID).cpu().numpy()]


def _hand(person: Person, arm: int, t: int) -> np.ndarray:
    """(N, 3) some of the Gaussians of a hand."""
    limb, frame = person.arms[arm], person.frames[t]
    if arm in person.unseen:
        return _some(
            person.unseen[arm].at(t, _points(frame), person.cameras)[0], HANDFUL
        )
    index = limb.index[limb.hand]
    index = index[(frame.opacities.cpu().numpy() > SOLID)[index]]
    index = index[:: max(1, len(index) // HANDFUL)]
    return frame.positions[torch.from_numpy(index)].double().cpu().numpy()


def _seen(person: Person, points: np.ndarray, t: int) -> np.ndarray:
    """(N, 3) points in the frame of the camera."""
    view = person.cameras.viewmats[t]
    return points @ view[:3, :3].T + view[:3, 3]


def _ray(cameras: Cameras, point: np.ndarray, t: int) -> np.ndarray:
    away = point - cameras.eyes[t]
    return away / np.linalg.norm(away)


def _distance(person: Person) -> float:
    """How far the camera is, on average."""
    depths = [
        np.median(_seen(person, _points(f), t)[:, 2])
        for t, f in enumerate(person.frames)
    ]
    return float(np.mean(depths))


def _height(person: Person) -> float:
    return float(np.ptp(_solid(person.frames[person.asset_frame])[:, 1]))
