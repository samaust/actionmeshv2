"""New hands in the place of those of an asset.

They are those of the model of the body, painted from the video (``painted``). They move as
its skin does, thus nothing has to tell which Gaussian goes with which finger.
"""

import logging
from dataclasses import dataclass
from typing import TYPE_CHECKING

import numpy as np
import torch
from actionmeshv2.representations.gaussians.gaussians import Gaussians
from actionmeshv2.representations.gaussians.hands import _fit, _joints, Hand
from scipy.spatial import cKDTree

if TYPE_CHECKING:
    from actionmeshv2.representations.gaussians.painted import PaintedHand

logger = logging.getLogger("actionmeshv2")

SH_C0 = 0.28209479177387814
SOLID = 0.5  # opacity of the Gaussians that show where the asset is
# In meters for a person of 1.7 m: which part of the forearm tells where it is, from the end
# on; how much of it may be missing; how far from the body the arm may be; how far a ring of
# skin may be from it; and how thick it is at most, with a sleeve
RING, LONGEST, ASTRAY = (0.005, 0.045), 0.16, 0.12
LOST, THICK, SIDES = 0.02, 0.06, 12
# Of the thickness of the arm of the body: that of an asset at the end at least, for a hand to
# go there; if it is less, that where it may start instead
THINNEST = 0.5, 0.6
# An arm whose hand the asset lacks may end as a wedge, or get thin as a stump does. The new
# hand starts where the last of it is whole on all sides: as far from its middle as this
# share of what is before. In meters from the end: both, and how much farther this may be
WHOLE, LAST, BEFORE, FURTHER = 0.7, (0, 0.015), (0.02, 0.045), 0.1
# An arm may be open where no picture showed it: how many sides it has at least, if nothing
# else is around it, up to this many times its thickness
OPEN, ALONE = 7, 1.4
# An old hand: what is this close to that of the body, and what hangs on it by such steps
LEFT, APART, FARTHEST = 0.03, 0.012, 0.15
# How far from the end the new hand is made as thick as the arm, and of its color; the share
# of its size that this may change; and how many Gaussians tell
JOINED, THIN, TOLD = 0.045, 0.5, 40
SLEEVE = 0.1  # how much less red than the hand it may be, in logarithms
STEPS = 15  # to put it around the arm
ROUND, FLAT, OPAQUE = (
    1.0,
    0.25,
    0.97,
)  # the new Gaussians: size, for their number, and shape


@dataclass
class _End:
    """Where the arm of an asset ends, and a new hand starts.

    Attributes:
        old: (M,) the Gaussians past it.
        points: (K,) which points of the painted hand go there.
        place, along: (3,) and (3,) the end, and the way of the arm there.
        carried: (V,) how much each point of the skin moves by the shift.
        shift: (3,) how to move the body for its arm to be that of the asset there, across
            it, in the frame that shows the pose of the asset.
        forearm: (V,) booleans: what tells how this shift turns.
        early: How far before the last of the arm this is, as what comes next is too thin.
    """

    old: np.ndarray
    points: np.ndarray
    place: np.ndarray
    along: np.ndarray
    carried: np.ndarray
    shift: np.ndarray
    forearm: np.ndarray
    early: float


def swap_hands(
    frames: list[Gaussians],
    skin: np.ndarray,
    faces: np.ndarray,
    painted: "list[PaintedHand]",
    asset_frame: int,
) -> tuple[list[Gaussians], np.ndarray, np.ndarray, list[Hand]]:
    """The same frames with painted hands in the place of those of the asset, or at the end
    of an arm that has none; the skin, its hands moved to be there; (N,) booleans, which
    Gaussians are the new ones; and the hands that are new. The new Gaussians take the places
    of the old ones in the lists, and the others that they need come last.

    Args:
        frames: (T,) the same Gaussians at every frame.
        skin, faces: (T, V, 3) and (F, 3) the body, in place at every frame.
        painted: See ``paint_hands``.
        asset_frame: The frame that shows the pose of the asset.
    """
    posed = frames[asset_frame]
    centers = posed.positions.double().cpu().numpy()
    solid = (posed.opacities > SOLID).cpu().numpy()
    # The asset may be only a part of the person: the body is a whole one.
    height = max(np.ptp(centers[solid, 1]), np.ptp(skin[asset_frame][:, 1]))
    unit = height / 1.7
    skin, new = skin.copy(), np.zeros(len(centers), bool)
    sets, hands = [], []
    for one in painted:
        end = _end_of(skin[asset_frame], faces, one, centers, solid, unit)
        if end is None:
            logger.info("The asset does not have an arm: it gets no new hand")
            continue
        hands.append(one.hand)
        rest = skin[asset_frame][end.forearm].copy()
        turns = [_turned(rest, vertices[end.forearm]) for vertices in skin]
        for vertices, turn in zip(skin, turns, strict=True):
            vertices += end.carried[:, None] * (turn @ end.shift)
        places = one.at(skin[asset_frame])[0][end.points]
        order = _slots(centers[end.old], places)
        count = len(new)
        index = np.r_[
            end.old, np.arange(count, count + max(len(order) - len(end.old), 0))
        ]
        new = np.r_[new, np.zeros(len(index) - len(end.old), bool)]
        new[index] = True
        size = ROUND * np.sqrt(one.area(skin[asset_frame]) / one.count)
        kept = np.setdiff1d(np.flatnonzero(solid), end.old)
        change, colors = _joined(
            posed, kept, places, one.colors[end.points], end, unit, not one.frames
        )
        sets.append(
            (one, index, end.points[order], change[order], colors[order], size, turns)
        )
        logger.info(
            f"A new hand of {len(index)} Gaussians, for {len(end.old)} of the asset, "
            f"{1000 * np.linalg.norm(end.shift) / unit:.0f} mm from that of the body"
        )
    if not sets:
        return frames, skin, new, hands
    outward = outward_of(skin[asset_frame], faces)
    out = []
    for t, frame in enumerate(frames):
        frame = _longer(frame, len(new))
        for one, index, points, change, colors, size, turns in sets:
            places, ways = one.at(skin[t], points)
            places += change @ turns[t].T
            _put(frame, index, places, outward * ways, colors, size)
        out.append(frame)
    return out, skin, new, hands


def _turned(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """(3, 3) the turn that takes (N, 3) points to others, about."""
    u, _, vt = np.linalg.svd((b - b.mean(axis=0)).T @ (a - a.mean(axis=0)))
    u[:, 2] *= np.linalg.det(u @ vt)
    return u @ vt


def _end_of(
    rest: np.ndarray,
    faces: np.ndarray,
    one: "PaintedHand",
    centers: np.ndarray,
    solid: np.ndarray,
    unit: float,
) -> _End | None:
    """The end of the arm of the asset: at the wrist, or before if the rest is missing, or is
    much too thin. None if it does not have this arm."""
    whole = one.hand.weights.sum(axis=1)
    joints = _joints(rest, one.hand)
    own = np.zeros(len(rest), bool)
    own[np.unique(one.corners)] = True
    forearm = own & (whole <= 0.5)
    if not forearm.any():
        return None
    along = joints[0] - rest[forearm].mean(axis=0)
    along /= np.linalg.norm(along)
    before = (joints[0] - rest) @ along  # how far before the wrist
    # What is next to this arm, not to the rest of the body.
    points = centers[solid]
    away = cKDTree(rest[own]).query(points)[0]
    others = cKDTree(rest[~own]).query(points)[0]
    points = points[(away < ASTRAY * unit) & (away < others + 0.02 * unit)]
    fit = _fit(rest, faces, one.hand, centers[solid], unit)
    ends, good = [], []
    for cut in np.arange(0, LONGEST, 0.02) * unit:
        ring = forearm & (before > cut + RING[0] * unit)
        ring &= before < cut + RING[1] * unit
        if ring.sum() <= 10:
            continue
        found = _tube(rest[ring], along, points, centers[solid], unit)
        if found is None:
            continue
        ends.append(
            (cut, found, _thickness(rest[ring], found, along, centers[solid], unit))
        )
        # What nothing shows may end as a blade: not something that a hand goes on.
        if ends[-1][2] > (THINNEST[0] if len(ends) == 1 else THINNEST[1]):
            middle = rest[ring].mean(axis=0) + found
            end = (joints[0] - middle) @ along - cut
            sides = _sides(centers[solid] - middle, along, end, unit)
            good.append((sides, ends[-1]))
            if fit is not None or sides >= SIDES - 1:
                break
        if good and cut >= good[0][1][0] + FURTHER * unit:
            break
    if not ends:
        return None
    cut, shift, _ = (
        max(good, key=lambda x: x[0])[1] if good else max(ends, key=lambda x: x[2])
    )
    if cut > ends[0][0]:
        logger.info(
            f"A forearm of the asset ends {100 * ends[0][2]:.0f}% as thick as that of the "
            f"body, or not whole: the new hand starts {100 * (cut - ends[0][0]) / unit:.0f} cm before"
        )
    place = joints[0] - cut * along + shift
    past = np.maximum(whole, own * np.clip(1 - (before - cut) / (0.01 * unit), 0, 1))
    # The hand of the asset may be some centimeters off that of the body, or of another
    # shape: what is next to either of them, and all that hangs on it.
    skins = [rest + past[:, None] * shift]
    if fit is not None:
        skins.append(rest + fit.change(rest, rest, 1.0))
    old, may = np.zeros((2, len(centers)), bool)
    ahead = (centers - place) @ along > 0
    knuckles = joints[[finger[0] for finger in one.hand.fingers]].mean(axis=0)
    ahead &= ((centers - place) @ (knuckles - joints[0]) > 0) | (cut > 0)
    for x in skins:
        away, nearest = cKDTree(x).query(centers)
        with_it = (past[nearest] > 0.5) & ahead
        old |= with_it & (away < LEFT * unit)
        may |= with_it & (away < FARTHEST * unit)
    while old.any() and (may & ~old).any():
        more = np.flatnonzero(may & ~old)
        more = more[cKDTree(centers[old]).query(centers[more])[0] < APART * unit]
        if len(more) == 0:
            break
        old[more] = True
    there = np.einsum("nc,nc->n", one.parts, before[one.corners]) < cut
    there[: one.count] = True
    return _End(
        np.flatnonzero(old),
        np.flatnonzero(there),
        place,
        along,
        past,
        shift,
        forearm,
        cut - ends[0][0],
    )


def _sides(points: np.ndarray, along: np.ndarray, end: float, unit: float) -> int:
    """On how many of ``SIDES`` sides an arm is whole up to its end.

    Args:
        points: (N, 3) the asset, from the middle of the arm near its end.
        along: (3,) the way of the arm.
        end: Where it ends on this way.
    """
    a = np.linalg.svd(along[None])[2][1:]  # (2, 3) across the arm
    across, before = points @ a.T, end - points @ along
    far = np.linalg.norm(across, axis=1)
    side = np.floor(np.arctan2(*across.T) / (2 * np.pi) * SIDES).astype(int) % SIDES
    sizes = np.zeros((2, SIDES))
    for size, (low, high) in zip(sizes, (LAST, BEFORE), strict=True):
        own = (before > low * unit) & (before < high * unit) & (far < THICK * unit)
        for k in range(SIDES):
            here = far[own & (side == k)]
            size[k] = np.quantile(here, 0.8) if len(here) > 2 else 0
    return int((sizes[0] > WHOLE * np.median(sizes[1])).sum())


def _thickness(
    ring: np.ndarray,
    shift: np.ndarray,
    along: np.ndarray,
    every: np.ndarray,
    unit: float,
) -> float:
    """How thick the arm of an asset is, for that of the body to be 1 (see ``_tube``)."""
    middle = ring.mean(axis=0)
    sizes = []
    for points, place in ((ring, middle), (every, middle + shift)):
        off = points - place
        far = off @ along
        off = np.linalg.norm(off - far[:, None] * along, axis=1)
        off = off[(abs(far) < (RING[1] - RING[0]) / 2 * unit) & (off < THICK * unit)]
        sizes.append(np.median(off) if len(off) else 0)
    return float(sizes[1] / max(sizes[0], 1e-9))


def _tube(
    ring: np.ndarray,
    along: np.ndarray,
    points: np.ndarray,
    every: np.ndarray,
    unit: float,
) -> np.ndarray | None:
    """(3,) how to move a ring of the skin of a forearm, across it, to be around that of an
    asset. None if this has no arm there.

    Args:
        ring: (R, 3) the skin.
        along: (3,) the way of the arm.
        points: (N, 3) what may be the arm of the asset.
        every: (M, 3) the whole asset.
    """
    middle = ring.mean(axis=0)
    reach = 1.5 * abs((ring - middle) @ along).max()
    points = points[abs((points - middle) @ along) < reach]
    every = every[abs((every - middle) @ along) < reach]
    if len(points) < SIDES:
        return None
    tree = cKDTree(points)
    a = np.linalg.svd(along[None])[2][1:]  # (2, 3) across the arm
    best, least = None, np.inf
    for shift in (np.zeros(3), points.mean(axis=0) - middle):
        shift = shift - (shift @ along) * along
        for _ in range(STEPS):
            away, index = tree.query(ring + shift)
            trust = 1 / (1 + (away / (0.01 * unit)) ** 2)
            change = trust @ (points[index] - ring - shift) / trust.sum()
            shift = shift + change - (change @ along) * along
        off = np.median(tree.query(ring + shift)[0])
        # All around it, or it is only beside something. Half of it is enough when there is
        # nothing else that this could be.
        around = (points - middle - shift) @ a.T
        around = around[np.linalg.norm(around, axis=1) < THICK * unit]
        far = np.linalg.norm((every - middle - shift) @ a.T, axis=1) / (THICK * unit)
        alone = ((far > 1) & (far < ALONE)).sum() < 0.05 * (far < 1).sum()
        parts = np.arctan2(*around.T) / (2 * np.pi) * SIDES
        full = np.bincount(np.floor(parts).astype(int) % SIDES, minlength=SIDES)
        cost = off + 0.1 * np.linalg.norm(shift)
        few = np.clip(len(around) // (8 * SIDES), 1, 3)
        sides = OPEN if alone else SIDES - 1
        if off < LOST * unit and (full >= few).sum() >= sides and cost < least:
            best, least = shift, cost
    return best


def _joined(
    posed: Gaussians,
    kept: np.ndarray,
    places: np.ndarray,
    colors: np.ndarray,
    end: _End,
    unit: float,
    unseen: bool,
) -> tuple[np.ndarray, np.ndarray]:
    """(N, 3) how to move the points of a new hand for its start to be as thick as the end of
    the arm of the asset, and (N, 3) their colors, those of this end next to it.

    Args:
        kept: Which Gaussians of the asset show where the rest of it is.
        places, colors: (N, 3) and (N, 3) the points.
        end: Where they start.
        unseen: Whether no picture shows this hand: all of it takes the tone of the arm.
    """
    change, colors = np.zeros_like(places), colors.copy()
    along, start = end.along, end.place
    centers = posed.positions.double().cpu().numpy()[kept]
    far = (centers - start) @ along
    beside = np.linalg.norm(centers - start - far[:, None] * along, axis=1)
    # As near to the end as there are enough on all sides: an arm gets thinner towards it.
    for reach in (LAST[1], JOINED):
        last = (far > -reach * unit) & (far < 0.2 * JOINED * unit)
        last &= beside < THICK * unit
        if last.sum() >= SIDES * TOLD:
            break
    if last.sum() < TOLD:
        return change, colors
    away = (places - start) @ along
    share = np.clip(1 - away / (JOINED * unit + end.early), 0, 1)
    share = share * share * (3 - 2 * share)
    near = np.flatnonzero(share > 0)
    across = places[near] - start - away[near, None] * along
    around = centers[last] - start - far[last, None] * along
    # From the middle of each: the forearm of the body is not always along one line.
    rim = away[near] < LAST[1] * unit
    middle, there = middle_of(across[rim], along), middle_of(around, along)
    across, around = across - middle, around - there
    wide = np.linalg.norm(across, axis=1)
    # On the same side of the arm.
    sides = around / np.maximum(np.linalg.norm(around, axis=1, keepdims=True), 1e-9)
    index = cKDTree(sides).query(across / np.maximum(wide, 1e-9)[:, None], k=TOLD)[1]
    thick = np.quantile(np.linalg.norm(around, axis=1)[index], 0.7, axis=1)
    ratio = np.clip(thick / np.maximum(wide, 1e-9), THIN, 1 / THIN)
    # Most of it is not at the edge: as thick as the end only there.
    change[near] = share[near, None] * ((ratio - 1)[:, None] * across + there - middle)
    tints = posed.colors[:, 0].double().cpu().numpy()[kept][last] * SH_C0 + 0.5
    tint = np.median(tints[index], axis=1).clip(0, 1)
    # Not that of a sleeve, which is less red than skin.
    red = [
        np.log(x[:, 0] + 0.02) - np.log(x[:, 1] + 0.02) for x in (tint, colors[near])
    ]
    if unseen and np.median(red[0] - red[1]) > -SLEEVE:
        tone = np.median(tint, axis=0) / np.maximum(
            np.median(colors[near], axis=0), 0.02
        )
        colors = (colors * tone.clip(0.5, 2)).clip(0, 1)
    mixed = share[near] * (red[0] > red[1] - SLEEVE)
    colors[near] += mixed[:, None] * (tint - colors[near])
    return change, colors


def middle_of(points: np.ndarray, along: np.ndarray) -> np.ndarray:
    """(3,) the middle of (N, 3) points around it, however many are on each side."""
    a = np.linalg.svd(along[None])[2][1:]  # (2, 3) across the arm
    middle = points.mean(axis=0)
    for _ in range(STEPS):
        side = np.arctan2(*((points - middle) @ a.T).T) / (2 * np.pi) * SIDES
        side = np.floor(side).astype(int) % SIDES
        middle = np.mean([points[side == k].mean(axis=0) for k in set(side)], axis=0)
    return middle


def _slots(old: np.ndarray, places: np.ndarray) -> np.ndarray:
    """(K,) which new point takes the place of each of the (M, 3) old Gaussians, then those
    that take none: K is at least M, and all points are there. Each is close to where the old
    one was: the nodes that these carry stay on the same finger."""
    if len(old) == 0:
        return np.arange(len(places))
    points = np.full(len(old), -1)
    left = np.arange(len(places))
    free = np.arange(len(old))
    while len(left) and len(free):
        # Each takes the closest point; where several want the same, one gets it.
        away, nearest = cKDTree(places[left]).query(old[free])
        order = np.argsort(away)
        taken, first = np.unique(nearest[order], return_index=True)
        points[free[order[first]]] = left[taken]
        left = np.delete(left, taken)
        free = np.flatnonzero(points < 0)
    if len(free):
        points[free] = cKDTree(places).query(old[free])[1]
    return np.r_[points, left]


def _longer(frame: Gaussians, count: int) -> Gaussians:
    """A copy of a frame, with room for ``count`` Gaussians."""
    more = count - len(frame.positions)

    def grown(x: torch.Tensor) -> torch.Tensor:
        return torch.cat([x, x.new_zeros((more, *x.shape[1:]))])

    return Gaussians(
        *(
            grown(getattr(frame, name))
            for name in ("positions", "rotations", "scales", "opacities", "colors")
        )
    )


def _put(
    frame: Gaussians,
    index: np.ndarray,
    places: np.ndarray,
    ways: np.ndarray,
    colors: np.ndarray,
    size: float,
) -> None:
    """Flat Gaussians on a skin, in place."""
    where = torch.from_numpy(index).to(frame.positions.device)
    # From the z axis to the way out.
    turns = np.column_stack([1 + ways[:, 2], -ways[:, 1], ways[:, 0], 0 * ways[:, 0]])
    turns[turns[:, 0] < 1e-6] = [0, 1, 0, 0]
    turns /= np.linalg.norm(turns, axis=1, keepdims=True)
    tints = np.zeros((len(index), *frame.colors.shape[1:]))
    tints[:, 0] = (colors - 0.5) / SH_C0
    values = {
        "positions": places - 0.5 * FLAT * size * ways,
        "rotations": turns,
        "scales": np.tile([size, size, FLAT * size], (len(index), 1)),
        "opacities": np.full(len(index), OPAQUE),
        "colors": tints,
    }
    for name, value in values.items():
        x = getattr(frame, name)
        x[where] = torch.from_numpy(value).to(x)


def outward_of(skin: np.ndarray, faces: np.ndarray) -> float:
    """1 if the triangles of a (V, 3) body are turned outside, -1 if inside."""
    a, b, c = (skin[faces[:, i]] - skin.mean(axis=0) for i in range(3))
    return float(np.sign((a * np.cross(b, c)).sum()))
