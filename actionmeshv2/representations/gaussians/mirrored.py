"""Arms that an asset has in the wrong place or not at all, made anew from its other arm.

An image-to-3D model makes up what its picture does not show: an arm behind somebody may
end as a stump, or grow into the other one. The model of the body tells where this arm is,
at least about, and the arm of the other side how it looks: its mirror image takes the place.
"""

import logging
from collections.abc import Callable
from dataclasses import dataclass

import numpy as np
import torch
from actionmeshv2.representations.gaussians.gaussians import Gaussians
from actionmeshv2.representations.gaussians.hands import Hand, _joints
from actionmeshv2.representations.gaussians.swapping import _longer, _slots, _tube
from scipy import ndimage, sparse
from scipy.sparse.csgraph import connected_components, dijkstra
from scipy.spatial import cKDTree
from scipy.spatial.transform import Rotation

logger = logging.getLogger("actionmeshv2")

SH_C0 = 0.28209479177387814
SOLID = 0.5  # opacity of the Gaussians that show where the asset is
# An arm is made anew if the picture shows at most this share of its forearm, and the asset
# is this far from the end of it, in meters for a person of 1.7 m; the other must be this
# close
SHOWN, ASTRAY, RIGHT = 0.15, 0.065, 0.04
FOREARM, MAYBE = 0.24, 0.02  # meters from the wrist, and nearer to something else
CELL, BEHIND = 6, 0.04  # pixels, and meters: what hides a point of the skin
OWN, EDGE = 0.5, 0.1  # share of the arm in a point: with it, and copied with it
STEPS = 20  # to put it on the shoulder
# There: meters from what is left, how many Gaussians tell its color, and up to which share
OVER, AROUND, FULL = 0.02, 24, 0.95
SLEEVE = 0.12  # meters from the skin
NEAREST = 4  # points of the skin that a Gaussian is tied to
ROUNDS = 200  # to tell the points of a mesh apart
UPPER = 0.53  # of the length of an arm: the elbow
ELBOW = 0.08  # of it, on each side of the elbow, where it bends
# The old arm: a piece that sticks out of the rest of the body, in meters at its start and at
# most; that starts near the shoulder; that the picture hardly shows; and all next to it
OUT, FAR, START, HIDDEN = 0.07, 0.15, 0.27, 0.4
GRID, FEWEST, THICK, THIN = 0.012, 300, 0.07, 0.025
LAYER = 0.06  # meters at most from the skin of the body to that of the asset, or its clothes
WAYS, TELL = 300, 6000  # where its elbow may be, and how many Gaussians tell
# How far along the good arm its place is told from, in meters
EVERY, WIDE = 0.04, 0.03
# Points of the good arm: they are at most this many times as far from the skin as others
# within so many meters, or this far; one in so many tells
LOOSE, ROUND, SOME = (1.8, 0.015), 0.07, 20
PULLED = 0.008  # meters that a point may get farther from the skin
BRIGHTER = 3.0  # or darker, times
DENSE = 3  # Gaussians in a cell of a surface
CRUMB = 0.02  # share of the asset in a piece that is only what is left of an arm


def twins(faces: np.ndarray, one: np.ndarray, other: np.ndarray, count: int):
    """(N,) the point of an arm that is the mirror image of each point of the other one, from
    how the triangles hang together. None if the two are not alike.

    Args:
        faces: (F, 3) the triangles of the whole body.
        one, other: (N,) and (M,) the points of the two arms.
        count: How many points the body has.
    """
    edges = np.concatenate([faces[:, [0, 1]], faces[:, [1, 2]], faces[:, [2, 0]]])
    a, b = np.unique(np.sort(edges, axis=1), axis=0).T
    kinds = np.bincount(np.r_[a, b], minlength=count).astype(np.int64) * 2
    kinds[one] += 1
    kinds[other] += 1
    for k in range(ROUNDS):
        # Of the same kind: as many neighbors of each kind.
        numbers = np.random.default_rng(k).integers(1, 2**61, size=kinds.max() + 1)
        sums = np.zeros(count, np.int64)
        np.add.at(sums, a, numbers[kinds[b]])
        np.add.at(sums, b, numbers[kinds[a]])
        new = np.unique(np.c_[kinds, sums], axis=0, return_inverse=True)[1].ravel()
        if new.max() == kinds.max():
            break
        kinds = new
    order = np.argsort(kinds[other])
    theirs = kinds[other][order]
    if len(one) != len(other) or len(np.unique(theirs)) < len(theirs):
        return None
    if not np.array_equal(np.sort(kinds[one]), theirs):
        return None
    return other[order][np.searchsorted(theirs, kinds[one])]


def shown(
    skin: np.ndarray,
    pixels: np.ndarray,
    depths: np.ndarray,
    mask: np.ndarray,
    unit: float,
) -> np.ndarray:
    """(V,) booleans: the points of the skin that a picture shows.

    Args:
        pixels, depths: (V, 2) and (V,) where the camera sees them.
        mask: (H, W) booleans, where the picture shows this person.
        unit: The size of a meter.
    """
    spots = np.round(pixels).astype(int)
    inside = ((spots >= 0) & (spots < mask.shape[::-1])).all(axis=1)
    out = np.zeros(len(skin), bool)
    out[inside] = mask[spots[inside, 1], spots[inside, 0]]
    cells = np.unique(np.floor(pixels / CELL).astype(int), axis=0, return_inverse=True)[
        1
    ].ravel()
    first = np.full(cells.max() + 1, np.inf)
    np.minimum.at(first, cells, depths)
    return out & (depths < first[cells] + BEHIND * unit)


def middle_line(
    rest: np.ndarray,
    links: sparse.csr_matrix,
    limb: np.ndarray,
    arms: np.ndarray,
    hand: Hand,
) -> np.ndarray:
    """(3, 3) the shoulder, the elbow and the wrist of an arm of the body."""
    wrist = _joints(rest, hand)[0]
    away, forearm = _down_the_arm(rest, links, limb, arms, hand)
    ends = []
    for share in (0.05, UPPER):
        ring = forearm[abs(away[forearm] - share) < 0.05]
        ends.append(rest[ring].mean(axis=0))
    return np.array([*ends, wrist])


def past_elbow(
    rest: np.ndarray,
    links: sparse.csr_matrix,
    limb: np.ndarray,
    arms: np.ndarray,
    hand: Hand,
) -> np.ndarray:
    """(V,) how much the points of the skin go with the forearm, from 0 to 1 at the hand."""
    away, _ = _down_the_arm(rest, links, limb, arms, hand)
    return np.clip((away - UPPER) / (2 * ELBOW) + 0.5, 0, 1)


def _down_the_arm(
    rest: np.ndarray,
    links: sparse.csr_matrix,
    limb: np.ndarray,
    arms: np.ndarray,
    hand: Hand,
) -> tuple[np.ndarray, np.ndarray]:
    """(V,) how far the points of the skin are down an arm, from 0 at the trunk to 1 at the
    wrist, and those of the arm without its hand."""
    whole = hand.weights.sum(axis=1)
    a, b = links.nonzero()
    steps = np.maximum(np.linalg.norm(rest[a] - rest[b], axis=1), 1e-9)
    roads = sparse.csr_matrix((steps, (a, b)), shape=links.shape)
    away = dijkstra(roads, indices=np.flatnonzero(arms < OWN), min_only=True)
    forearm = limb[whole[limb] <= OWN]
    return away / np.quantile(away[forearm], 0.99), forearm


def old_arm(
    centers: np.ndarray,
    solid: np.ndarray,
    seen: np.ndarray,
    rest: np.ndarray,
    limb: np.ndarray,
    line: np.ndarray,
    unit: float,
) -> np.ndarray:
    """(N,) booleans: the Gaussians of an arm of the asset that is not where the body tells.

    Args:
        centers: (N, 3) the asset.
        solid, seen: (N,) booleans: which show where it is, and which the picture shows.
        rest, limb: (V, 3) the body, and which points of it are this arm.
        line: (3, 3) the shoulder, the elbow and the wrist of the body.
    """
    inside = np.zeros(len(rest), bool)
    inside[limb] = True
    own = cKDTree(rest[inside]).query(centers)[0] / unit
    # The body may lie deeper in the asset, or its clothes be thick: what is next to a point
    # of the trunk is the trunk's own, and an arm is only what lies over that.
    skin, near = cKDTree(rest[~inside]).query(centers)
    layer = cKDTree(centers[solid]).query(rest[~inside])[0]
    beyond, over = skin / unit, (skin - np.minimum(layer[near], LAYER * unit)) / unit
    away = np.linalg.norm(centers - line[0], axis=1) / unit
    length = np.linalg.norm(np.diff(line, axis=0), axis=1).sum() / unit
    out = np.zeros(len(centers), bool)
    some = np.flatnonzero(solid & (beyond > OUT) & (away < 1.15 * length))
    if len(some):
        cells = np.floor((centers[some] - centers[some].min(axis=0)) / (GRID * unit))
        cells = tuple(cells.astype(int).T)
        grid = np.zeros([c.max() + 1 for c in cells], bool)
        grid[cells] = True
        labels = ndimage.label(grid, np.ones((3, 3, 3)))[0][cells]
        for k in range(1, labels.max() + 1):
            piece = some[labels == k]
            if (
                len(piece) >= FEWEST
                and away[piece].min() < START
                and beyond[piece].max() > FAR
                and seen[piece].mean() < HIDDEN
            ):
                out[piece] = True
    if out.any():
        # From the shoulder to where it starts, and what is not solid.
        piece = np.flatnonzero(out)
        first = piece[away[piece] < away[piece].min() + THICK]
        start = centers[first].mean(axis=0)
        maybe = ~seen & (over > THIN)
        some = np.flatnonzero(maybe & solid & (away < length))
        some = some[:: max(len(some) // TELL, 1)]
        way = _way(
            centers[some], line[0], start, np.linalg.norm(line[1] - line[0]), unit
        )
        beside = _beside(centers, way) / unit
        out |= maybe & (beside < THICK)
        # What hangs on it: the elbow may be farther out.
        left = maybe & (over > 1.4 * THIN) & (beside < 3 * THICK) & ~out
        while left.any():
            rest_of_it = np.flatnonzero(left)
            near = cKDTree(centers[out]).query(centers[rest_of_it])[0]
            more = rest_of_it[near < GRID * unit]
            if len(more) == 0:
                break
            out[more], left[more] = True, False
        near = cKDTree(centers[piece]).query(centers)[0]
        out |= (near < GRID * unit) & (over > THIN)
    # The new one is there.
    return out | (own < beyond)


def _way(
    points: np.ndarray, start: np.ndarray, end: np.ndarray, upper: float, unit: float
) -> np.ndarray:
    """(3, 3) or (2, 3) the shoulder, the elbow if it is bent, and the end of what is left
    of an arm, among (N, 3) points."""
    straight = np.array([start, end])
    if np.linalg.norm(end - start) < 0.5 * upper:
        return straight
    best, most = straight, _filled(points, straight, unit)
    k = np.arange(WAYS) + 0.5
    z, turn = 1 - 2 * k / WAYS, np.pi * (1 + 5**0.5) * k
    r = np.sqrt(1 - z * z)
    for way in np.column_stack([r * np.cos(turn), z, r * np.sin(turn)]):
        line = np.array([start, start + upper * way, end])
        if np.linalg.norm(end - line[1]) > 1.2 * upper:
            continue
        filled = _filled(points, line, unit)
        if filled > most:
            best, most = line, filled
    return best


def _filled(points: np.ndarray, line: np.ndarray, unit: float) -> float:
    """How much a line of several pieces is the middle of something thick."""
    told = []
    for a, b in zip(line[:-1], line[1:], strict=True):
        way = (b - a) / np.linalg.norm(b - a)
        near = points[_beside(points, np.array([a, b])) < 1.5 * THICK * unit]
        along = (near - a) @ way
        for mark in np.linspace(0, np.linalg.norm(b - a), 6):
            ring = near[abs(along - mark) < 0.02 * unit]
            if len(ring) < 20:
                told.append(0.0)
                continue
            off = ring - a - np.outer((ring - a) @ way, way)
            middle = np.linalg.norm(off.mean(axis=0)) / (THICK * unit)
            inside = (np.linalg.norm(off, axis=1) < THICK * unit).mean()
            told.append(max(1 - middle, 0) * inside)
    return float(np.mean(told))


def _beside(points: np.ndarray, line: np.ndarray) -> np.ndarray:
    """(N,) how far points are from a line of several pieces."""
    out = np.full(len(points), np.inf)
    for a, b in zip(line[:-1], line[1:], strict=True):
        way = b - a
        along = np.clip((points - a) @ way / (way @ way), 0, 1)
        beside = np.linalg.norm(points - a - along[:, None] * way, axis=1)
        out = np.minimum(out, beside)
    return out


def _on_arm(
    rest: np.ndarray,
    limb: np.ndarray,
    line: np.ndarray,
    centers: np.ndarray,
    solid: np.ndarray,
    unit: float,
) -> np.ndarray:
    """(V, 3) the body, an arm of it moved across to be in the middle of that of the asset.

    Args:
        limb, line, centers, solid: As for ``old_arm``.
    """
    inside = np.zeros(len(rest), bool)
    inside[limb] = True
    points = centers[solid]
    away = cKDTree(rest[inside]).query(points)[0]
    others = cKDTree(rest[~inside]).query(points)[0]
    points = points[(away < SLEEVE * unit) & (away < others + 0.02 * unit)]
    pieces = np.linalg.norm(np.diff(line, axis=0), axis=1)
    skin = rest[limb]
    # How far along the arm each point is.
    ways = np.diff(line, axis=0) / pieces[:, None]
    along = np.stack([(skin - line[k]) @ ways[k] for k in range(2)], axis=1)
    second = ((skin - line[1]) @ (ways[0] + ways[1])) > 0
    far = np.where(second, pieces[0] + along[:, 1], along[:, 0])
    marks, shifts = [], []
    for mark in np.arange(0.2 * pieces[0], pieces.sum(), EVERY * unit):
        ring = abs(far - mark) < WIDE * unit
        way = ways[int(mark > pieces[0])]
        if ring.sum() <= 10:
            continue
        shift = _tube(skin[ring], way, points, centers[solid], unit)
        if shift is not None:
            marks.append(mark)
            shifts.append(shift)
    out = rest.copy()
    if marks:
        shifts = ndimage.gaussian_filter1d(np.array(shifts), 1, axis=0, mode="nearest")
        moved = [np.interp(far, marks, x) for x in shifts.T]
        # The shoulder stays.
        share = np.clip(far / (0.3 * pieces[0]), 0, 1)
        out[limb] += share[:, None] * np.column_stack(moved)
    return out


@dataclass
class NewArm:
    """An arm made from the other one, in the frame of the asset.

    Attributes:
        index: (N,) which Gaussians are now those of this arm: after the ones that were there
            if there are more.
        source: (N,) which one each is the mirror image of.
        places, turns: (N, 3) and (N, 3, 3) where it is, and how it is turned from the mirror
            image of its source, in the plane x = 0.
        colors: (N, 3) RGB: as bright as the old arm, since an asset is as dark on the side
            that its picture does not show as it was made up, and as the shoulder next to it.
        gone: (M,) Gaussians of the old arm that nothing takes the place of.
    """

    index: np.ndarray
    source: np.ndarray
    places: np.ndarray
    turns: np.ndarray
    colors: np.ndarray
    gone: np.ndarray


def new_arms(
    posed: Gaussians,
    rest: np.ndarray,
    faces: np.ndarray,
    arms: np.ndarray,
    links: sparse.csr_matrix,
    limbs: list[np.ndarray],
    hands: list[Hand],
    pixels: Callable[[np.ndarray], tuple[np.ndarray, np.ndarray]],
    mask: np.ndarray,
) -> NewArm | None:
    """What takes the place of an arm of an asset that is not where the body tells, if its
    picture did not show it.

    Args:
        posed: The asset.
        rest, faces, arms, links: (V, 3), (F, 3), (V,) and (V, V): the body on it, see
            ``BodyMotion``, and which points of it are next to each other.
        limbs, hands: Of the body: the points of each arm, and the hands.
        pixels: Where the camera sees (N, 3) points: (N, 2) pixels and (N,) depths.
        mask: (H, W) booleans, where the picture shows this person.
    """
    if len(limbs) != 2:
        return None
    centers = posed.positions.double().cpu().numpy()
    solid = (posed.opacities > SOLID).cpu().numpy()
    unit = max(np.ptp(centers[solid, 1]), np.ptp(rest[:, 1])) / 1.7
    seen = shown(rest, *pixels(rest), mask, unit)
    lines, forearms, trees, off, share = [], [], [], [], []
    for limb in limbs:
        own = [hand for hand in hands if hand.weights[limb].any()]
        if not own:
            return None
        line = middle_line(rest, links, limb, arms, own[0])
        forearm = limb[own[0].weights[limb].sum(axis=1) <= OWN]
        away = np.linalg.norm(rest[forearm] - line[2], axis=1) / unit
        # Its end tells the most: a stump may be long.
        end, forearm = forearm[away < FOREARM / 2], forearm[away < FOREARM]
        lines.append(line)
        forearms.append(forearm)
        share.append(seen[forearm].mean())
        # What another part of the body explains is not this arm.
        inside = np.zeros(len(rest), bool)
        inside[limb] = True
        points = centers[solid]
        away = cKDTree(rest[inside]).query(points)[0]
        points = points[away < cKDTree(rest[~inside]).query(points)[0] + MAYBE * unit]
        trees.append(cKDTree(points))
        off.append(np.median(trees[-1].query(rest[end])[0]) / unit)
    bad = int(np.argmax(off))
    if off[bad] < ASTRAY or share[bad] > SHOWN:
        return None
    limb, other = limbs[bad], limbs[1 - bad]
    wide, wide_other = (_wider(x, arms, links) for x in (limb, other))
    twin = twins(faces, wide, wide_other, len(rest))
    under = _on_arm(rest, other, lines[1 - bad], centers, solid, unit)
    if (
        twin is None
        or np.median(trees[1 - bad].query(under[forearms[1 - bad]])[0]) > RIGHT * unit
    ):
        logger.warning(
            f"An arm of the asset is {100 * off[bad]:.0f} cm from that of the body, but "
            "the other one cannot take its place"
        )
        return None
    found = np.zeros(len(centers), bool)
    found[solid] = shown(centers[solid], *pixels(centers[solid]), mask, unit)
    old = old_arm(centers, solid, found, rest, limb, lines[bad], unit)
    old |= _crumbs(centers, solid, old, unit)

    # The other arm, as its mirror image and tied to the skin that is under it.
    away, near = cKDTree(under).query(centers, k=NEAREST)
    weights = 1 / (away + 1e-3 * np.ptp(rest, axis=0).max()) ** 2
    weights /= weights.sum(axis=1, keepdims=True)
    # With the shoulder, for the two to overlap.
    inside = np.zeros(len(rest), bool)
    inside[twin] = True
    much = (weights * arms[near] * inside[near]).sum(axis=1)
    source = np.flatnonzero((much >= EDGE) & (away[:, 0] < SLEEVE * unit) & ~old)
    source = source[inside[near[source]].any(axis=1)]
    source = source[_smooth(centers[source], away[source, 0], unit)]
    flip = np.array([-1.0, 1, 1])
    # How the skin around each point turns, from the mirror image to this arm.
    before, after = under[twin] * flip, rest[wide]
    turned = _local_turns(before, after, links[wide][:, wide])
    place = np.full(len(rest), -1)
    place[twin] = np.arange(len(twin))
    near, weights = place[near[source]], weights[source] * (place[near[source]] >= 0)
    weights /= weights.sum(axis=1, keepdims=True)
    offsets = (centers[source] * flip)[:, None] - before[near]
    places = np.einsum("nkij,nkj->nki", turned[near], offsets) + after[near]
    places = np.einsum("nk,nki->ni", weights, places)
    turns = _orthogonal(np.einsum("nk,nkij->nij", weights, turned[near]))

    # What the skin under it does not stretch alike: it hangs beside the arm.
    skin = cKDTree(rest[wide]).query(places)[0]
    kept = skin < away[source, 0] + PULLED * unit
    source, places, turns = source[kept], places[kept], turns[kept]
    kept = _largest(places, unit)
    source, places, turns = source[kept], places[kept], turns[kept]
    places += _to_shoulder(
        places, much[source], solid[source], centers[solid & ~old], lines[bad], unit
    )
    tint = _tint(posed, old & solid & ~found, source[solid[source]])
    # Where it overlaps the shoulder: only what lies on it, of its color.
    trunk = np.flatnonzero(solid & ~old)
    away, near = cKDTree(centers[trunk]).query(places, k=AROUND)
    kept = (much[source] >= OWN) | (away[:, 0] < OVER * unit)
    colors = posed.colors[:, 0].double().cpu().numpy() * SH_C0 + 0.5
    tints = np.median(colors[trunk[near]], axis=1)
    mixed = np.clip((FULL - much[source]) / (FULL - OWN), 0, 1)
    mixed *= np.clip(2 - away[:, 0] / (OVER * unit), 0, 1)
    colors = (colors[source] * tint).clip(0, 1)
    colors += mixed[:, None] * (tints - colors)
    source, places, turns, colors = (x[kept] for x in (source, places, turns, colors))

    old = np.flatnonzero(old)
    order = _slots(centers[old], places)
    count = len(centers)
    more = max(len(places) - len(old), 0)
    index = np.r_[old, np.arange(count, count + more)]
    # Each only once: the others of the old ones go.
    _, first = np.unique(order, return_index=True)
    gone = np.setdiff1d(np.arange(len(index)), first)
    logger.info(
        f"An arm of the asset is {100 * off[bad]:.0f} cm from that of the body, where the "
        f"picture does not show it: the other one takes its place, {len(first)} Gaussians "
        f"for {len(old)}"
    )
    return NewArm(
        index[first],
        source[order[first]],
        places[order[first]],
        turns[order[first]],
        colors[order[first]],
        index[gone],
    )


def _wider(limb: np.ndarray, arms: np.ndarray, links: sparse.csr_matrix) -> np.ndarray:
    """An arm with its shoulder."""
    some = np.flatnonzero(arms > EDGE / 2)
    parts = connected_components(links[some][:, some], directed=False)[1]
    return some[np.isin(parts, parts[np.isin(some, limb)])]


def _to_shoulder(
    places: np.ndarray,
    much: np.ndarray,
    solid: np.ndarray,
    trunk: np.ndarray,
    line: np.ndarray,
    unit: float,
) -> np.ndarray:
    """(N, 3) how to move an arm for its shoulder to lie on that of the asset, less and less
    to the elbow.

    Args:
        places, much: (N, 3) and (N,) the points, and how much each is of the arm.
        solid: (N,) booleans: which show where it is.
        trunk: (M, 3) the asset without this arm.
        line: (3, 3) the shoulder, the elbow and the wrist.
    """
    edge = solid & (much < OWN)
    if edge.sum() < FEWEST:
        return np.zeros_like(places)
    tree, shift = cKDTree(trunk), np.zeros(3)
    for _ in range(STEPS):
        away, near = tree.query(places[edge] + shift)
        trust = 1 / (1 + (away / (0.01 * unit)) ** 2)
        shift += trust @ (trunk[near] - places[edge] - shift) / trust.sum()
    way = line[1] - line[0]
    share = np.clip(1 - (places - line[0]) @ way / (way @ way), 0, 1)
    return (share * share * (3 - 2 * share))[:, None] * shift


def _smooth(points: np.ndarray, away: np.ndarray, unit: float) -> np.ndarray:
    """(N,) booleans: the points about as far from the skin as those around them, on all sides
    of the arm. The others are of clothes that only touch it."""
    near = cKDTree(points).query_ball_point(points[::SOME], ROUND * unit)
    usual = np.array([np.median(away[index]) for index in near])
    usual = usual[cKDTree(points[::SOME]).query(points)[1]]
    return away < np.maximum(LOOSE[0] * usual, LOOSE[1] * unit)


def _crumbs(
    centers: np.ndarray, solid: np.ndarray, old: np.ndarray, unit: float
) -> np.ndarray:
    """(N,) booleans: what is left of an old arm in small pieces next to where it was."""
    left = np.flatnonzero(solid & ~old)
    near = cKDTree(centers[old]).query(centers[left])[0] < THICK * unit
    labels = _pieces(centers[left], unit, DENSE)
    sizes = np.bincount(labels)
    out = np.zeros(len(centers), bool)
    # A few points may still link them to the rest.
    out[left[near & (labels == 0)]] = True
    for k in np.setdiff1d(labels[near], 0):
        if sizes[k] < CRUMB * len(left):
            out[left[labels == k]] = True
    if out.any():
        # And what is not solid around them.
        out |= ~solid & (cKDTree(centers[out]).query(centers)[0] < GRID * unit)
    return out


def _pieces(points: np.ndarray, unit: float, dense: int = 1) -> np.ndarray:
    """(N,) labels: the same for points that hang together; 0 for those where there are less
    than ``dense`` of them."""
    cells = tuple(np.floor((points - points.min(axis=0)) / (GRID * unit)).astype(int).T)
    grid = np.zeros([c.max() + 1 for c in cells], int)
    np.add.at(grid, cells, 1)
    return ndimage.label(grid >= dense, np.ones((3, 3, 3)))[0][cells]


def _largest(points: np.ndarray, unit: float) -> np.ndarray:
    """(N,) booleans: those of the largest piece."""
    labels = _pieces(points, unit)
    return labels == np.bincount(labels).argmax()


def _tint(posed: Gaussians, old: np.ndarray, source: np.ndarray) -> np.ndarray:
    """(3,) how many times brighter the old arm is than the one that is copied."""
    if old.sum() < FEWEST or len(source) < FEWEST:
        return np.ones(3)
    colors = posed.colors[:, 0].double().cpu().numpy() * SH_C0 + 0.5
    ratio = np.median(colors[old], axis=0) / np.median(colors[source], axis=0).clip(
        0.02
    )
    return ratio.clip(1 / BRIGHTER, BRIGHTER)


def _local_turns(
    before: np.ndarray, after: np.ndarray, links: sparse.csr_matrix
) -> np.ndarray:
    """(V, 3, 3) how the points around each one turn, from a place to another."""
    count = np.asarray(links.sum(axis=1))
    a, b = links @ before / count, links @ after / count
    products = np.einsum("vi,vj->vij", after, before).reshape(-1, 9)
    spread = (links @ products / count).reshape(-1, 3, 3)
    return _orthogonal(spread - np.einsum("vi,vj->vij", b, a))


def _orthogonal(matrices: np.ndarray) -> np.ndarray:
    """The rotations closest to (..., 3, 3) matrices."""
    u, _, vt = np.linalg.svd(matrices)
    u[..., 2] *= np.linalg.det(u @ vt)[..., None]
    return u @ vt


def carried(
    arm: NewArm,
    posed: Gaussians,
    frames: list[Gaussians],
    positions: np.ndarray,
    rotations: np.ndarray,
    trunk: np.ndarray,
    asset_frame: int,
) -> tuple[list[Gaussians], np.ndarray, np.ndarray]:
    """The frames with a new arm, and the nodes that were on the old one on it. All of it
    goes as the trunk does there, not yet as an arm.

    Args:
        posed: The asset with this arm, see ``with_arm``.
        frames, positions, rotations: As for ``follow_arms``.
        trunk: (K,) booleans: the nodes of the trunk.
    """
    before = frames[asset_frame].positions.double().cpu().numpy()
    after = posed.positions.double().cpu().numpy()
    # The nodes are on Gaussians.
    lost = np.zeros(len(after), bool)
    lost[arm.index] = lost[arm.gone] = True
    on = cKDTree(before).query(positions[asset_frame])[1]
    moved = np.flatnonzero(lost[on])
    spots = after[on[moved]]
    gone = np.isin(on[moved], arm.gone)
    if gone.any():
        spots[gone] = arm.places[cKDTree(arm.places).query(spots[gone])[1]]
    still = positions[:, trunk]
    points = np.concatenate([arm.places, spots])
    near = cKDTree(still[asset_frame]).query(points, k=NEAREST)[1]
    away = points[:, None] - still[asset_frame][near]
    index = torch.from_numpy(arm.index).to(posed.positions.device)
    spun = Rotation.from_quat(
        posed.rotations[index].double().cpu().numpy()[:, [1, 2, 3, 0]]
    )
    positions, rotations = positions.copy(), rotations.copy()
    start = rotations[asset_frame, moved].copy()
    out = []
    for t, frame in enumerate(frames):
        a, b = still[asset_frame], still[t]
        turn = _orthogonal((b - b.mean(axis=0)).T @ (a - a.mean(axis=0)))
        places = (away @ turn.T + still[t][near]).mean(axis=1)
        positions[t, moved] = places[len(arm.places) :]
        rotations[t, moved] = turn @ start
        if t == asset_frame:
            positions[t, moved] = spots
            out.append(posed)
            continue
        new = _longer(frame, len(posed))
        for name in ("scales", "opacities", "colors"):
            getattr(new, name)[index] = getattr(posed, name)[index]
        new.positions[index] = torch.from_numpy(places[: len(arm.places)]).to(
            new.positions
        )
        turned = (Rotation.from_matrix(turn) * spun).as_quat()[:, [3, 0, 1, 2]]
        new.rotations[index] = torch.from_numpy(turned).to(new.rotations)
        if len(arm.gone):
            new.opacities[torch.from_numpy(arm.gone).to(index)] = 0
        out.append(new)
    return out, positions, rotations


def with_arm(posed: Gaussians, arm: NewArm) -> Gaussians:
    """The asset with this arm."""
    count = max(len(posed), arm.index.max() + 1)
    out = _longer(posed, count)
    device = posed.positions.device
    index, source = (torch.from_numpy(x).to(device) for x in (arm.index, arm.source))
    for name in ("scales", "opacities", "colors"):
        value = getattr(out, name)
        value[index] = getattr(posed, name)[source]
    out.colors[index, 0] = torch.from_numpy((arm.colors - 0.5) / SH_C0).to(out.colors)
    out.positions[index] = torch.from_numpy(arm.places).to(out.positions)
    # The mirror image of a rotation: the axes along the plane turn the other way.
    w, x, y, z = posed.rotations[source].double().cpu().numpy().T
    flipped = Rotation.from_quat(np.column_stack([x, -y, -z, w]))
    spun = (Rotation.from_matrix(arm.turns) * flipped).as_quat()[:, [3, 0, 1, 2]]
    out.rotations[index] = torch.from_numpy(spun).to(out.rotations)
    if len(arm.gone):
        out.opacities[torch.from_numpy(arm.gone).to(device)] = 0
    return out
