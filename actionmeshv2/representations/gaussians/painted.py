"""Hands made anew: the shape is that of the model of the body, the colors are those of the video.

A splat made from one picture has bad hands: they are small there, maybe closed, blurred or
hidden. Fingers come out stuck together, with some of the background between them. The model
of the body always has five fingers, and the video shows them in other frames.

In each picture, the hand of the body is first laid on the outline of the person: it is some
pixels off, which is much for a finger. Then each point of its skin takes its color from the
pictures that show it best. What none shows is painted as what is near, on the same side of
the hand: the back of a hand and its palm may be of different colors.
"""

import logging
from dataclasses import dataclass

import numpy as np
from actionmeshv2.representations.gaussians.swapping import outward_of
from scipy.ndimage import distance_transform_edt, map_coordinates
from scipy.spatial import cKDTree

from actionmeshv2.representations.gaussians.bare import bare_hand, tone
from actionmeshv2.representations.gaussians.bodies import BodyMotion, _neighbors
from actionmeshv2.representations.gaussians.hands import Hand, _joints, find_hands

logger = logging.getLogger("actionmeshv2")

POINTS, FOREARM = 9000, 9000  # on the skin of a hand, and of the forearm next to it
CUFF = 0.2  # length of this forearm, in meters for a person of 1.7 m, as all below
# To lay a hand on the outline: points of each, steps, how far to look, as shares of the
# size of the hand, and how far off the model may be: pixels as a share too, angles, size
SOME, STEPS = 500, 12
FAR, NEAR, AROUND = 0.3, 0.05, 0.45
SHIFT, TURN, BEND, GROW = 0.12, 0.2, 0.25, 0.1
CLEAR = 0.15  # share of the hand that may be in front of the rest of the body for this
ALONE = (
    0.75  # share of the person around the hand that is the hand, if it holds nothing
)
LAID = 0.75  # share of it that is on the person then, at least
# What a picture tells of a point: it faces the camera by this cosine at least, nothing of
# the body is nearer by this much, in meters, and it is this far inside the outline, in
# pixels, to count as much as it can
FACING, BEHIND, INSIDE = 0.2, 0.012, 2.0
EDGE = 0.02  # the same, as a share of the size of the hand, if this is more
SHARP = 6  # how much more the best pictures of a point count than the others: a power
# How far from the usual colors of the skin a point may be, in logarithms: redder than green,
# bluer than green, and brighter; beyond that of most points, by this many deviations
SKIN, MOST = np.array([0.04, 0.05, 0.25]), 2.5
# Between both hands, as one may be in the shade: at most this much less red, less blue and
# darker, or more
LESS, MORE = np.array([-0.08, -0.1, -1.0]), np.array([0.35, 0.1, 1.0])
REDDER, GLOVES = 0.06, 0.2  # than green, and share of a hand that is, without gloves
MATCH = 0.6  # share of a hand that has these colors in a picture, at least
FEW, HIDDEN, HOLDS = 0.03, 0.3, 0.5  # shares: see ``PaintedHand.known``
SEEN = 0.05  # of the best weight, to be seen at all
SMOOTH = 15  # times that the colors of unseen points are spread
# How far the colors of unseen points come from, and what it costs, in meters, to take them
# from the forearm, from the other hand, and from the other side of the hand
SPREAD, OF_ARM, OF_OTHER, OF_SIDE = 0.006, 0.03, 0.05, 0.12


@dataclass
class PaintedHand:
    """The skin of a hand of the body, and of the forearm next to it, in color.

    Attributes:
        hand: Its bones.
        count: How many points are of the hand: the first ones.
        corners, parts: (N, 3) and (N, 3) the vertices around each point, and their shares.
        colors: (N, 3) between 0 and 1.
        seen: (N,) booleans: which ones a picture shows.
        palm: (N,) from 1, on the side of the palm, to -1, on the back.
        frames: The pictures that it is painted from.
        behind: Share of it that is behind something else, in most pictures.
        holds: Share of the pictures that show it next to what it holds, not alone.
        total: How many pictures there are.
        bare: (T,) its masks, where it comes out of a sleeve and its color tells it.
    """

    hand: Hand
    count: int
    corners: np.ndarray
    parts: np.ndarray
    colors: np.ndarray
    seen: np.ndarray
    palm: np.ndarray
    frames: list[int]
    behind: float
    holds: float
    total: int
    bare: list[np.ndarray | None] | None = None

    @property
    def known(self) -> bool:
        """Whether it is better than nothing, or than that of a splat: not if no picture
        shows it, unless something is in front of it. It may be in a pocket. And what it
        holds is in the splat, but not here."""
        if self.holds > HOLDS:
            return False
        return len(self.frames) >= FEW * self.total or self.behind > HIDDEN

    def at(
        self, skin: np.ndarray, some: np.ndarray | slice = slice(None)
    ) -> tuple[np.ndarray, np.ndarray]:
        """(N, 3) and (N, 3) the points, or some of them, and the way out of the (V, 3) skin
        of a frame."""
        return _points(skin, self.corners[some], self.parts[some])

    def area(self, skin: np.ndarray) -> float:
        """That of the skin of the hand."""
        corners = np.unique(self.corners[: self.count], axis=0)
        a, b, c = (skin[corners[:, i]] for i in range(3))
        return float(np.linalg.norm(np.cross(b - a, c - a), axis=1).sum() / 2)


@dataclass
class _Patch:
    """Points on the skin of a hand and of the forearm next to it: the first ``count`` ones
    are those of the hand."""

    corners: np.ndarray
    parts: np.ndarray
    count: int


def paint_hands(
    body: BodyMotion,
    pictures: list[np.ndarray],
    masks: list[np.ndarray],
    others: list[np.ndarray] | None = None,
) -> list[PaintedHand | None]:
    """The hands of a body, painted. None for one that no picture shows.

    Args:
        body: With ``bones`` and ``parents``.
        pictures: (T,) (H, W, 3) between 0 and 255.
        masks: (T,) (H, W) booleans, the person in each.
        others: (T,) (H, W) booleans, what may hide the person.
    """
    if body.bones is None or body.parents is None:
        raise ValueError("the model of the body does not tell its bones")
    links = _neighbors(body.faces, body.vertices.shape[1])
    hands = find_hands(body.bones, body.parents, body.arms, links)
    unit = np.median(np.ptp(body.vertices, axis=1).max(axis=1)) / 1.7
    pixels = body.vertices[..., :2] / body.vertices[..., 2:]
    pixels = pixels * body.focals[:, None, None] + body.center

    bares = [bare_hand(body, hand, pixels, pictures, masks) for hand in hands]
    looks = [
        _look(body, hand, _patch(body, hand, unit), pixels, pictures, masks, bare, unit)
        for hand, bare in zip(hands, bares, strict=True)
    ]
    # Both hands have the same skin: that of the one which is seen best alone.
    skins = [look.skin() for look in looks]
    known = [skin for skin in skins if skin is not None]
    first = max(known, key=lambda skin: skin.sure) if known else None
    told = []
    for look, skin in zip(looks, skins, strict=True):
        if skin is not None:
            apart = skin.usual - first.usual
        if skin is None or (apart < LESS).any() or (apart > MORE).any():
            skin = first
        colors, weights, frames = look.together(skin)
        told.append((look.patch, colors, weights, frames))
    # Each point in a pose that all share, to tell how far they are from each other.
    laid = [_flat(body, h, p, unit) for h, (p, *_) in zip(hands, told, strict=True)]
    out: list[PaintedHand | None] = []
    for k, (hand, (patch, colors, weights, frames)) in enumerate(
        zip(hands, told, strict=True)
    ):
        filled = _fill(k, [j for j in range(len(hands)) if j != k], told, laid)
        if filled is None:
            out.append(None)
            continue
        seen = weights > 0
        out.append(
            PaintedHand(
                hand,
                patch.count,
                patch.corners,
                patch.parts,
                filled,
                seen,
                laid[k][1],
                frames,
                _behind(pixels[:, hand.weights.sum(axis=1) > 0.5], others),
                looks[k].holds,
                len(pictures),
                bares[k],
            )
        )
        logger.info(
            f"A hand is painted from {len(frames)} pictures, which show "
            f"{100 * seen[: patch.count].mean():.0f}% of it"
        )
    return out


def _behind(pixels: np.ndarray, others: list[np.ndarray] | None) -> float:
    """The share of (T, N, 2) pixels that something else covers, in most pictures."""
    if others is None:
        return 0.0
    shares = []
    for own, other in zip(pixels, others, strict=True):
        height, width = other.shape
        cells = np.round(own).astype(int)
        fine = ((cells >= 0) & (cells < [width, height])).all(axis=1)
        cells = cells.clip(0, [width - 1, height - 1])
        shares.append((other[cells[:, 1], cells[:, 0]] & fine).mean())
    return float(np.median(shares))


def _patch(body: BodyMotion, hand: Hand, unit: float) -> _Patch:
    """Points spread evenly over the hand and the forearm next to it."""
    whole = hand.weights.sum(axis=1)
    skin = body.vertices[0]
    wrist = _joints(skin, hand)[0]
    near = np.linalg.norm(skin - wrist, axis=1) < CUFF * unit
    near &= (body.arms > 0.5) & (whole <= 0.5)
    rng = np.random.default_rng(0)
    corners, parts = [], []
    for own, count in ((whole > 0.5, POINTS), (near, FOREARM)):
        faces = body.faces[own[body.faces].all(axis=1)]
        if len(faces) == 0:
            continue
        a, b, c = (skin[faces[:, i]] for i in range(3))
        areas = np.linalg.norm(np.cross(b - a, c - a), axis=1)
        # Each triangle has its share, and none is left empty by chance.
        order = rng.permutation(len(faces))
        total = np.cumsum(areas[order])
        steps = (np.arange(count) + 0.5) / count * total[-1]
        chosen = np.searchsorted(total, steps)
        inside = (steps - total[chosen]) / areas[order][chosen] + 1
        other = (np.arange(count) * 0.6180339887) % 1
        root = np.sqrt(inside.clip(0, 1))
        corners.append(faces[order[chosen]])
        parts.append(np.column_stack([1 - root, root * (1 - other), root * other]))
    return _Patch(np.concatenate(corners), np.concatenate(parts), POINTS)


def _points(
    skin: np.ndarray, corners: np.ndarray, parts: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    """(N, 3) points on a skin and (N, 3) the way out of it there."""
    a, b, c = (skin[corners[:, i]] for i in range(3))
    ways = np.cross(b - a, c - a)
    ways /= np.maximum(np.linalg.norm(ways, axis=1, keepdims=True), 1e-12)
    return np.einsum("nc,nci->ni", parts, skin[corners]), ways


@dataclass
class _Skin:
    """The tone of the skin of someone: (3,) the usual one and how much it changes, see
    ``tone``, and how well it is known."""

    usual: np.ndarray
    spread: np.ndarray
    sure: float


@dataclass
class _Look:
    """What each picture shows of the points of a patch.

    Attributes:
        frames: (F,) which pictures.
        clear: (F,) booleans: those where nothing of the person is behind the hand.
        colors: (F, N, 3) between 0 and 1.
        weights: (F, N) how well each point is seen.
        deep: (F, N) how far inside the outline it is, 1 where it does not matter anymore.
        holds: See ``PaintedHand``.
    """

    patch: _Patch
    frames: np.ndarray
    clear: np.ndarray
    colors: np.ndarray
    weights: np.ndarray
    deep: np.ndarray
    holds: float

    def skin(self) -> _Skin | None:
        """The tone of the hand, if it is seen alone."""
        n = self.patch.count
        sure = self.weights[self.clear, :n] * self.deep[self.clear, :n] ** 2
        if (sure > 0).sum() < 200:
            return None
        tones = tone(self.colors[self.clear, :n])[sure > 0]
        sure = sure[sure > 0]
        # All skins are redder than a gray sleeve; gloves may not be.
        red = tones[:, 0] > REDDER
        if sure[red].sum() > GLOVES * sure.sum():
            tones, sure = tones[red], sure[red]
        usual = np.array([_median(x, sure) for x in tones.T])
        spread = [_median(abs(x - m), sure) for x, m in zip(tones.T, usual)]
        return _Skin(usual, 1.5 * np.array(spread), float(sure.sum()))

    def together(self, skin: _Skin | None) -> tuple[np.ndarray, np.ndarray, list[int]]:
        """(N, 3) colors of the points, (N,) how well the pictures tell them, and which
        pictures do, given the usual tone of the skin."""
        n = self.patch.count
        weights = self.weights.copy()
        if skin is not None and len(weights):
            far = abs(tone(self.colors) - skin.usual) - MOST * skin.spread
            like = np.exp(-((np.maximum(far, 0) / SKIN) ** 2).sum(axis=2) / 2)
            part = (weights[:, :n] * like[:, :n]).sum(axis=1)
            part /= np.maximum(weights[:, :n].sum(axis=1), 1e-12)
            # Rings and nails are of other colors, where nothing else can be.
            other = self.clear[:, None] * np.clip(2 * self.deep - 1, 0, 1)
            like[:, :n] = np.maximum(like, other)[:, :n]
            like[part < MATCH] = 0
            weights *= like
        if len(weights) == 0 or weights.max() <= 0:
            count = weights.shape[1]
            return np.zeros((count, 3)), np.zeros(count), []
        best = weights.max(axis=0)
        share = np.where(best > 0, weights / np.maximum(best, 1e-12), 0) ** SHARP
        share /= np.maximum(share.sum(axis=0), 1e-12)
        colors = np.einsum("tn,tni->ni", share, self.colors)
        best = np.where(best > SEEN * np.quantile(best[:n], 0.9), best, 0)
        used = share[:, :n][:, best[:n] > 0].sum(axis=1)
        return colors, best, [int(t) for t in self.frames[used > 1]]


def _median(values: np.ndarray, weights: np.ndarray) -> float:
    order = np.argsort(values)
    total = np.cumsum(weights[order])
    return float(values[order][np.searchsorted(total, total[-1] / 2)])


def _look(
    body: BodyMotion,
    hand: Hand,
    patch: _Patch,
    pixels: np.ndarray,
    pictures: list[np.ndarray],
    masks: list[np.ndarray],
    bare: list[np.ndarray | None] | None,
    unit: float,
) -> _Look:
    """What each picture shows of a hand."""
    count = len(pictures)
    outward = outward_of(body.vertices[0], body.faces)
    whole = hand.weights.sum(axis=1)
    middles = np.stack([p[whole > 0.5].mean(axis=0) for p in pixels])
    speeds = np.zeros(count)
    if count > 1:
        steps = np.linalg.norm(np.diff(middles, axis=0), axis=1)
        speeds = np.minimum(np.r_[steps[:1], steps], np.r_[steps, steps[-1:]])
    found, full = [], []
    for t in range(count):
        if bare is not None and bare[t] is None:
            continue
        # What of the picture is the hand, and what is the forearm.
        shown = masks[t] if bare is None else bare[t]
        height, width = shown.shape
        own = pixels[t][whole > 0.5]
        size = np.ptp(own, axis=0).max()
        inside = ((own >= 0) & (own < [width, height])).all(axis=1).mean()
        laid = None
        if inside >= 0.5:
            laid = _lay(body, hand, pixels[t], shown, size, bare is not None)
        if laid is None:
            continue
        flat, trust, clear, holds = laid
        full.append(holds)
        skin = body.vertices[t]
        places, ways = _points(skin, patch.corners, patch.parts)
        spots = np.einsum("nc,nci->ni", patch.parts, flat[patch.corners])
        facing = -outward * (ways * places).sum(axis=1)
        facing /= np.linalg.norm(places, axis=1)
        weight = np.clip((facing - FACING) / (1 - FACING), 0, 1)
        weight *= _in_front(skin, flat, spots, places[:, 2], size, unit)
        x0, y0 = np.maximum(np.floor(spots.min(axis=0)).astype(int) - 8, 0)
        x1, y1 = np.ceil(spots.max(axis=0)).astype(int) + 9
        if shown[y0:y1, x0:x1].size == 0:
            continue
        # Away from the outline, where the colors mix with those behind.
        at = (spots - [x0, y0]).T[::-1]
        edges = []
        for mask in (shown, masks[t]):
            edge = distance_transform_edt(np.pad(mask[y0:y1, x0:x1], 1))[1:-1, 1:-1]
            edges.append(map_coordinates(edge, at, order=1, cval=0.0))
        edge = np.r_[edges[0][: patch.count], edges[1][patch.count :]]
        edge = np.clip(edge / max(INSIDE, EDGE * size), 0, 2) / 2
        weight *= np.clip(2 * edge, 0, 1) ** 2
        picture = pictures[t][y0:y1, x0:x1].astype(float) / 255
        colors = [
            map_coordinates(picture[..., i], at, order=1, mode="nearest")
            for i in range(3)
        ]
        # A large hand that does not move is the best.
        weight *= trust * size / (size + 20) / (1 + speeds[t] / (0.05 * size))
        found.append((t, clear, np.stack(colors, axis=1), weight, edge))
    if not found:
        n = len(patch.corners)
        return _Look(
            patch,
            np.zeros(0, int),
            np.zeros(0, bool),
            np.zeros((0, n, 3)),
            *np.zeros((2, 0, n)),
            0.0,
        )
    alone = np.array([clear for _, clear, *_ in found])
    holding = np.sum(full) / max(np.sum(full) + alone.sum(), 1)
    return _Look(
        patch, *(np.stack(x) for x in zip(*found, strict=True)), float(holding)
    )


def _in_front(
    skin: np.ndarray,
    flat: np.ndarray,
    spots: np.ndarray,
    depths: np.ndarray,
    size: float,
    unit: float,
) -> np.ndarray:
    """(N,) booleans: points that nothing of the body hides."""
    cell = max(size / 25, 1.0)
    low = spots.min(axis=0) - cell
    shape = np.ceil((np.ptp(spots, axis=0) + 2 * cell) / cell).astype(int) + 1
    all_spots = np.concatenate([flat, spots])
    all_depths = np.concatenate([skin[:, 2], depths])
    cells = np.floor((all_spots - low) / cell).astype(int)
    fine = ((cells >= 0) & (cells < shape)).all(axis=1)
    nearest = np.full(shape, np.inf)
    np.minimum.at(nearest, tuple(cells[fine].T), all_depths[fine])
    own = np.floor((spots - low) / cell).astype(int)
    return depths < nearest[tuple(own.T)] + BEHIND * unit


def _lay(
    body: BodyMotion,
    hand: Hand,
    pixels: np.ndarray,
    mask: np.ndarray,
    size: float,
    alone: bool = False,
) -> tuple[np.ndarray, float, bool, bool] | None:
    """(V, 2) the pixels of the body, the hand moved onto the outline of the person, how
    much to trust it, whether nothing of the person is behind it, without which it stays
    where it was, and whether it holds something. None if it is not on the person.

    The hand moves, turns and grows in the picture, and each finger turns at its joints.

    Args:
        mask: (H, W) booleans, the person, or only the hand (``alone``).
    """
    height, width = mask.shape
    whole = hand.weights.sum(axis=1)
    own = np.flatnonzero(whole > 0.5)
    rng = np.random.default_rng(0)
    middle = pixels[own].mean(axis=0)
    # What of the person is next to the hand, and nearer to it than to the rest.
    x0, y0 = np.maximum((middle - 1.2 * size).astype(int), 0)
    x1, y1 = (middle + 1.2 * size).astype(int) + 1
    ys, xs = np.nonzero(mask[y0:y1, x0:x1])
    around = np.column_stack([xs + x0, ys + y0]).astype(float)
    rest = pixels[whole <= 0.5]
    to_hand = cKDTree(pixels[own]).query(around)[0] if len(around) else np.zeros(0)
    to_rest = cKDTree(rest).query(around)[0] if len(around) else np.zeros(0)
    if not alone:
        around = around[(to_hand < AROUND * size) & (to_hand < to_rest)]
    # In front of the body, the outline does not tell where it is.
    trunk = pixels[(body.arms < 0.1)]
    over = cKDTree(trunk).query(pixels[own])[0] < 0.1 * size

    def on(spots: np.ndarray) -> float:
        cells = np.round(spots).astype(int)
        fine = ((cells >= 0) & (cells < [width, height])).all(axis=1)
        cells = cells.clip(0, [width - 1, height - 1])
        return float((mask[cells[:, 1], cells[:, 0]] & fine).mean())

    if (over.mean() > CLEAR and not alone) or len(around) < 20:
        share = on(pixels[own])
        return (pixels, 0.1 * share, False, False) if share > LAID else None
    if len(around) > SOME:
        around = around[rng.choice(len(around), SOME, replace=False)]
    some = rng.choice(own, SOME, replace=len(own) < SOME)
    weights = hand.weights[some] / whole[some, None]
    count = len(hand.parents)
    under = np.eye(count)
    for k in range(count - 1, 0, -1):
        under[hand.parents[k]] += under[k]
    under = np.minimum(under, 1)
    joints = np.stack(
        [_middle(pixels, hand, k) for k in range(count)]
    )  # where each turns
    angles, shift, grown = np.zeros(count), np.zeros(2), 0.0

    def posed(points: np.ndarray, shares: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        places, turned = np.empty_like(joints), np.zeros(count)
        places[0], turned[0] = joints[0] + shift, angles[0]
        for k, up in enumerate(hand.parents[1:], 1):
            turned[k] = turned[up] + angles[k]
            places[k] = places[up] + np.exp(grown) * _spun(
                joints[k] - joints[up], turned[up]
            )
        each = np.stack(
            [
                np.exp(grown) * _spun(points - joints[k], turned[k]) + places[k]
                for k in range(count)
            ],
            axis=1,
        )
        return np.einsum("nb,nbi->ni", shares, each), places

    carried = weights @ under.T
    tree = cKDTree(around)
    stiff = np.r_[
        np.full(1, 1 / TURN**2),
        np.full(count - 1, 1 / BEND**2),
        np.full(2, 1 / (SHIFT * size) ** 2),
        1 / GROW**2,
    ]
    for step in range(STEPS):
        soft = size * max(FAR * 0.7**step, NEAR)
        moved, places = posed(pixels[some], weights)
        to = tree.query(moved)[1]
        of = cKDTree(moved).query(around)[1]
        index = np.r_[np.arange(len(moved)), of]
        gaps = np.concatenate([around[to] - moved, around - moved[of]])
        share = np.r_[
            np.full(len(moved), 1 / len(moved)), np.full(len(of), 1 / len(of))
        ]
        trust = share * (soft**2 / ((gaps**2).sum(axis=1) + soft**2)) ** 2 / soft**2
        arms = moved[index][:, None] - places
        slopes = np.zeros((len(index), 2, count + 3))
        slopes[:, 0, :count] = -arms[..., 1] * carried[index]
        slopes[:, 1, :count] = arms[..., 0] * carried[index]
        slopes[:, :, count : count + 2] = np.eye(2)
        slopes[:, :, -1] = arms[:, 0]
        flat = slopes.reshape(-1, count + 3)
        off = np.r_[angles, shift, grown]
        hard = 0.03 * stiff
        if step < STEPS // 3:
            hard = hard * np.r_[1, np.full(count - 1, 1e3), 1, 1, 1]
        square = flat.T @ (flat * np.repeat(trust, 2)[:, None]) + np.diag(hard)
        right = flat.T @ (gaps * trust[:, None]).ravel() - hard * off
        change = np.linalg.solve(square, right)
        angles += change[:count].clip(-0.3, 0.3)
        shift += change[count : count + 2]
        grown = float(np.clip(grown + change[-1], -0.3, 0.3))
    out = pixels.copy()
    near = np.flatnonzero(whole > 0)
    shares = hand.weights[near] / whole[near, None]
    moved = posed(pixels[near], shares)[0]
    out[near] += whole[near, None] * (moved - pixels[near])
    share = on(out[own])
    if share <= LAID:
        return None
    away = cKDTree(out[near]).query(around)[0]
    if (away < 2 * NEAR * size).mean() < ALONE:  # it holds something
        return pixels, 0.1 * share, False, True
    return out, share**2, True, False


def _middle(pixels: np.ndarray, hand: Hand, k: int) -> np.ndarray:
    """(2,) where a bone turns, in a picture."""
    own, up = hand.weights[:, k], hand.parents[k]
    other = 1 - hand.weights.sum(axis=1) if up < 0 else hand.weights[:, up]
    shared = own * other * (own > 0)
    shared = shared if shared.sum() > 0 else own
    return shared @ pixels / shared.sum()


def _spun(points: np.ndarray, angle: float) -> np.ndarray:
    c, s = np.cos(angle), np.sin(angle)
    return points @ np.array([[c, s], [-s, c]])


def _flat(
    body: BodyMotion, hand: Hand, patch: _Patch, unit: float
) -> tuple[np.ndarray, np.ndarray]:
    """(N, 3) the points in the frame of the palm, in meters, in the picture where the hand
    is the most open: along the fingers, across, and out of the back of it; and (N,) how
    much each looks to the side of the palm, from -1 to 1. The left hand is as in a mirror.
    """
    outward = outward_of(body.vertices[0], body.faces)
    tips = [f[-1] for f in hand.fingers]
    joints = np.stack([_joints(x, hand) for x in body.vertices])
    open_ = np.linalg.norm(joints[:, tips] - joints[:, :1], axis=2).sum(axis=1)
    t = int(open_.argmax())
    # The thumb is the finger whose first joint is the nearest to the wrist, for its length.
    bases = np.array([f[0] for f in hand.fingers])
    long = np.linalg.norm(joints[t, bases] - joints[t, 0], axis=1)
    thumb = int(long.argmin())
    others = [k for k in range(len(bases)) if k != thumb]
    # Fingers bend to the palm: where their ends go when they do.
    along = joints[t, bases[others]].mean(axis=0) - joints[t, 0]
    along /= np.linalg.norm(along)
    knuckles = joints[t, bases[others]]
    across = np.linalg.svd(knuckles - knuckles.mean(axis=0))[2][0]
    across -= (across @ along) * along
    across /= np.linalg.norm(across)
    if across @ (joints[t, bases[thumb]] - joints[t, 0]) < 0:
        across = -across
    normal = np.cross(along, across)
    bends = 0.0
    for q in joints:
        a = q[bases[others]].mean(axis=0) - q[0]
        a /= np.linalg.norm(a)
        c = np.linalg.svd(q[bases[others]] - q[bases[others]].mean(axis=0))[2][0]
        c -= (c @ a) * a
        if c @ (q[bases[thumb]] - q[0]) < 0:
            c = -c
        n = np.cross(a, c)
        for k in others:
            finger = hand.fingers[k]
            bends += float((q[finger[-1]] - q[finger[0]]) @ n)
    normal = -normal * np.sign(bends or 1.0) / np.linalg.norm(normal)
    places, ways = _points(body.vertices[t], patch.corners, patch.parts)
    frame = np.stack([along, across, normal])
    places = (places - joints[t, 0]) @ frame.T / unit
    side = -outward * (ways @ normal)
    return places, side


def _fill(
    k: int, others: list[int], told: list[tuple], laid: list[tuple]
) -> np.ndarray | None:
    """(N, 3) the colors of all points of a hand: those that no picture shows take them from
    what is near on the same side, on the hand, the forearm, or the other hand."""
    patch, colors, weights, _ = told[k]
    places, side = laid[k]
    n = patch.count
    sources = []  # places, sides, colors, trust, cost
    seen = weights > 0
    own = np.flatnonzero(seen[:n])
    if len(own) > 30:
        sources.append((places[own], side[own], colors[own], weights[own], 0.0))
        usual = np.median(tone(colors[own]), axis=0)
        arm = n + np.flatnonzero(seen[n:])
        # Skin, not a sleeve: darker skin is redder, and less blue.
        next_to = np.median(tone(colors[arm]), axis=0) if len(arm) > 30 else -usual
        if next_to[0] > usual[0] - SKIN[0] and next_to[1] < usual[1] + SKIN[1]:
            sources.append((places[arm], side[arm], colors[arm], weights[arm], OF_ARM))
    for j in others:
        found = np.flatnonzero(told[j][2][: told[j][0].count] > 0)
        if len(found) <= 30:
            continue
        where, looks, tint = laid[j][0][found], laid[j][1][found], told[j][1][found]
        # In another light, maybe: as told by what is seen on both.
        gain = _gain(places[own], side[own], colors[own], where, looks, tint)
        sources.append((where, looks, tint * gain, told[j][2][found], OF_OTHER))
    if not sources:
        return None
    out = colors.clip(0, 1)
    lacks = np.flatnonzero(~seen)
    if len(lacks) == 0:
        return out
    total, sums = np.zeros(len(lacks)), np.zeros((len(lacks), 3))
    least = np.full(len(lacks), np.inf)
    found = []
    for where, looks, tint, trust, cost in sources:
        for way in (1, -1):
            some = looks * way > 0
            if some.sum() < 30:
                continue
            away, near = cKDTree(where[some]).query(places[lacks], k=30)
            # Between both sides, as on the edge of a finger, either will do.
            apart = np.clip(0.2 - side[lacks] * way, 0, 1)[:, None] * OF_SIDE
            far = away + cost + apart
            found.append((far, tint[some][near], trust[some][near]))
            least = np.minimum(least, far.min(axis=1))
    for far, tint, trust in found:
        share = np.exp(-(far - least[:, None]) / SPREAD) * trust
        total += share.sum(axis=1)
        sums += np.einsum("nk,nki->ni", share, tint)
    out[lacks] = (sums / np.maximum(total, 1e-12)[:, None]).clip(0, 1)
    # No seams: each as those around it, on the same side.
    spread = np.column_stack([places, 0.02 * side])
    near = cKDTree(spread).query(spread[lacks], k=12)[1]
    for _ in range(SMOOTH):
        out[lacks] = out[near].mean(axis=1)
    return out


def _gain(
    places: np.ndarray,
    side: np.ndarray,
    colors: np.ndarray,
    where: np.ndarray,
    looks: np.ndarray,
    tint: np.ndarray,
) -> np.ndarray:
    """(3,) how much brighter a hand is than the other, where both are seen."""
    if len(places) <= 30:
        return np.ones(3)
    away, near = cKDTree(np.column_stack([where, 0.05 * looks])).query(
        np.column_stack([places, 0.05 * side])
    )
    both = away < 0.015
    if both.sum() <= 30:
        # Never the same place: only as bright on the whole.
        ratio = np.median(colors.mean(axis=1)) / np.median(tint.mean(axis=1))
        return np.full(3, ratio)
    return np.median(colors[both], axis=0) / np.median(tint[near[both]], axis=0)
