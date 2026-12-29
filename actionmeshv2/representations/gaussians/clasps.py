"""Two hands that touch, laid on each other as solid things.

Each hand comes from its own model of the body, a few centimeters and some ten degrees off:
the two then go through each other, or float apart. The pictures tell much more: the outline
of each hand, and where one covers the other, which is in front. So both hands move and turn
a bit about the wrist, until they are where the masks show them, the right one in front,
the skin of one on that of the other, and none of it inside.
"""

from dataclasses import dataclass

import numpy as np
from actionmeshv2.representations.gaussians.cameras import Cameras
from scipy.ndimage import distance_transform_edt, gaussian_filter1d
from scipy.spatial import cKDTree
from scipy.spatial.transform import Rotation

STEPS = 30  # of Gauss-Newton
# In meters, for a person of 1.7 m: from how far an outline is drawn to its mask, at first and
# at last, and the weight of it
FAR, NEAR, SEEN = 0.05, 0.012, 100.0
# How far off a hand may be: across the view, along it, as it turns; and how much more in a
# frame than in the one before
ACROSS, ALONG, TURN = 0.03, 0.1, np.radians(8)
SLIDE, SPIN = 0.02, np.radians(5)
LOOKED = 700  # points of a hand that are compared with all those of the other one
REACH, COVERS, PIXELS = 0.06, 0.012, 300  # around it; what a point covers; pixels used
# To put a hand in front of the other: how far to look, by which steps; how deep skin may be,
# how deep it cannot be; how close it touches
WAY, STEP = 0.15, 0.005
SOFT, DEEPEST, NEXT = 0.003, 0.04, 0.01
AGREE = 4  # points of the skin next to one that is inside, all of which tell so
PRESSES, EVEN = 10, 40  # times that skin gives way; points next to it that go with it
WIDE = 0.06  # from which a gap does not get worse
CELL, FEWEST = 0.008, 6  # to compare which one is in front; cells that tell it
# Weights: of the share of the skin that is inside, of that on the other hand, up to some, of
# the cells that show the wrong one, of a place far from the one told, and of a jump
INSIDE, LAID, ENOUGH, FRONT, RATHER, STEADY = 10.0, 1.0, 0.1, 2.0, 0.05, 0.05
APART = 2.0  # of a gap
# In meters: how far from the middle of the hand that holds it a hidden one may be
GRIP = 0.01
SHY = 2.0  # weight of what hides behind the other hand, against what shows in a wrong place


@dataclass
class HandMotion:
    """A hand at some frames.

    Attributes:
        points, normals: (T, N, 3) all over its skin, and the way out of it there.
        cuff: (T, C, 3) points of the forearm next to it, which go with it.
        rest: (T,) (R, 3) some points of the rest of the person.
        masks: (T,) (H, W) booleans, where the pictures show the person.
        hidden: Whether no picture shows it: something is always in front of it.
        holds: Whether its fingers are bent, as around something.
    """

    points: np.ndarray
    normals: np.ndarray
    cuff: np.ndarray
    rest: list[np.ndarray]
    masks: list[np.ndarray]
    hidden: bool = False
    bare: list[np.ndarray | None] | None = None
    holds: bool = False

    def __post_init__(self):
        self.middles = self.points.mean(axis=1)


@dataclass
class _Shown:
    """What a mask shows around a hand: the pixels ``low`` on, which of them are of the
    person, which are of the other one and may hide the hand, all those of the other one,
    (P, 2) those that only the hand can cover, and which are of the hand, if its color tells
    it."""

    low: np.ndarray
    own: np.ndarray
    hiding: np.ndarray
    other: np.ndarray
    targets: np.ndarray
    bare: np.ndarray | None = None


def lay_on(
    hands: list[HandMotion],
    cameras: Cameras,
    touch: np.ndarray,
    starts: np.ndarray,
    unit: float,
    solid: bool = True,
) -> tuple[np.ndarray, np.ndarray]:
    """Lay two hands on each other: (2, T, 3) how each moves, at the middle of its skin, and
    (2, T, 3) the rotation vectors of its turn about it.

    Args:
        cameras: That of each of these frames.
        touch: (T,) from 0 to 1, how much they have to touch.
        starts: (T,) how far to move the second hand along the view for it to touch.
        unit: A meter, for a person of 1.7 m.
        solid: Whether they must not be in each other: one that is not drawn may.
    """
    fit = _Fit(hands, cameras, touch, unit, solid)
    # Across the view, which does not depend on the other hand, then along it.
    now = fit.outlines()
    split = now.reshape(-1, 2, 2, 3).transpose(2, 1, 0, 3)
    moves, turns = split[0].copy(), split[1]
    shifts = fit.depths(moves, turns, starts)[:, None] * fit.rays
    moves[0] -= shifts / 2
    moves[1] += shifts / 2
    return moves, turns


def press(
    points: list[np.ndarray],
    skins: list[tuple[np.ndarray, np.ndarray]],
    unit: float,
) -> list[np.ndarray]:
    """The points of two hands, both pressed in where one is still in the other.

    Args:
        points: (N, 3) for each hand, what has to move.
        skins: (M, 3) and (M, 3) points all over the skin of each, and the way out there.
        unit: A meter, for a person of 1.7 m.
    """
    counts = [len(p) for p in points]
    now = [np.concatenate([p, s[0]]) for p, s in zip(points, skins, strict=True)]
    around = []
    for each in now:
        away, near = cKDTree(each).query(each, k=min(EVEN, len(each)))
        weights = np.exp(-((away / (NEXT * unit)) ** 2))
        around.append((near, weights / weights.sum(axis=1, keepdims=True)))
    for _ in range(PRESSES):
        pushes = []
        for i in range(2):
            j = 1 - i
            skin, ways = now[j][counts[j] :], skins[j][1]
            away, near = cKDTree(skin).query(now[i], k=AGREE)
            out = ((now[i][:, None] - skin[near]) * ways[near]).sum(axis=2)
            deep = (out < 0).all(axis=1) & (away[:, 0] < DEEPEST * unit)
            push = -np.where(deep, out[:, 0], 0)[:, None] * ways[near[:, 0]] / 2
            near, weights = around[i]
            pushes.append((weights[..., None] * push[near]).sum(axis=1))
        now = [each + push for each, push in zip(now, pushes, strict=True)]
    return [each[:count] for each, count in zip(now, counts, strict=True)]


class _Fit:
    def __init__(
        self,
        hands: list[HandMotion],
        cameras: Cameras,
        touch: np.ndarray,
        unit: float,
        solid: bool = True,
    ):
        self.solid = solid
        self.hands, self.cameras, self.touch, self.unit = hands, cameras, touch, unit
        rays = (hands[0].middles + hands[1].middles) / 2 - cameras.eyes
        self.far = np.linalg.norm(rays, axis=1)
        self.rays = rays / self.far[:, None]
        self.scales = cameras.intrinsics[0, 0] / self.far  # pixels in a unit
        self.shown = [[self._around(i, t) for t in range(len(touch))] for i in range(2)]

    def _pixels(self, points: np.ndarray, t: int) -> tuple[np.ndarray, np.ndarray]:
        return self.cameras.project(points, np.full(len(points), t))

    def _around(self, i: int, t: int) -> _Shown | None:
        hand, scale = self.hands[i], self.scales[t] * self.unit
        mask, other = hand.masks[t], self.hands[1 - i].masks[t]
        pixels, _ = self._pixels(hand.points[t], t)
        size = np.array(mask.shape[::-1])
        low = np.floor(pixels.min(axis=0) - REACH * scale).astype(int)
        high = np.ceil(pixels.max(axis=0) + REACH * scale).astype(int)
        low, high = low.clip(0, size - 2), high.clip(2, size)
        high = np.maximum(high, low + 2)
        window = slice(low[1], high[1]), slice(low[0], high[0])
        own = mask[window]
        if not own.any():
            return None
        bare = None if hand.bare is None else hand.bare[t]
        if bare is None:
            free = ~self._covers(hand.rest[t], low, own.shape, t) & own
        else:
            free = bare = bare[window]
        rows, columns = np.nonzero(free)
        targets = np.stack([columns, rows], axis=1)[:: max(len(rows) // PIXELS, 1)]
        # What is of the other person hides the hand if it is in front of it.
        far = np.median(self._pixels(hand.points[t], t)[1])
        rest = self.hands[1 - i].rest[t]
        rest = rest[self._pixels(rest, t)[1] < far]
        hiding = other[window] & self._covers(rest, low, own.shape, t)
        return _Shown(low, own, hiding, other[window], targets + low + 0.5, bare)

    def _covers(
        self, points: np.ndarray, low: np.ndarray, shape: tuple[int, int], t: int
    ) -> np.ndarray:
        """Which pixels from ``low`` on are covered by some points."""
        free = np.ones(shape, bool)
        at = np.floor(self._pixels(points, t)[0]).astype(int) - low
        at = at[((at >= 0) & (at < shape[::-1])).all(axis=1)]
        free[at[:, 1], at[:, 0]] = False
        if free.all():
            return ~free
        radius = max(COVERS * self.scales[t] * self.unit, 1.5)
        return distance_transform_edt(free) <= radius

    def posed(
        self, moves: np.ndarray, turns: np.ndarray, t: int
    ) -> tuple[list[np.ndarray], list[np.ndarray], list[np.ndarray]]:
        """The points of both hands at a frame, their normals and their cuffs."""
        out: tuple[list, list, list] = ([], [], [])
        for hand, move, turn in zip(self.hands, moves[:, t], turns[:, t], strict=True):
            matrix, middle = Rotation.from_rotvec(turn).as_matrix(), hand.middles[t]
            out[0].append((hand.points[t] - middle) @ matrix.T + middle + move)
            out[1].append(hand.normals[t] @ matrix.T)
            out[2].append((hand.cuff[t] - middle) @ matrix.T + middle + move)
        return out

    def cells(self, points: list[np.ndarray], t: int):
        """The cells of the view that both hands cover: (C, 2) which point of each is in front
        there, (C, 2) and (C, 2) how far their front and their back are, and (C,) whose mask
        it is, 1 for the first one and -1 for the second one."""
        size = max(CELL * self.unit * self.scales[t], 1.0)
        seen, keys, fronts, backs = [], [], [], []
        for own in points:
            pixels, depths = self._pixels(own, t)
            at = np.floor(pixels / size).astype(int)
            at = at[:, 0] * 100_000 + at[:, 1]
            order = np.lexsort([depths, at])
            key, first = np.unique(at[order], return_index=True)
            last = np.append(first[1:], len(order)) - 1
            seen.append(depths)
            keys.append(key)
            fronts.append(order[first])
            backs.append(order[last])
        both, *which = np.intersect1d(keys[0], keys[1], return_indices=True)
        x = ((both // 100_000 + 0.5) * size).astype(int)
        y = ((both % 100_000 + 0.5) * size).astype(int)
        height, width = self.hands[0].masks[t].shape
        inside = (x >= 0) & (x < width) & (y >= 0) & (y < height)
        owner = np.zeros(len(both), int)
        for sign, hand in zip((1, -1), self.hands, strict=True):
            owner[inside] += sign * hand.masks[t][y[inside], x[inside]]
        told = owner != 0
        front = np.stack([fronts[i][which[i]] for i in range(2)], axis=1)[told]
        back = np.stack([backs[i][which[i]] for i in range(2)], axis=1)[told]
        near = np.stack([seen[i][front[:, i]] for i in range(2)], axis=1)
        far = np.stack([seen[i][back[:, i]] for i in range(2)], axis=1)
        return front, near, far, owner[told]

    def depths(
        self, moves: np.ndarray, turns: np.ndarray, starts: np.ndarray
    ) -> np.ndarray:
        """(T,) how far to move the second hand along the view, for the right one to be in
        front, and both to touch but not to be in each other."""
        most = WAY * self.unit
        low, high = min(starts.min(), 0) - most, max(starts.max(), 0) + most
        steps = np.arange(low, high, STEP * self.unit)
        parts = np.stack(
            [self._along(moves, turns, t, steps) for t in range(len(self.touch))]
        )
        return self._chosen(steps, parts, starts)

    def _along(
        self, moves: np.ndarray, turns: np.ndarray, t: int, steps: np.ndarray
    ) -> np.ndarray:
        """(4, S) for each step of the second hand along the view at a frame, the shares of
        the skin inside the other hand and on it, and of the cells that show the wrong one;
        and how far a hand is from the other one or its wrist."""
        parts = np.zeros((4, len(steps)))
        parts[3] = np.inf
        points, normals, cuffs = self.posed(moves, turns, t)
        for i in range(2):
            tree = cKDTree(points[1 - i])
            some = slice(0, LOOKED // 2)
            # The other hand stays, this one moves.
            ways = np.outer(steps if i else -steps, self.rays[t])
            here = points[i][some] + ways[:, None]
            away, closest = tree.query(here, k=AGREE)
            there = normals[1 - i][closest]
            out = ((here[:, :, None] - points[1 - i][closest]) * there).sum(axis=3)
            deep = (out < -SOFT * self.unit).all(axis=2)
            deep &= away[:, :, 0] < DEEPEST * self.unit
            facing = (normals[i][some] * there[:, :, 0]).sum(axis=2) < 0
            close = np.exp(-((away[:, :, 0] / (NEXT * self.unit)) ** 2))
            close *= facing & ~deep
            parts[0] += deep.mean(axis=1) / 2
            parts[1] += close.mean(axis=1) / 2
            arm = cKDTree(np.concatenate([points[1 - i], cuffs[1 - i]]))
            gaps = np.sort(arm.query(here)[0], axis=1)[:, : max(1, here.shape[1] // 20)]
            parts[3] = np.minimum(parts[3], gaps.mean(axis=1))
        _, near, _, owner = self.cells(points, t)
        if len(owner) >= FEWEST:
            front = np.sign(near[:, 1] + steps[:, None] - near[:, 0])
            parts[2] = (front != owner).mean(axis=1)
        return parts

    def _chosen(
        self, steps: np.ndarray, parts: np.ndarray, starts: np.ndarray
    ) -> np.ndarray:
        """The step at each frame, from what ``_along`` tells of all."""
        touch = self.touch[:, None]
        costs = INSIDE * self.solid * parts[:, 0]
        costs -= LAID * touch * np.sqrt((parts[:, 1] / ENOUGH).clip(0, 1))
        costs += FRONT * touch * parts[:, 2]
        # Far from it, nothing else tells which way it is.
        far = (parts[:, 3] / self.unit - NEXT) / WIDE
        costs += APART * touch * far.clip(0, 1)
        costs += RATHER * ((steps - starts[:, None]) / (ALONG * self.unit)) ** 2
        # The cheapest way through all the frames.
        jumps = STEADY * (np.subtract.outer(steps, steps) / (STEP * self.unit)) ** 2
        best, before = costs[0], []
        for cost in costs[1:]:
            ways = best + jumps
            before.append(ways.argmin(axis=1))
            best = ways.min(axis=1) + cost
        chosen = [int(best.argmin())]
        for back in before[::-1]:
            chosen.append(int(back[chosen[-1]]))
        return gaussian_filter1d(steps[chosen[::-1]], 1, mode="nearest")

    def outlines(self) -> np.ndarray:
        """(T, 12) the move and the turn of the first hand, then those of the second one, for
        both to be where the masks show them."""
        count = len(self.touch)
        now = np.zeros((count, 12))
        along = np.einsum("ti,tj->tij", self.rays, self.rays) / self.unit**2
        rather = np.zeros((count, 12, 12))
        for i in (0, 6):
            across = np.eye(3) / self.unit**2 - along
            rather[:, i : i + 3, i : i + 3] = across / ACROSS**2 + along / ALONG**2
            rather[:, i + 3 : i + 6, i + 3 : i + 6] = np.eye(3) / TURN**2
        steady = [1 / (SLIDE * self.unit) ** 2] * 3 + [1 / SPIN**2] * 3
        steady = np.tile(steady, 2)
        for step in range(STEPS):
            soft = self.unit * max(FAR * 0.85**step, NEAR)
            right = -np.einsum("tij,tj->ti", rather, now)
            square = rather.copy()
            for t in range(count):
                places = [self._arm(now[t, 6 * i : 6 * i + 6], i, t) for i in range(2)]
                for i in range(2):
                    pull, matrix = self._outline(places, i, t, soft)
                    right[t, 6 * i : 6 * i + 6] += pull
                    square[t, 6 * i : 6 * i + 6, 6 * i : 6 * i + 6] += matrix
            gaps = np.diff(now, axis=0)
            whole = np.zeros((12 * count, 12 * count))
            for t in range(count):
                block = slice(12 * t, 12 * t + 12)
                whole[block, block] = square[t]
            pull = np.zeros_like(now)
            pull[:-1] += steady * gaps
            pull[1:] -= steady * gaps
            diagonal = np.arange(12 * count)
            links = np.zeros(count)
            links[:-1] += 1
            links[1:] += 1
            whole[diagonal, diagonal] += (links[:, None] * steady).ravel()
            a, b = diagonal[:-12], diagonal[12:]
            whole[a, b] -= np.tile(steady, count - 1)
            whole[b, a] -= np.tile(steady, count - 1)
            change = np.linalg.solve(whole, (right + pull).ravel()).reshape(-1, 12)
            for i in (0, 6):
                most = 0.03 * self.unit
                now[:, i : i + 3] += change[:, i : i + 3].clip(-most, most)
                turn = Rotation.from_rotvec(change[:, i + 3 : i + 6].clip(-0.2, 0.2))
                turn = turn * Rotation.from_rotvec(now[:, i + 3 : i + 6])
                now[:, i + 3 : i + 6] = turn.as_rotvec()
        return now

    def _arm(self, now: np.ndarray, i: int, t: int) -> tuple[np.ndarray, np.ndarray]:
        """Points of a hand and of its cuff, from its middle, and where they are."""
        hand = self.hands[i]
        arms = np.concatenate([hand.points[t, :LOOKED], hand.cuff[t]]) - hand.middles[t]
        arms = Rotation.from_rotvec(now[3:]).apply(arms)
        return arms, arms + hand.middles[t] + now[:3]

    def _outline(
        self, places: list[tuple[np.ndarray, np.ndarray]], i: int, t: int, soft: float
    ) -> tuple[np.ndarray, np.ndarray]:
        """What pulls a hand to where the mask shows it, or where the other hand hides it, and
        to cover all that only it can: minus the gradient, and the Hessian."""
        right, square = np.zeros(6), np.zeros((6, 6))
        shown = self.shown[i][t]
        if shown is None:
            return right, square
        arms, points = places[i]
        pixels, _ = self._pixels(points, t)
        hidden = self._covers(places[1 - i][1], shown.low, shown.own.shape, t)
        taken = shown.own | shown.hiding | (shown.other & hidden)
        at = np.floor(pixels).astype(int) - shown.low
        at = at.clip(0, np.array(taken.shape[::-1]) - 1)
        which = np.flatnonzero(~taken[at[:, 1], at[:, 0]])
        to = _closest(taken, at[which]) + shown.low + 0.5
        shares = np.full(len(which), 1 / len(pixels))
        softs = np.full(len(which), soft)
        if self.hands[i].hidden:
            # Where the picture shows the person, it is not this hand, only the arm.
            under = shown.hiding | (shown.other & hidden)
            spots = at[: len(self.hands[i].points[t][:LOOKED])]
            if under.any():
                out = np.flatnonzero(~under[spots[:, 1], spots[:, 0]])
                there = _closest(under, spots[out]) + shown.low + 0.5
                kept = which >= len(spots)
                which = np.concatenate([which[kept], out])
                to = np.concatenate([to[kept], there])
                shares = np.full(len(which), 1 / len(pixels))
                softs = np.full(len(which), FAR * self.unit)
        elif shown.own.any():
            # The other hand may hide some of it, but better not more than it has to.
            behind = np.flatnonzero((taken & ~shown.own)[at[:, 1], at[:, 0]])
            out = _closest(shown.own, at[behind]) + shown.low + 0.5
            which, to = np.concatenate([which, behind]), np.concatenate([to, out])
            shares = np.concatenate([shares, np.full(len(behind), SHY / len(pixels))])
            softs = np.concatenate([softs, np.full(len(behind), FAR * self.unit)])
        if shown.bare is not None and shown.bare.any():
            # On the person, but not on the hand: on a sleeve.
            spots = at[: len(self.hands[i].points[t][:LOOKED])]
            on = (shown.own & ~shown.bare)[spots[:, 1], spots[:, 0]]
            out = np.flatnonzero(on)
            which = np.concatenate([which, out])
            there = _closest(shown.bare, spots[out]) + shown.low + 0.5
            to = np.concatenate([to, there])
            shares = np.concatenate([shares, np.full(len(out), 1 / len(pixels))])
            softs = np.concatenate([softs, np.full(len(out), FAR * self.unit)])
        if len(shown.targets) >= FEWEST and not self.hands[i].hidden:
            near = cKDTree(pixels).query(shown.targets)[1]
            which = np.concatenate([which, near])
            to = np.concatenate([to, shown.targets])
            shares = np.concatenate([shares, np.full(len(near), 1 / len(near))])
            softs = np.concatenate([softs, np.full(len(near), soft)])
        gaps = (to - pixels[which]) / self.scales[t]
        trust = SEEN * shares * (softs / ((gaps**2).sum(axis=1) + softs**2)) ** 2
        if self.hands[i].hidden and self.hands[1 - i].holds:
            # Nothing shows where it is, but that hand is around it.
            count = len(self.hands[0].points[t][:LOOKED])
            middles = [place[1][:count].mean(axis=0) for place in places]
            gap = middles[1 - i] - middles[i]
            gap -= (gap @ self.rays[t]) * self.rays[t]
            weight = self.touch[t] / (GRIP * self.unit) ** 2
            right[:3] += weight * gap
            square[:3, :3] += weight * (
                np.eye(3) - np.outer(self.rays[t], self.rays[t])
            )
        for axis, gap in zip(self.cameras.axes[t][:2], gaps.T, strict=True):
            turned = np.cross(arms[which], axis)
            slopes = np.hstack([np.broadcast_to(axis, turned.shape), turned])
            right += slopes.T @ (trust * gap)
            square += slopes.T @ (slopes * trust[:, None])
        return right, square


def _closest(mask: np.ndarray, spots: np.ndarray) -> np.ndarray:
    """(N, 2) the pixels of a mask next to (N, 2) others."""
    index = distance_transform_edt(~mask, return_distances=False, return_indices=True)
    return index[::-1, spots[:, 1], spots[:, 0]].T
