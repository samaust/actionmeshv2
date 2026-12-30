"""The fingers of a model of the body, laid on those of an asset, and closed on a ball.

The body lies on the asset within a centimeter or two, which is the width of a finger: a
finger of the asset would be tied to the skin of the next one. So the hand of the body is
first laid on the hand of the asset, bone by bone, in the frame that shows its pose. Then
each finger bends as that of the body does.

A model of the body is a few degrees off, a finger then floats over the ball that it holds,
or goes through it. Where the ball is held, each finger bends a bit more, or less, to lie on
it.
"""

import logging
from dataclasses import dataclass

import numpy as np
from scipy import sparse
from scipy.spatial import cKDTree
from scipy.spatial.transform import Rotation

logger = logging.getLogger("actionmeshv2")

FEWEST = 3  # points of the skin of a bone, under which it is left out
FINGERS = 4  # at least, that leave from the same bone: a hand
JOLT, SPEED = 35.0, 8.0  # degrees that a hand may turn at once, and more in each frame
LEAST, KNOWN = 3, 0.1  # frames, and share of them, that tell the pose of a hand
# To close on another hand: from how much a finger is bent on it tells the axis, up to how much,
# in degrees from the wrist to its tip, and what is left to it at most to touch, in meters
FLAT, FIST, REACH = 20.0, 240.0, 0.012
TIGHT, PALM = 0.007, 0.03  # how well they have to, and from which gap on it is the same
HOLDS = 8.0  # frames that a hand turns as in the last one that tells its pose, twice at most
WRONG = 0.08  # farther off than this, in meters too, it is something else, as an arm
SAMPLES = 2500  # points on the skin of a hand
SKINNED = 3000  # of those that tell when it touches another one
WRIST = 0.07  # length of the forearm that takes the turn of the wrist, in meters too
MOST = 4000  # points of the asset around a hand
STEPS = 30  # to lay a hand on another
# What does not match, and how far to look for the hand, in meters for a person of 1.7 m
FAR, NEAR, AROUND = 0.025, 0.007, 0.09
TURN, SHIFT, GROW = np.radians(15), 0.05, 0.1  # how far off the body may be
START, TRIED = 0.02, 4  # other places to start from, a finger wide; how many are kept
BACK, KEPT = 8.0, 0.5  # frames; share of the fix of the asset frame that stays after it
# To close a finger: the largest turn of a joint that is tried, and a usual one, in degrees;
# the gap that matters and the one that is too large to close, in radii of the ball; share of
# a finger that may be in it; points of each bone that are looked at
LARGE, LOT, GAP, LOOSE, SKIN, FEW = 32, 12.0, 0.06, 0.3, 0.1, 40
# Fingertips past the outline of a ball: from where to where, in radii of it; pixels that
# they need, as a share of it; and their weight
BESIDE, PAST, TIPS, SHOWS = 1.02, 1.3, 0.0007, 0.3


@dataclass
class Hand:
    """The bones of a hand.

    Attributes:
        bones: (B,) their labels; the first one is that of the palm, and each comes after
            the one that it hangs on.
        parents: (B,) which of them it hangs on, -1 for the palm.
        weights: (V, B) how much each point of the skin of the body goes with them.
    """

    bones: np.ndarray
    parents: np.ndarray
    weights: np.ndarray

    @property
    def fingers(self) -> list[list[int]]:
        """The bones of each finger (which of ``bones``), from the palm on."""
        out = []
        for k in np.flatnonzero(self.parents == 0):
            finger = [int(k)]
            for j in range(k + 1, len(self.bones)):
                if self.parents[j] in finger:
                    finger.append(j)
            out.append(finger)
        return out


def find_hands(
    bones: np.ndarray, parents: np.ndarray, arms: np.ndarray, links: sparse.csr_matrix
) -> list[Hand]:
    """The hands of a body: where the bones of an arm branch into fingers.

    Args:
        bones: (V,) the bone that each point of the skin goes with the most.
        parents: (J,) the bone that each bone hangs on, itself or -1 for the first.
        arms: (V,) how much each point belongs to an arm.
        links: (V, V) ones where points are close along the skin.
    """
    counts = np.bincount(bones, minlength=len(parents))
    in_arm = np.bincount(bones, arms, minlength=len(parents)) > 0.5 * counts
    above = {}
    for k in np.flatnonzero((counts >= FEWEST) & in_arm):
        up = parents[k]
        while up >= 0 and counts[up] < FEWEST and parents[up] != up:
            up = parents[up]
        above[int(k)] = int(up)
    out = []
    for palm in above:
        # Fingers have several bones; others only help the skin to twist.
        single = [
            k for k, up in above.items() if up == palm and k not in above.values()
        ]
        if sum(up == palm for up in above.values()) - len(single) < FINGERS:
            continue
        labels, hung = [palm], [-1]
        for k in labels:  # grows
            for j, up in above.items():
                if up == k and j != k and j not in single:
                    labels.append(j)
                    hung.append(labels.index(k))
        own = np.where(np.isin(bones, single), palm, bones)
        ones = (own[:, None] == np.array(labels)).astype(float)
        smooth = links @ ones / np.asarray(links.sum(axis=1))
        out.append(Hand(np.array(labels), np.array(hung), (ones + smooth) / 2))
    return out


def steady_hands(
    skin: np.ndarray,
    hands: list[Hand],
    asset_frame: int,
    sure: np.ndarray | None = None,
) -> tuple[np.ndarray, int, int]:
    """(T, V, 3) the skin of a body, and how many hands were wrong in it: a model that sees
    one picture at a time may take a hand for the other side of it, or for that of someone
    else. A hand that turns away and back faster than hands do goes as in the frames
    around. Then how many it only guessed, whose fingers are posed as in these too.

    Args:
        sure: See ``BodyMotion``.
    """
    out, wrong, guessed = skin.copy(), 0, 0
    times = np.arange(len(skin))
    for hand in hands:
        turns = np.stack([_turn(skin[asset_frame], x, hand, 0) for x in skin])
        cosines = (np.einsum("aij,bij->ab", turns, turns) - 1) / 2
        apart = np.degrees(np.arccos(cosines.clip(-1, 1)))
        fine = apart <= JOLT + SPEED * np.abs(times[:, None] - times)
        told = times
        if sure is not None:
            told = np.flatnonzero(sure[:, hand.bones[0]])
            if len(told) < max(LEAST, KNOWN * len(times)):
                told = times
        good = _longest(told, fine, asset_frame)
        whole = hand.weights.sum(axis=1)
        own = whole > 0
        wrists = np.stack([_joints(x, hand)[0] for x in skin])
        for t in np.setdiff1d(times, good):
            k = np.searchsorted(good, t)
            a, b = good[max(k - 1, 0)], good[min(k, len(good) - 1)]
            part = (t - a) / (b - a) if b > a else 0.0
            turn = turns[b] @ turns[a].T
            some = Rotation.from_rotvec(part * Rotation.from_matrix(turn).as_rotvec())
            goal = (1 - part) * (skin[a, own] - wrists[a])
            goal += part * (skin[b, own] - wrists[b]) @ turn
            if t in told or not (fine[a, t] and fine[b, t]):
                wrong += 1
            else:
                guessed += 1
                # Far from what is sure, the palm turns as it guesses.
                far = min(abs(t - a), abs(t - b)) * (1 if b > a else 2)
                away = turns[t] @ (some.as_matrix() @ turns[a]).T
                away = Rotation.from_matrix(away).as_rotvec()
                share = np.clip(far / HOLDS - 1, 0, 1)
                some = Rotation.from_rotvec(share * away) * some
            goal = some.apply(goal) + wrists[t]
            out[t, own] += whole[own, None] * (goal - skin[t, own])
    return out, wrong, guessed


def _longest(told: np.ndarray, fine: np.ndarray, asset_frame: int) -> np.ndarray:
    """The most of some frames that go one after the other without a jump, by that of the
    asset if it is one of them.

    Args:
        fine: (T, T) booleans: whether a hand may go from a frame to another.
    """
    if asset_frame in told:
        # Away from it, to both sides.
        sides = [told[told >= asset_frame], told[told <= asset_frame][::-1]]
    else:
        sides = [told]
    good: set[int] = set()
    for frames in sides:
        lengths: dict[int, int] = {}
        before: dict[int, int] = {}
        for t in frames:
            known = [u for u in lengths if fine[u, t]]
            if known:
                before[t] = max(known, key=lambda u: (lengths[u], -abs(t - u)))
                lengths[t] = lengths[before[t]] + 1
            elif not lengths or asset_frame not in told:
                lengths[t] = 0
        t = max(lengths, key=lambda u: lengths[u])
        good.add(t)
        while t in before:
            t = before[t]
            good.add(t)
    return np.array(sorted(good))


def lay_hands(
    skin: np.ndarray,
    faces: np.ndarray,
    hands: list[Hand],
    solid: np.ndarray,
    asset_frame: int,
) -> tuple[np.ndarray, list[Hand]]:
    """(T, V, 3) the skin of a body, its hands laid on those of the asset in the frame
    that shows its pose, and posed as before in the others; and the hands that it has.

    Args:
        skin, faces: (T, V, 3) and (F, 3) the body, about in place.
        hands: See ``find_hands``.
        solid: (N, 3) points of the asset.
    """
    rest = skin[asset_frame]
    unit = np.ptp(solid[:, 1]) / 1.7
    out, laid = skin.copy(), []
    for hand in hands:
        fit = _fit(rest, faces, hand, solid, unit)
        if fit is None:
            continue
        laid.append(hand)
        for t, vertices in enumerate(skin):
            kept = max(1 - abs(t - asset_frame) / BACK, 0)
            out[t] += fit.change(rest, vertices, KEPT + (1 - KEPT) * kept)
    return out, laid


@dataclass
class _Fit:
    """How the hand of a body is laid on another one.

    Attributes:
        hand: Its bones.
        joints: (B, 3) where they turn, on the body as it was.
        turns, places, size: (B, 3, 3), (B, 3) how they are turned, where the joints are
            then, and how much larger the hand is.
    """

    hand: Hand
    joints: np.ndarray
    turns: np.ndarray
    places: np.ndarray
    size: float

    def change(self, rest: np.ndarray, skin: np.ndarray, kept: float) -> np.ndarray:
        """(V, 3) what to add to the skin of a frame.

        Args:
            rest, skin: (V, 3) the body in the frame of the asset, and there.
            kept: Share of the turns of the fingers that stays: with 1, they turn as much
                as those of the body from the frame of the asset on; with 0, they are
                posed as those of the body.
        """
        hand = self.hand
        joints = _joints(skin, hand)
        turned = np.stack([_turn(rest, skin, hand, k) for k in range(len(joints))])
        palm = turned[0]
        places = np.empty_like(joints)
        places[0] = joints[0] + palm @ (self.places[0] - self.joints[0])
        now = np.empty_like(turned)
        out = np.zeros_like(skin)
        for k, up in enumerate(hand.parents):
            fix = Rotation.from_matrix(self.turns[0].T @ self.turns[k])
            fix = Rotation.from_rotvec(kept * fix.as_rotvec()).as_matrix()
            # In the palm, which is laid on the other one.
            now[k] = palm @ self.turns[0] @ (palm.T @ turned[k]) @ fix
            if up >= 0:
                bone = self.turns[up].T @ (self.places[k] - self.places[up])
                places[k] = places[up] + now[up] @ bone
            some = np.flatnonzero(hand.weights[:, k])
            points = (skin[some] - joints[k]) @ turned[k]
            points = self.size * points @ now[k].T + places[k]
            out[some] += hand.weights[some, k, None] * (points - skin[some])
        return out


def _joints(skin: np.ndarray, hand: Hand) -> np.ndarray:
    """(B, 3) where each bone turns: in the middle of the skin that it shares with the one
    it hangs on; for the palm, of that it shares with the forearm."""
    out = []
    for k, up in enumerate(hand.parents):
        own = hand.weights[:, k]
        other = 1 - hand.weights.sum(axis=1) if up < 0 else hand.weights[:, up]
        shared = own * other * (own > 0)
        if shared.sum() <= 0:
            shared = own
        out.append(shared @ skin / shared.sum())
    return np.array(out)


def _turn(rest: np.ndarray, skin: np.ndarray, hand: Hand, k: int) -> np.ndarray:
    """How a bone turns from a frame to another."""
    some = np.flatnonzero(hand.weights[:, k] > 0.5)
    a, b = rest[some], skin[some]
    u, _, vt = np.linalg.svd((b - b.mean(axis=0)).T @ (a - a.mean(axis=0)))
    u[:, 2] *= np.linalg.det(u @ vt)
    return u @ vt


def _fit(
    rest: np.ndarray, faces: np.ndarray, hand: Hand, solid: np.ndarray, unit: float
) -> _Fit | None:
    """Lay a hand of the body on the points of the asset, from several places."""
    points, weights, _ = all_over(rest, faces, hand, SAMPLES)
    whole = hand.weights.sum(axis=1)
    rng = np.random.default_rng(0)

    others = cKDTree(rest[whole <= 0.5]).query(solid)[0]

    def beside(hand_points: np.ndarray, far: float) -> np.ndarray:
        away = cKDTree(hand_points).query(solid)[0]
        found = solid[(away < far * unit) & (away < others + START * unit)]
        if len(found) > MOST:  # more would only take longer
            found = found[rng.permutation(len(found))[:MOST]]
        return found

    target = beside(points, AROUND)
    if len(target) < 50:
        logger.warning("A hand of the asset is not found, its fingers are left")
        return None
    joints = _joints(rest, hand)
    # From one or two fingers beside, longer or shorter: the whole hand first, then all
    # the bones from the best places.
    knuckles = np.array([joints[f[0]] for f in hand.fingers])
    across = np.linalg.svd(knuckles - knuckles.mean(axis=0))[2][0]
    along = knuckles.mean(axis=0) - joints[0]
    along /= np.linalg.norm(along)
    starts = [
        (i * across + j * along) * START * unit
        for i in range(-3, 4)
        for j in range(-3, 4)
    ]
    some = slice(None, None, 8)
    fits = [
        _descend(points[some], weights[some], joints, hand, target, unit, x, True)
        for x in starts
    ]
    fits.sort(key=lambda x: x[0])
    best = []
    for _, turns, places, size in fits:
        # Not twice the same.
        shift = places[0] - joints[0]
        if all(np.linalg.norm(shift - x) > START * unit / 2 for x in best):
            best.append(shift)
        if len(best) == TRIED:
            break
    # The target of all: what is around each of them.
    around = np.concatenate([points + x for x in best])
    target = beside(around, FAR)
    fits = [_descend(points, weights, joints, hand, target, unit, x) for x in best]
    cost, turns, places, size = min(fits, key=lambda x: x[0])
    before = np.median(cKDTree(points).query(target)[0])
    if before > WRONG * unit:
        logger.warning(
            f"What is next to a hand of the body is {1000 * before / unit:.0f} mm away: "
            "not a hand of the asset, its fingers are left"
        )
        return None
    moved = _posed(points, weights, joints, turns, places, size)
    after = np.median(cKDTree(moved).query(target)[0])
    logger.info(
        f"A hand of the body lies {1000 * after / unit:.0f} mm from that of the asset, "
        f"{1000 * before / unit:.0f} mm before (for a person of 1.7 m)"
    )
    return _Fit(hand, joints, turns, places, size)


def _posed(
    points: np.ndarray,
    weights: np.ndarray,
    joints: np.ndarray,
    turns: np.ndarray,
    places: np.ndarray,
    size: float,
) -> np.ndarray:
    """(N, 3) points that go with bones, by (N, B) weights."""
    each = np.einsum("bij,nbj->nbi", turns, points[:, None] - joints)
    return np.einsum("nb,nbi->ni", weights, size * each + places)


def _descend(
    points: np.ndarray,
    weights: np.ndarray,
    joints: np.ndarray,
    hand: Hand,
    target: np.ndarray,
    unit: float,
    start: np.ndarray,
    whole: bool = False,
) -> tuple[float, np.ndarray, np.ndarray, float]:
    """Gauss-Newton on the turns of all bones (or of the whole hand), the place of the
    palm and its size: how far off it stays, and these."""
    count = len(joints)
    # Which bones each one takes with it.
    under = np.eye(count)
    for k in range(count - 1, 0, -1):
        under[hand.parents[k]] += under[k]
    under = np.minimum(under, 1)
    carried = weights @ under.T  # (N, B) how much each bone takes each point
    turns, places, size = np.tile(np.eye(3), (count, 1, 1)), joints + start, 1.0
    tree = cKDTree(target)
    cost = np.inf
    for step in range(STEPS // 2 if whole else STEPS):
        soft = unit * max(FAR * 0.85**step, NEAR)
        moved = _posed(points, weights, joints, turns, places, size)
        to = tree.query(moved)[1]
        of = cKDTree(moved).query(target)[1]
        index = np.concatenate([np.arange(len(points)), of])
        gaps = np.concatenate([target[to] - moved, target - moved[of]])
        share = np.r_[np.ones(len(points)) / len(points), np.ones(len(of)) / len(of)]
        square = (gaps**2).sum(axis=1)
        lost = share @ (square / (square + soft**2))
        trust = share * (soft**2 / (square + soft**2)) ** 2 / soft**2
        # Turns of all bones, then the place of the palm, and the size.
        slopes = np.zeros((len(index), 3, 3 * count + 4))
        here = moved[index]
        arms = here[:, None] - places  # (M, B, 3)
        for i, (j, k) in enumerate(((1, 2), (2, 0), (0, 1))):
            # The cross product of an axis with the arm.
            slopes[:, j, i : 3 * count : 3] = -arms[..., k] * carried[index]
            slopes[:, k, i : 3 * count : 3] = arms[..., j] * carried[index]
        slopes[:, :, 3 * count : 3 * count + 3] = np.eye(3)
        slopes[:, :, -1] = here - places[0]
        flat = slopes.reshape(-1, slopes.shape[2])
        square_ = flat.T @ (flat * np.repeat(trust, 3)[:, None])
        right = flat.T @ (gaps * trust[:, None]).ravel()
        # Rather as it was.
        stiff = np.zeros(3 * count + 4)
        off = np.zeros(3 * count + 4)
        for k, up in enumerate(hand.parents):
            local = turns[k] if up < 0 else turns[k] @ turns[up].T
            off[3 * k : 3 * k + 3] = Rotation.from_matrix(local).as_rotvec()
        off[-4:] = [*(places[0] - joints[0]), np.log(size)]
        stiff[: 3 * count] = 1 / TURN**2
        stiff[-4:-1], stiff[-1] = 1 / (SHIFT * unit) ** 2, 1 / GROW**2
        weak = 0.02
        cost = lost + weak * float(stiff @ off**2) / 2
        if whole or step < STEPS // 4:
            stiff[3 : 3 * count] *= 1e4  # the whole hand first
        square_ += weak * np.diag(stiff)
        change = np.linalg.solve(square_, right - weak * stiff * off)
        spins = under.T @ change[: 3 * count].reshape(-1, 3)
        length = np.linalg.norm(spins, axis=1).max()
        spins *= min(1, 0.3 / max(length, 1e-9))
        turns = Rotation.from_rotvec(spins).as_matrix() @ turns
        size *= np.exp(np.clip(change[-1], -0.05, 0.05))
        root = places[0] + change[-4:-1]
        places = places.copy()
        places[0] = root
        for k, up in enumerate(hand.parents[1:], 1):
            places[k] = places[up] + size * turns[up] @ (joints[k] - joints[up])
    return cost, turns, places, size


@dataclass
class Fingers:
    """The fingers of an arm of the asset.

    Attributes:
        rest: (N, 3) the points of the arm, in the frame of the asset.
        palm: (N,) booleans: which are on the palm.
        wrist: (3,) where the palm turns, in the frame of the asset.
        whole: (N,) how much they go with the hand: from one, on it, to zero on the
            forearm, a few centimeters from the wrist.
        bones: For each finger, for each of its bones from the palm on, (N,) booleans:
            which are on it, and (3,) where it turns, in the frame of the asset.
        skin, out, tied: (M, 3), (M, 3) and (M, B) points all over the skin of the hand, the
            way out of it there, and how much they go with the palm, then with the bones of
            each finger, all in the frame of the asset.
    """

    rest: np.ndarray
    palm: np.ndarray
    wrist: np.ndarray
    whole: np.ndarray
    bones: list[list[tuple[np.ndarray, np.ndarray]]]
    skin: np.ndarray
    out: np.ndarray
    tied: np.ndarray


def find_fingers(
    hands: list[Hand],
    skin: np.ndarray,
    faces: np.ndarray,
    nearest: np.ndarray,
    rest: np.ndarray,
) -> Fingers | None:
    """The fingers of the arm of an asset, from the skin next to its points.

    Args:
        hands: Those of the body that the asset has.
        skin, faces: (V, 3) and (F, 3) the body in the frame of the asset, hands laid on it.
        nearest: (N,) the point of the skin next to each point.
        rest: (N, 3) the points.
    """
    for hand in hands:
        weights = hand.weights[nearest]
        labels = np.where(weights.sum(axis=1) > 0.5, weights.argmax(axis=1), -1)
        if (labels == 0).sum() < FEWEST:
            continue
        joints = _joints(skin, hand)
        bones = [[(labels == k, joints[k]) for k in finger] for finger in hand.fingers]
        unit = np.ptp(skin[:, 1]) / 1.7
        whole = 1 - np.linalg.norm(rest - joints[0], axis=1) / (WRIST * unit)
        whole = np.where(labels >= 0, 1, whole.clip(0, 1))
        points, weights, out = all_over(skin, faces, hand, SKINNED)
        order = [0, *(k for finger in hand.fingers for k in finger)]
        return Fingers(
            rest, labels == 0, joints[0], whole, bones, points, out, weights[:, order]
        )
    return None


def skin_of(points: np.ndarray, fingers: Fingers) -> tuple[np.ndarray, np.ndarray]:
    """(M, 3) and (M, 3) the skin of a hand and the way out of it, from the (N, 3) points of
    the arm in a frame, which may be of another size."""
    a, b = fingers.rest[fingers.palm], points[fingers.palm]
    size = np.sqrt(b.var(axis=0).sum() / a.var(axis=0).sum())
    places, ways = np.zeros((2, *fingers.skin.shape))
    column = 0
    for finger in [[(fingers.palm, None)], *fingers.bones]:
        own = fingers.palm
        for found, _ in finger:
            # A bone without points goes as the one before.
            own = found if found.sum() >= FEWEST else own
            turn, _ = _carried(points, fingers, own)
            share = fingers.tied[:, column, None]
            away = fingers.skin - fingers.rest[own].mean(axis=0)
            places += share * (size * away @ turn.T + points[own].mean(axis=0))
            ways += share * (fingers.out @ turn.T)
            column += 1
    return places, ways / np.linalg.norm(ways, axis=1, keepdims=True)


def all_over(
    skin: np.ndarray,
    faces: np.ndarray,
    hand: Hand,
    count: int,
    rest: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Points all over the skin of a hand, as the vertices may be far apart: (N, 3) where,
    (N, B) how much each goes with its bones, and (N, 3) the way out.

    Args:
        skin, faces: (V, 3) and (F, 3) the body.
        rest: (V, 3) the body in the pose that tells which points, by default the same: they
            are then the same ones in all poses.
    """
    rest = skin if rest is None else rest
    whole = hand.weights.sum(axis=1)
    corners = faces[whole[faces].min(axis=1) > 0.5]
    areas = np.linalg.norm(_ways(rest, corners), axis=1)
    rng = np.random.default_rng(0)
    chosen = corners[rng.choice(len(corners), count, p=areas / areas.sum())]
    parts = rng.dirichlet(np.ones(3), count)
    points = np.einsum("nc,nci->ni", parts, skin[chosen])
    weights = np.einsum("nc,ncb->nb", parts, hand.weights[chosen])
    weights /= weights.sum(axis=1, keepdims=True)
    # Triangles may be all turned inside out.
    a, b, c = (skin[faces[:, i]] - skin.mean(axis=0) for i in range(3))
    ways = np.sign((a * np.cross(b, c)).sum()) * _ways(skin, chosen)
    ways /= np.maximum(np.linalg.norm(ways, axis=1, keepdims=True), 1e-12)
    return points, weights, ways


def _ways(skin: np.ndarray, corners: np.ndarray) -> np.ndarray:
    a, b, c = (skin[corners[:, i]] for i in range(3))
    return np.cross(b - a, c - a)


@dataclass
class Tips:
    """Fingertips that a picture shows past the outline of a ball.

    Attributes:
        aside: (3,) where they are from its middle, across the view.
        far: How far, in radii of it.
    """

    aside: np.ndarray
    far: float


def find_tips(
    mask: np.ndarray, center: np.ndarray, radius: float, arm: np.ndarray
) -> tuple[np.ndarray, float] | None:
    """The fingertips that show on the side of a ball away from the arm: (2,) the way to
    them in the picture, and how far they go, in radii of the ball.

    Args:
        mask: (H, W) booleans: the pixels of the person.
        center, radius: The ball, in pixels.
        arm: (2,) a pixel of the arm.
    """
    rows, columns = np.nonzero(mask)
    away = (np.column_stack([columns, rows]) + 0.5 - center) / radius
    far = np.linalg.norm(away, axis=1)
    to_arm = (arm - center) / max(np.linalg.norm(arm - center), 1e-9)
    # Not along the outline of the ball, that both masks may miss.
    tips = (far > BESIDE) & (far < PAST) & (away @ to_arm < -0.2 * far)
    if tips.sum() < TIPS * np.pi * radius**2:
        return None
    aside = (away[tips] / far[tips, None]).mean(axis=0)
    return aside / np.linalg.norm(aside), float(np.quantile(far[tips], 0.8))


def close(
    points: np.ndarray,
    fingers: Fingers,
    center: np.ndarray,
    radius: float,
    tips: Tips | None = None,
) -> tuple[np.ndarray, float]:
    """How much to bend each finger for it to lie on a ball, (F, 3) the turn of each of its
    joints in the frame of the asset, and what is left: how badly the hand holds the ball.

    Args:
        points: (N, 3) those of the arm in a frame.
        center, radius: The ball.
        tips: Those of the fingertips that the picture shows. All may reach there.
    """
    tried = np.arange(-LARGE, LARGE + 1, LARGE / 8)
    palm, _ = _carried(points, fingers, fingers.palm)
    out = np.zeros((len(fingers.bones), 3))
    # The palm may be off the ball, not in it.
    away = np.linalg.norm(points[fingers.palm] - center, axis=1)
    left = min(np.quantile(away, SKIN) / radius - 1, 0) ** 2 / GAP**2
    for f, finger in enumerate(fingers.bones):
        bones = _placed(points, fingers, finger)
        axis = _hinge(points, bones, center)
        angles = tried if axis is not None else np.zeros(1)
        spin = np.zeros(3) if axis is None else axis
        costs = (angles / LOT) ** 2
        few = [points[own][:: max(own.sum() // FEW, 1)] for own, _ in bones]
        for i, angle in enumerate(np.radians(angles)):
            for k, (_, turn, move) in enumerate(_bent(bones, angle * spin)):
                away = np.linalg.norm(few[k] @ turn.T + move - center, axis=1)
                gap = np.quantile(away, SKIN) / radius - 1
                if k < len(bones) - 2 and gap > 0:
                    continue  # only its end needs to touch
                costs[i] += (min(gap, LOOSE) / GAP) ** 2
                if tips is not None and k == len(bones) - 1:
                    ends = few[k] @ turn.T + move - center
                    short = tips.far - np.quantile(ends @ tips.aside, 0.9) / radius
                    costs[i] += SHOWS * (np.clip(short, 0, LOOSE) / GAP) ** 2
        out[f] = np.radians(angles[costs.argmin()]) * spin @ palm
        left += costs.min() / len(fingers.bones)
    return out, left


def wrap(
    points: np.ndarray,
    fingers: Fingers,
    skin: np.ndarray,
    out: np.ndarray,
    unit: float,
) -> tuple[np.ndarray, np.ndarray, float]:
    """How much more to bend the fingers for them to lie on another hand: (F,) the angle at
    each joint, not a number for those that do not reach it, and (F, 3) the axis, as
    ``close``, zero for the thumb, which may be up; and how much they are bent already, in
    degrees from the wrist to the tip.

    Args:
        points: (N, 3) those of the arm in a frame.
        skin, out: (M, 3) and (M, 3) points all over the skin of the other hand, and the way
            out there.
        unit: A meter, for a person of 1.7 m.
    """
    palm, _ = _carried(points, fingers, fingers.palm)
    placed = _all_but_thumb(points, fingers)
    angles, axes = np.full(len(fingers.bones), np.nan), np.zeros(
        (len(fingers.bones), 3)
    )
    if not placed:
        return angles, axes, 0.0
    ways, bent = {}, {}
    for f, bones in placed.items():
        ways[f], bent[f] = _curl(wrist(points, fingers), points, bones)
    usual = sum(ways.values())
    tree = cKDTree(skin)
    tried = np.arange(0, LARGE + 1, LARGE / 16)
    for f, bones in placed.items():
        axis = ways[f] if bent[f] > FLAT else usual
        axis = axis / max(np.linalg.norm(axis), 1e-12)
        axes[f] = axis @ palm
        few = [points[own][:: max(own.sum() // FEW, 1)] for own, _ in bones]
        costs = (tried / LOT) ** 2
        costs[(bent[f] + len(bones) * tried > FIST) & (tried > 0)] = np.inf
        left = np.empty(len(tried))
        for i, angle in enumerate(np.radians(tried)):
            gaps = []
            for own, (_, turn, move) in zip(
                few, _bent(bones, angle * axis), strict=True
            ):
                places = own @ turn.T + move
                near = tree.query(places)[1]
                away = ((places - skin[near]) * out[near]).sum(axis=1)
                gaps.append(np.quantile(away, SKIN) / unit)
            left[i] = min(gaps[-2:])
            for k, gap in enumerate(gaps):
                if k >= len(gaps) - 2 or gap < 0:  # only its end needs to touch
                    costs[i] += (np.clip(gap, -PALM, PALM) / TIGHT) ** 2
        best = costs.argmin()
        if left[best] < REACH:
            angles[f] = np.radians(tried[best])
    return angles, axes, float(np.median(list(bent.values())))


def bent(points: np.ndarray, fingers: Fingers) -> float:
    """How much the fingers of a hand are bent, but the thumb, in degrees from the wrist to
    the tip.

    Args:
        points: (N, 3) those of the arm in a frame.
    """
    placed = _all_but_thumb(points, fingers)
    start = wrist(points, fingers)
    told = [_curl(start, points, bones)[1] for bones in placed.values()]
    return float(np.median(told)) if told else 0.0


def _all_but_thumb(
    points: np.ndarray, fingers: Fingers
) -> dict[int, list[tuple[np.ndarray, np.ndarray]]]:
    """The bones of these fingers, as ``_placed``."""
    # The thumb is the one that starts next to the wrist.
    knuckles = np.array([finger[0][1] for finger in fingers.bones])
    thumb = np.linalg.norm(knuckles - fingers.wrist, axis=1).argmin()
    placed = {}
    for f, finger in enumerate(fingers.bones):
        bones = _placed(points, fingers, finger)
        if len(bones) > 1 and f != thumb:
            placed[f] = bones
    return placed


def _curl(
    start: np.ndarray, points: np.ndarray, bones: list[tuple[np.ndarray, np.ndarray]]
) -> tuple[np.ndarray, float]:
    """(3,) the axis about which a finger is bent, longer if it is more, and by how many
    degrees, from the wrist (``start``) to the tip."""
    places = [start, *(joint for _, joint in bones), points[bones[-1][0]].mean(axis=0)]
    parts = np.diff(places, axis=0)
    parts /= np.linalg.norm(parts, axis=1, keepdims=True)
    turns = np.cross(parts[:-1], parts[1:])
    sizes = np.linalg.norm(turns, axis=1)
    turns *= np.arctan2(sizes, (parts[:-1] * parts[1:]).sum(axis=1))[:, None]
    turns /= np.maximum(sizes, 1e-12)[:, None]
    axis = turns.sum(axis=0)
    return axis, float(np.degrees(np.linalg.norm(axis)))


def wrist(points: np.ndarray, fingers: Fingers) -> np.ndarray:
    """(3,) where the wrist is, from the (N, 3) points of the arm in a frame."""
    turn, move = _carried(points, fingers, fingers.palm)
    return turn @ fingers.wrist + move


def pose(
    points: np.ndarray, fingers: Fingers
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """(3,) the wrist, (4, 3) where each finger but the thumb starts, (4, 3) where it ends, and
    (3, 3) how the palm turns from the frame of the asset, from the (N, 3) points of the arm.
    """
    placed = list(_all_but_thumb(points, fingers).values())
    turn, _ = _carried(points, fingers, fingers.palm)
    starts = np.array([bones[0][1] for bones in placed])
    ends = np.array([points[bones[-1][0]].mean(axis=0) for bones in placed])
    return wrist(points, fingers), starts, ends, _orthonormal(turn)


def _orthonormal(turn: np.ndarray) -> np.ndarray:
    """A turn without its size."""
    return turn / np.cbrt(np.linalg.det(turn))


def bend(
    points: np.ndarray, fingers: Fingers, turns: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    """(N, 3) the points of an arm, its fingers bent by the (F, 3) turns of ``close``, and
    (N, 3, 3) how they turn."""
    palm, _ = _carried(points, fingers, fingers.palm)
    out, turned = points.copy(), np.tile(np.eye(3), (len(points), 1, 1))
    for finger, spin in zip(fingers.bones, turns, strict=True):
        bones = _placed(points, fingers, finger)
        for own, turn, move in _bent(bones, palm @ spin):
            out[own] = points[own] @ turn.T + move
            turned[own] = turn
    return out, turned


def bone_turns(
    points: np.ndarray, fingers: Fingers
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """(T, B, 3, 3) how the palm turns from the frame of the asset, then how each bone of each
    finger does from the one before, (T, 3) the wrist, and (T,) the size of the hand.

    Args:
        points: (T, N, 3) those of the arm.
    """
    count = 1 + sum(len(finger) for finger in fingers.bones)
    turns = np.tile(np.eye(3), (len(points), count, 1, 1))
    wrists, sizes = np.empty((len(points), 3)), np.empty(len(points))
    rest = fingers.rest[fingers.palm]
    for t, now in enumerate(points):
        palm, move = _carried(now, fingers, fingers.palm)
        turns[t, 0], wrists[t] = palm, palm @ fingers.wrist + move
        spread = now[fingers.palm].var(axis=0).sum() / rest.var(axis=0).sum()
        sizes[t] = np.sqrt(spread)
        column = 1
        for finger in fingers.bones:
            before = palm
            for own, _ in finger:
                if own.sum() >= FEWEST:
                    turn, _ = _carried(now, fingers, own)
                    turns[t, column] = before.T @ turn
                    before = turn
                column += 1
    return turns, wrists, sizes


def posed_as(
    points: np.ndarray,
    fingers: Fingers,
    turns: np.ndarray,
    moves: np.ndarray,
    much: float = 1.0,
) -> tuple[np.ndarray, np.ndarray]:
    """(N, 3) the points of an arm, its fingers in some pose, and (N, 3, 3) how they turn. The
    palm stays.

    Args:
        points: (N, 3) those of the arm in a frame.
        turns, moves: (B, 3, 3) and (B, 3) how each bone turns from the frame of the asset,
            and where it is then, both as seen from the palm, from the wrist.
        much: The part of the way there, from 0 to 1.
    """
    now, wrists, sizes = bone_turns(points[None], fingers)
    palm, start, size = now[0, 0], wrists[0], sizes[0]
    # How each bone goes there. One without points goes as the one before.
    ways, starts, ends = [np.eye(3)], [start], [start]
    column = 1
    for finger in fingers.bones:
        before = 0
        for own, _ in finger:
            if own.sum() >= FEWEST:
                turn, _ = _carried(points, fingers, own)
                middle = size * (fingers.rest[own].mean(axis=0) - fingers.wrist)
                middle = turns[column] @ middle + size * moves[column]
                ways.append(palm @ turns[column] @ turn.T)
                starts.append(points[own].mean(axis=0))
                ends.append(palm @ middle + start)
                before = column
            else:
                ways.append(ways[before])
                starts.append(starts[before])
                ends.append(ends[before])
            column += 1
    away, near = cKDTree(fingers.skin).query(fingers.rest, k=4)
    close = 1 / np.maximum(away, 1e-9)
    share = (fingers.tied[near] * close[..., None]).sum(axis=1)
    share /= share.sum(axis=1, keepdims=True)
    share *= fingers.whole[:, None]
    share[:, 0] += 1 - fingers.whole
    way = np.array(ways)
    offsets = np.array(ends) - np.einsum("bij,bj->bi", way, np.array(starts))
    turned = np.einsum("nb,bij->nij", share, way)
    out = np.einsum("nij,nj->ni", turned, points) + share @ offsets
    out = points + much * (out - points)
    turned = np.eye(3) + much * (turned - np.eye(3))
    u, _, vt = np.linalg.svd(turned)
    return out, u @ vt


def _carried(
    points: np.ndarray, fingers: Fingers, own: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    """How a bone moves from the frame of the asset."""
    a, b = fingers.rest[own], points[own]
    u, _, vt = np.linalg.svd((b - b.mean(axis=0)).T @ (a - a.mean(axis=0)))
    u[:, 2] *= np.linalg.det(u @ vt)
    turn = u @ vt
    return turn, b.mean(axis=0) - turn @ a.mean(axis=0)


def _placed(
    points: np.ndarray, fingers: Fingers, finger: list[tuple[np.ndarray, np.ndarray]]
) -> list[tuple[np.ndarray, np.ndarray]]:
    """The bones of a finger that have points, and where they turn in a frame: the bone
    before takes the joint with it."""
    out, before = [], fingers.palm
    for own, joint in finger:
        if own.sum() < FEWEST:
            continue
        turn, move = _carried(points, fingers, before)
        out.append((own, turn @ joint + move))
        before = own
    return out


def _hinge(
    points: np.ndarray,
    bones: list[tuple[np.ndarray, np.ndarray]],
    center: np.ndarray,
) -> np.ndarray | None:
    """The axis about which a finger bends towards a ball."""
    if not bones:
        return None
    start = bones[0][1]
    along = points[bones[-1][0]].mean(axis=0) - start
    to = center - start
    axis = np.cross(along, to)
    size = np.linalg.norm(axis)
    if size < 0.3 * np.linalg.norm(along) * np.linalg.norm(to):
        return None
    return axis / size


def _bent(bones: list[tuple[np.ndarray, np.ndarray]], spin: np.ndarray):
    """For each bone of a finger, its points, and the turn and the move that take them
    when each joint turns by ``spin``."""
    turn, move = np.eye(3), np.zeros(3)
    each = Rotation.from_rotvec(spin).as_matrix()
    for own, joint in bones:
        # About a joint that the bones before have moved.
        place = turn @ joint + move
        turn = each @ turn
        move = place - turn @ joint
        yield own, turn, move
