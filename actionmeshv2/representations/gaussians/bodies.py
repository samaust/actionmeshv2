"""The arms of a character, as a model of the human body sees them in the video.

What an object hides, ActionMeshV2 makes up: it is given the character without the object,
so a forearm behind a ball ends at the ball, and folds towards the chest. The pictures do
not tell it either once the object is masked. A model that knows bodies does: from the whole
picture, with the fingers that show around the ball, it gives the pose of the arm (SAM 3D
Body, say, whose body has bones and a skin).

Its body in the frame of the asset is posed as the asset. Each Gaussian of an arm is tied to
the skin next to it there, and goes with it: the arms get a rig, fingers included, and
nothing else has to be rigged. The rest of the character keeps the motion of ActionMeshV2,
and tells where the shoulders are.
"""

import logging
from dataclasses import dataclass, replace
from typing import TYPE_CHECKING

import numpy as np
import torch
from actionmeshv2.representations.gaussians.cameras import Cameras, towards
from actionmeshv2.representations.gaussians.gaussians import (
    _quaternion_multiply,
    Gaussians,
)
from actionmeshv2.representations.gaussians.hands import (
    bend,
    close,
    find_fingers,
    find_hands,
    find_tips,
    Fingers,
    GAP,
    Hand,
    lay_hands,
    steady_hands,
    Tips,
    wrist,
)
from actionmeshv2.representations.gaussians.matching import Camera
from actionmeshv2.representations.gaussians.mirrored import (
    carried,
    new_arms,
    past_elbow,
    with_arm,
)
from actionmeshv2.representations.gaussians.swapping import middle_of, swap_hands
from actionmeshv2.representations.gaussians.steady import (
    SHORTEST,
    steadied,
    strengths,
)
from scipy import sparse
from scipy.ndimage import gaussian_filter1d, median_filter
from scipy.sparse.csgraph import connected_components
from scipy.spatial import cKDTree
from scipy.spatial.transform import Rotation

if TYPE_CHECKING:
    from actionmeshv2.representations.gaussians.painted import PaintedHand

logger = logging.getLogger("actionmeshv2")

NEAREST = 4  # points of the skin that a Gaussian is tied to
RINGS = 2  # of neighbors around a point of the skin, which tell how it turns
STEPS = 30  # to place the body on the asset
STILL = 0.05  # share of an arm in a point, under which it belongs to the trunk
SOME, AROUND = 24, 32  # frames, and neighbors, that tell clothes from an arm
LIMB = 2000  # Gaussians that tell how much an arm without a hand goes with the body
CLOSE = 0.01  # heights from the skin of a hand that is laid on the asset
APART = 0.04  # heights between an arm and the trunk that tell with which a point goes
TOLD = 40  # points of the end of an arm that tell how it moves
HAND = 0.75  # of the length of an arm, from where on it is the hand
# Share of an object that a hand behind it may seem to hide; share of this hand that may be
# in it, as fingers are soft
COVERED, TOUCH = 0.12, 0.2
# To lay the forearm of a new hand in line with that of the asset: the fewest slices that tell
# the middle of each, and the sides that they have. Of the length of a forearm: how wide a slice
# is, and how much of the forearm of the asset tells its way. How far to the wrist the new one
# has turned; how far off, in degrees, it may stay, as this is not told better
SLICES, SIDES, WIDTH, BESIDE, TURNED, ALIKE = 3, 12, 0.04, 0.25, 0.6, 10.0
# To reach an object: weight of the move (rather a small one), frames that it takes, and to
# come back, and how much longer an arm may get
RATHER, FADE, LONGER = 0.05, 5.0, 1.15
# Of the lengths of the upper arm and the forearm: how near to the shoulder the elbow lets
# the hand get, and how far
LEAST, STRAIGHT = 0.35, 0.99
# Of the length of a forearm: how much of it bends with the wrist; the share of an arm from
# which all of it goes to its new hand; the fewest points that tell; and up to how far from
# the seam the skin of the new part goes with that of the old one, where the elbow folds it
BENDING, FOLLOWS, FEWEST, SEAM = 0.12, 0.35, 60, 0.25
GRIP = 1.0  # weight of the move of a hand, against how badly it holds the object
# Gaussians of a hand at least; where its palm is, from its middle (0) to its end (1)
FEW, PALM = 20, 0.9
SOLID = 0.5  # opacity of the Gaussians that show where the asset is


@dataclass
class BodyMotion:
    """What a model of the body tells of a person in each picture.

    Attributes:
        vertices: (T, V, 3) its skin, in the frame of the camera of each picture (x to the
            right, y down, z away), in any unit.
        faces: (F, 3) its triangles.
        arms: (V,) how much each point belongs to an arm, from 0 (trunk, head, legs) to 1.
        focals: (T,) the focal length that it assumed for each picture, in pixels.
        center: (2,) pixel that this camera looks at.
        bones: (V,) the bone that each point goes with the most, for the fingers. None: they
            go with the skin that is next to them, maybe that of another finger.
        parents: (J,) the bone that each bone hangs on, itself or -1 for the first.
        sure: (T, J) booleans: the bones of the hands that it looked at closely in each picture.
            In the others, it only guesses their pose. None: all are as good.
    """

    vertices: np.ndarray
    faces: np.ndarray
    arms: np.ndarray
    focals: np.ndarray
    center: np.ndarray
    bones: np.ndarray | None = None
    parents: np.ndarray | None = None
    sure: np.ndarray | None = None


@dataclass
class Arm:
    """The Gaussians of an arm.

    Attributes:
        index, share: (N,) which ones, and how much they belong to it, up to 1.
        hand: (N,) booleans: those of the hand.
        fingers: Its fingers, if the bones of the body are known.
        longer: How many times longer it may get, to reach something.
        hidden: Whether its hand is a new one that no picture shows.
        bare: (T,) the masks of its hand, where its color tells it.
        lower: (N,) how much they go with the forearm, from 0 to 1, if the elbow is known.
        new: (N,) booleans: which are those of a new hand.
    """

    index: np.ndarray
    share: np.ndarray
    hand: np.ndarray
    fingers: Fingers | None = None
    longer: float = LONGER
    hidden: bool = False
    bare: list[np.ndarray | None] | None = None
    lower: np.ndarray | None = None
    new: np.ndarray | None = None


def load_body(path: str, frames: np.ndarray) -> BodyMotion:
    """An NPZ file with the fields of ``BodyMotion``, at some of its frames."""
    data = np.load(path)
    count = len(data["vertices"])
    if frames.max() >= count:
        raise ValueError(f"{path} has {count} frames, frame {frames.max()} is needed")
    return BodyMotion(
        data["vertices"][frames].astype(float),
        data["faces"],
        data["arms"].astype(float),
        np.broadcast_to(data["focals"], count)[frames].astype(float),
        data["center"].astype(float),
        data["bones"].astype(int) if "bones" in data else None,
        data["parents"].astype(int) if "parents" in data else None,
        data["sure"][frames].astype(bool) if "sure" in data else None,
    )


def posed_surely(body: BodyMotion, asset_frame: int = 0) -> BodyMotion:
    """The same body, its hands posed as in the frames around where it only guesses them."""
    if body.sure is None or body.bones is None or body.parents is None:
        return body
    links = _neighbors(body.faces, body.vertices.shape[1])
    hands = find_hands(body.bones, body.parents, body.arms, links)
    skin, wrong, guessed = steady_hands(body.vertices, hands, asset_frame, body.sure)
    logger.info(
        f"Hands that the body only guesses: {guessed}, and {wrong} turned away and back: "
        "posed as in the frames around"
    )
    return replace(body, vertices=skin, sure=None)


def follow_arms(
    frames: list[Gaussians],
    positions: np.ndarray,
    rotations: np.ndarray,
    body: BodyMotion,
    cameras: Cameras,
    asset_frame: int = 0,
    painted: "list[PaintedHand] | None" = None,
    mask: np.ndarray | None = None,
) -> tuple[list[Gaussians], np.ndarray, np.ndarray, list[Arm]]:
    """The same Gaussians, their arms moved as those of a body, the nodes with them, and
    which Gaussians these arms are.

    Args:
        frames: (T,) the same Gaussians at every frame.
        positions, rotations: (T, K, 3) and (T, K, 3, 3) the nodes that moved them.
        body: That of the same person, over the same frames.
        cameras: That of each picture.
        asset_frame: The frame that shows the pose of the asset, which is left as it is.
        painted: Hands of the body that take the place of those of the asset. There may be
            more Gaussians then: the new ones are the last.
        mask: (H, W) booleans, where the picture of the asset shows this person: for an arm
            that it does not show, and that the asset has elsewhere, to be made anew.
    """
    body = posed_surely(body, asset_frame)
    posed = frames[asset_frame]
    centers = posed.positions.double().cpu().numpy()
    solid = centers[(posed.opacities > SOLID).cpu().numpy()]
    skin = _in_scene(body, cameras)
    skin = _on_asset(skin, solid, body.arms, cameras, asset_frame)
    links = _neighbors(body.faces, skin.shape[1])
    limbs = limbs_of(body, links)

    # The trunk goes as the nodes tell: the body is only as good as its place there.
    ties = _Ties(skin[asset_frame], body.arms, positions[asset_frame])
    trunk = ties.arms < STILL
    if trunk.sum() < 3:
        raise ValueError("no node of the asset is on the trunk of the body")
    moved, _ = ties.moved(skin, _turns(skin, asset_frame, links))
    near = _near_arms(skin[asset_frame], body.arms, positions[asset_frame][trunk])
    for t in range(len(skin)):
        turn, move = _rigid(moved[t, trunk], positions[t, trunk], near)
        skin[t] = skin[t] @ turn.T + move
    hands: list[Hand] = []
    made = np.zeros(0, bool)  # the Gaussians of new hands
    fresh: list[Hand] = []
    hidden: list[np.ndarray] = []  # arms whose hand the asset does not have, or is new
    if body.bones is not None and body.parents is not None:
        hands = find_hands(body.bones, body.parents, body.arms, links)
        skin, wrong, _ = steady_hands(skin, hands, asset_frame)
        if wrong:
            logger.info(f"Hands of the body turned away and back: {wrong} left out")
    skin = _steady_limbs(skin, body.arms, limbs, cameras)
    copied = np.zeros(0, int)  # the Gaussians of a new arm
    if hands and mask is not None:
        arm = new_arms(
            posed,
            skin[asset_frame],
            body.faces,
            body.arms,
            links,
            limbs,
            hands,
            lambda x: cameras.project(x, np.full(len(x), asset_frame)),
            mask,
        )
        if arm is not None:
            copied = arm.index
            posed = with_arm(posed, arm)
            frames, positions, rotations = carried(
                arm, posed, frames, positions, rotations, trunk, asset_frame
            )
            solid = posed.positions[posed.opacities > SOLID].double().cpu().numpy()
    if body.bones is not None and body.parents is not None:
        frames, skin, made, fresh = swap_hands(
            frames, skin, body.faces, painted or [], asset_frame
        )
        bases = [hand.bones[0] for hand in fresh]
        hands = [hand for hand in hands if hand.bones[0] not in bases]
        skin, hands = lay_hands(skin, body.faces, hands, solid, asset_frame)
        # A new hand goes with the arm of the body: all of the arm that it is on does too.
        hidden = [
            limb
            for limb in limbs
            if not any(hand.weights[limb].any() for hand in hands)
        ]
        hands += fresh
    turns = _turns(skin, asset_frame, links)

    ties = _Ties(skin[asset_frame], body.arms, positions[asset_frame])
    moved, turned = ties.moved(skin, turns)
    share = ties.arms[None, :, None]
    new_positions = (1 - share) * positions + share * moved
    turned = turned @ rotations[asset_frame]
    new_rotations = _between(rotations, turned, ties.arms)

    posed = frames[asset_frame]
    centers = posed.positions.double().cpu().numpy()
    made = np.pad(made, (0, len(centers) - len(made)))
    ties = _Ties(skin[asset_frame], body.arms, centers)
    whole = ties.arms
    ties.arms = _without_clothes(frames, ties, skin, turns, positions, asset_frame)
    for limb in hidden:
        own = np.flatnonzero(np.isin(ties.near[:, 0], limb) & (whole > 0))
        solids = (posed.opacities > SOLID).cpu().numpy()[own]
        ties.arms[own] = _limb(whole[own], ties.arms[own], centers[own], solids)
    for hand in hands:
        # Fingers may hang beside clothes, but this skin is laid on theirs.
        own = hand.weights.sum(axis=1)[ties.near[:, 0]] > 0.5
        own &= np.linalg.norm(ties.offsets[:, 0], axis=1) < CLOSE * np.ptp(solid[:, 1])
        ties.arms[own & (ties.arms > 0.3)] = 1
    ties.arms[copied] = whole[copied]
    ties.arms[made] = 1
    out = []
    changes = []
    # The new hands are in place already.
    chosen = np.flatnonzero((ties.arms > 0) & ~made)
    index = torch.from_numpy(chosen)
    share = torch.from_numpy(ties.arms[chosen, None])
    for t, frame in enumerate(frames):
        if t == asset_frame:
            out.append(frame)
            continue
        moved, turned = ties.moved(skin[t : t + 1], turns[t : t + 1], chosen)
        device, kind = frame.positions.device, frame.positions.dtype
        where, part = index.to(device), share.to(device)
        places, quaternions = frame.positions.clone(), frame.rotations.clone()
        old = places[where].double()
        new = (1 - part) * old + part * torch.from_numpy(moved[0]).to(old)
        changes.append(float((new - old).norm(dim=1).mean()))
        places[where] = new.to(kind)
        spun = Rotation.from_matrix(turned[0]).as_quat()[:, [3, 0, 1, 2]]
        spun = _quaternion_multiply(
            torch.from_numpy(spun).to(old), posed.rotations[index].to(old)
        )
        before = quaternions[where].double()
        spun = torch.where((spun * before).sum(1, keepdim=True) < 0, -spun, spun)
        mixed = (1 - part) * before + part * spun
        quaternions[where] = torch.nn.functional.normalize(mixed, dim=1).to(kind)
        out.append(replace(frame, positions=places, rotations=quaternions))
    unseen = [one.hand for one in painted or [] if not one.frames]
    arms = _arms(skin[asset_frame], body, links, ties, hands, centers)
    for arm, limb in zip(arms, limbs, strict=True):
        arm.new = made[arm.index]
        own = [hand for hand in fresh if hand.weights[limb].any()]
        arm.hidden = any(hand is other for hand in own for other in unseen)
        for one in painted or []:
            if any(hand is one.hand for hand in own):
                arm.bare = one.bare
    height = np.ptp(positions[asset_frame], axis=0).max()
    logger.info(
        "Arms moved as those of the body: by "
        f"{100 * np.mean(changes) / height:.1f}% of the height on average, "
        f"{100 * np.max(changes) / height:.1f}% at most"
    )
    return (
        out,
        new_positions.astype(positions.dtype),
        new_rotations.astype(rotations.dtype),
        arms,
    )


def _steady_limbs(
    skin: np.ndarray, arms: np.ndarray, limbs: list[np.ndarray], cameras: Cameras
) -> np.ndarray:
    """(T, V, 3) a skin whose arms do not tremble. The model of the body sees one picture at
    a time, and is several times more wrong along the line of sight than across it."""
    out = skin.copy()
    if not limbs or len(skin) < SHORTEST:
        return out
    # Where the arms leave the trunk, points are of the one next to them.
    tops = np.setdiff1d(np.flatnonzero(arms > 0), np.concatenate(limbs))
    gaps = [cKDTree(skin[0, limb]).query(skin[0, tops])[0] for limb in limbs]
    owner = np.argmin(gaps, axis=0)
    for k, limb in enumerate(limbs):
        # The end of the arm, which moves the most, tells for all of it.
        end = _end(skin[0], arms, limb)
        rays = skin[:, end].mean(axis=1) - cameras.eyes
        rays = gaussian_filter1d(rays, FADE, axis=0, mode="nearest")
        rays /= np.linalg.norm(rays, axis=1, keepdims=True)
        part = np.concatenate([limb, tops[owner == k]])
        some = np.flatnonzero(np.isin(part, end[:: max(1, len(end) // TOLD)]))
        depths = np.einsum("tvi,ti->tv", skin[:, part], rays)
        across = skin[:, part] - depths[..., None] * rays[:, None]
        told = across[:, some].reshape(len(skin), -1)
        depths = steadied(depths, strengths(depths[:, some]))
        calm = steadied(across, strengths(told)) + depths[..., None] * rays[:, None]
        out[:, part] += arms[part, None] * (calm - skin[:, part])
    return out


def _end(skin: np.ndarray, arms: np.ndarray, limb: np.ndarray) -> np.ndarray:
    """The points of the skin of an arm that are of its hand."""
    # From where it leaves the trunk to the end of the fingers.
    top = skin[limb[arms[limb] < 0.9]].mean(axis=0)
    away = np.linalg.norm(skin[limb] - top, axis=1)
    return limb[away > HAND * away.max()]


def limbs_of(body: BodyMotion, links: sparse.csr_matrix) -> list[np.ndarray]:
    """The points of the skin of each arm."""
    limbs = np.flatnonzero(body.arms > 0.5)
    count, parts = connected_components(links[limbs][:, limbs], directed=False)
    found = [limbs[parts == k] for k in range(count)]
    return [limb for limb in found if len(limb) >= 0.1 * len(limbs)]


def _arms(
    skin: np.ndarray,
    body: BodyMotion,
    links: sparse.csr_matrix,
    ties: "_Ties",
    hands: list[Hand],
    centers: np.ndarray,
) -> list[Arm]:
    """The Gaussians of each arm, from the skin that they are tied to."""
    out = []
    for limb in limbs_of(body, links):
        inside, hand = np.zeros((2, len(skin)), bool)
        inside[limb] = True
        hand[_end(skin, body.arms, limb)] = True
        nearest = ties.near[:, 0]
        index = np.flatnonzero(inside[nearest] & (ties.arms > 0))
        fingers = find_fingers(hands, skin, body.faces, nearest[index], centers[index])
        arm = Arm(index, ties.arms[index], hand[nearest[index]], fingers)
        own = [one for one in hands if one.weights[limb].any()]
        if own:
            lower = past_elbow(skin, links, limb, body.arms, own[0])
            arm.lower = lower[nearest[index]]
        out.append(arm)
    return out


def reach(
    frames: list[Gaussians],
    arms: list[Arm],
    places: np.ndarray,
    length: float,
    held: np.ndarray,
    covered: np.ndarray,
    cameras: Cameras,
    masks: list[np.ndarray] | None = None,
) -> list[Gaussians]:
    """The same Gaussians, the arms turned about the shoulders for the hands to touch the
    round object that they hold, and the fingers bent to lie on it. A body seen from one
    side has its arms in the right direction, but not so well at the right distance; a ball
    that bounces is better known.

    Args:
        arms: See ``follow_arms``.
        places, length: (T, 3) the middle of the object, and its size.
        held: (T,) booleans: where something holds it.
        covered: (T,) the part of it that the others hide: if hardly any, the hand is
            behind it.
        masks: (T,) (H, W) booleans: where the pictures show the person. Fingers go to the
            fingertips that show past the object.
    """
    count, radius = len(frames), length / 2
    moves = np.full((len(arms), count, 3), np.nan)
    tips: list[Tips | None] = [None] * count
    solid = [(f.opacities > SOLID).cpu().numpy() for f in frames[:1]][0]
    runs = np.split(np.arange(count), np.flatnonzero(np.diff(held)) + 1)
    points = [f.positions.double().cpu().numpy() for f in frames]
    steps = np.linspace(-1.5, 1.5, 61) * length
    for run in runs:
        if not held[run[0]]:
            continue
        shown = np.median(covered[run]) < COVERED
        found = np.zeros((len(arms), len(run)))
        beside = np.full((len(arms), len(run)), np.inf)
        for a, arm in enumerate(arms):
            hand = arm.index[arm.hand & solid[arm.index]]
            if not len(hand):
                continue
            for k, t in enumerate(run):
                ray = places[t] - cameras.eyes[t]
                ray /= np.linalg.norm(ray)
                away = points[t][hand] - places[t]
                along = away @ ray
                across = np.linalg.norm(away - along[:, None] * ray, axis=1)
                beside[a, k] = np.median(across)
                moved = along[None] + steps[:, None]
                gaps = np.quantile(np.hypot(moved, across), TOUCH, axis=1) - radius
                cost = (gaps / radius) ** 2 + RATHER * (steps / length) ** 2
                if shown and (across < 0.9 * radius).mean() > 0.5:
                    # Where the picture shows it, nothing is in front of it.
                    cost += (moved < 0)[:, across < 0.9 * radius].mean(axis=1)
                found[a, k] = steps[cost.argmin()]
        a = int(np.median(beside, axis=1).argmin())
        if np.median(beside[a]) < length:
            if arms[a].fingers is not None:
                if masks is not None and shown:
                    known = [
                        (
                            t,
                            _tips(
                                masks[t],
                                arms[a],
                                points[t],
                                places[t],
                                radius,
                                t,
                                cameras,
                            ),
                        )
                        for t in run
                    ]
                    known = [(t, x) for t, x in known if x is not None]
                    for t in run if known else []:
                        # Most often hidden: as in the closest frame that shows them.
                        tips[t] = min(known, key=lambda x: abs(x[0] - t))[1]
                found_ = _grips(
                    arms[a], points, places, radius, run, shown, tips, cameras
                )
            else:
                hand = arms[a].index[arms[a].hand]
                rays = [points[t][hand].mean(axis=0) - cameras.eyes[t] for t in run]
                rays = np.array([ray / np.linalg.norm(ray) for ray in rays])
                found_ = found[a][:, None] * rays
            moves[a, run] = median_filter(found_, (5, 1), mode="nearest")
    out = list(frames)
    told = []
    for a, arm in enumerate(arms):
        known = np.flatnonzero(np.isfinite(moves[a, :, 0]))
        if not len(known):
            continue
        before, after, parts = _fades(count, known)
        values = np.stack([moves[a, known[x]] for x in (before, after)])
        total = (parts[..., None] * values).sum(axis=0)
        for t in np.flatnonzero(total.any(axis=1)):
            out[t] = _swung(out[t], points[t], arm, total[t])
            told.append(np.linalg.norm(total[t]))
        if arm.fingers is not None:
            _hold(
                out,
                arm.index,
                arm.fingers,
                known,
                before,
                after,
                parts,
                places,
                radius,
                tips,
            )
    if told:
        logger.info(
            f"Hands moved by {np.mean(told) / length:.2f} times the size of the object "
            f"on average to touch it, {np.max(told) / length:.2f} at most"
        )
    return out


def hand_places(
    frames: list[Gaussians], arms: list[Arm]
) -> tuple[list[Arm], np.ndarray]:
    """The arms that have a hand, and (K, T, 3) where its palm is: past the middle of what
    is known of it, away from the elbow, as the end of an arm is often missing."""
    solid = (frames[0].opacities > SOLID).cpu().numpy()
    points = [f.positions.double().cpu().numpy() for f in frames]
    kept, places = [], []
    for arm in arms:
        own = solid[arm.index] & (arm.share > 0.5)
        hand = own & arm.hand
        if hand.sum() < FEW:  # it has no hand: the end of it
            root = solid[arm.index] & (arm.share < 0.9)
            if own.sum() < 10 * FEW or not root.any():
                continue
            root = np.median(
                [x[arm.index[root]].mean(axis=0) for x in points[:1]], axis=0
            )
            away = np.linalg.norm(points[0][arm.index] - root, axis=1)
            hand = own & (away > np.quantile(away[own], 0.9))
            arm = replace(arm, hand=hand)
        # The forearm: what is the closest to the hand, and not of it.
        middle = points[0][arm.index[hand]].mean(axis=0)
        away = np.linalg.norm(points[0][arm.index] - middle, axis=1)
        size = np.quantile(away[hand], 0.9)
        near = own & ~hand & (away > size) & (away < 2.5 * size)
        if not near.any():
            near = hand
        hand, near = arm.index[hand], arm.index[near]
        line = []
        for x in points:
            center, before = x[hand].mean(axis=0), x[near].mean(axis=0)
            way = (center - before) / max(np.linalg.norm(center - before), 1e-9)
            line.append(
                center + PALM * np.quantile((x[hand] - center) @ way, 0.9) * way
            )
        kept.append(arm)
        places.append(np.array(line))
    return kept, np.array(places).reshape(len(kept), len(frames), 3)


def grasp(
    frames: list[Gaussians], arms: list[Arm], palms: np.ndarray, grips: np.ndarray
) -> list[Gaussians]:
    """The same Gaussians, the arms turned about the shoulders for the hands to be where
    they hold a stick.

    Args:
        arms, palms: See ``hand_places``.
        grips: (K, T, 3) where each hand holds it, NaN where it does not.
    """
    out, told = list(frames), []
    for arm, palm, grip in zip(arms, palms, grips, strict=True):
        known = np.flatnonzero(np.isfinite(grip[:, 0]))
        if not len(known):
            continue
        before, after, parts = _fades(len(frames), known)
        values = np.stack([(grip - palm)[known[x]] for x in (before, after)])
        total = (parts[..., None] * values).sum(axis=0)
        for t in np.flatnonzero(total.any(axis=1)):
            points = out[t].positions.double().cpu().numpy()
            out[t] = _swung(out[t], points, arm, total[t])
        told.append(np.linalg.norm(total[known], axis=1))
    if told:
        moved = np.concatenate(told)
        logger.info(
            f"Hands moved by {np.mean(moved):.3f} on average to hold the stick, "
            f"{np.max(moved):.3f} at most"
        )
    return out


def _fades(count: int, known: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """How a move that is known at (K,) frames goes on in all of them: slowly to it before,
    and back after. (T,) and (T,) which of these frames come before and after each, and
    (2, T) how much of the move of each it has."""
    times = np.arange(count)
    after = np.searchsorted(known, times).clip(0, len(known) - 1)
    before = np.searchsorted(known, times, side="right").clip(1) - 1
    apart = np.stack([times - known[before], known[after] - times])
    parts = np.where(apart < 0, 0, (1 - apart / FADE).clip(0))
    parts /= np.maximum(parts.sum(axis=0), 1)
    return before, after, parts


def _stretched(
    now: np.ndarray, arm: Arm, move: np.ndarray
) -> tuple[np.ndarray, np.ndarray, np.ndarray, float]:
    """The shoulder and the hand of an arm, how to turn it and how much longer to make it,
    for the hand to move, or almost.

    Args:
        now: (N, 3) the Gaussians of the arm.
        move: (3,) that of the hand.
    """
    root = now[(arm.share > 0.3) & (arm.share < 0.9)]
    shoulder = root.mean(axis=0) if len(root) else now.mean(axis=0)
    if arm.fingers is None:
        hand = now[arm.hand].mean(axis=0)
    else:
        hand = wrist(now, arm.fingers)
    turn = towards(hand - shoulder, hand + move - shoulder)
    longer = np.linalg.norm(hand + move - shoulder) / np.linalg.norm(hand - shoulder)
    return shoulder, hand, turn, float(np.clip(longer, 1 / LONGER, arm.longer))


def stretch(now: np.ndarray, arm: Arm, move: np.ndarray) -> float:
    """How much longer an arm gets for its hand to move, at least 1. See ``_stretched``."""
    shoulder, hand, _, _ = _stretched(now, arm, move)
    lengths = np.linalg.norm([hand + move - shoulder, hand - shoulder], axis=1)
    return max(float(lengths[0] / lengths[1]), 1.0)


def _longer(
    now: np.ndarray,
    shoulder: np.ndarray,
    hand: np.ndarray,
    turn: np.ndarray,
    longer: float,
) -> np.ndarray:
    """(N, 3) an arm turned about the shoulder, and made longer, not thicker."""
    axis = (hand - shoulder) / np.linalg.norm(hand - shoulder)
    goals = now - shoulder
    return shoulder + (goals + (longer - 1) * np.outer(goals @ axis, axis)) @ turn.T


def _folded(
    now: np.ndarray,
    arm: Arm,
    shoulder: np.ndarray,
    hand: np.ndarray,
    goal: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, tuple[np.ndarray, np.ndarray]]:
    """An arm whose elbow bends or straightens for the hand to get to where turning about the
    shoulder does not take it: (N, 3) the Gaussians, (3,) the hand, and how the upper arm and
    the forearm turn.

    Args:
        now: (N, 3) the Gaussians, turned toward the goal.
        hand, goal: (3,) and (3,) where the hand is, and has to be.
    """
    still = np.eye(3), np.eye(3)
    ring = (arm.lower > 0.2) & (arm.lower < 0.8) & (arm.share > 0.5)
    length, wanted = (np.linalg.norm(x - shoulder) for x in (hand, goal))
    if ring.sum() < 10 or abs(wanted - length) < 1e-6 * length:
        return now, hand, still
    elbow = now[ring].mean(axis=0)
    upper, lower = np.linalg.norm(elbow - shoulder), np.linalg.norm(hand - elbow)
    least = max(1.1 * abs(upper - lower), LEAST * (upper + lower))
    # Not farther than it can get, but not less than where it is.
    least, most = min(least, length), max(STRAIGHT * (upper + lower), length)
    wanted = np.clip(wanted, least, most)
    way = (hand - shoulder) / length
    side = elbow - shoulder - ((elbow - shoulder) @ way) * way
    if np.linalg.norm(side) < 1e-3 * length:
        side = np.array([0.0, 1.0, 0.0]) - way[1] * way  # down
    side /= np.linalg.norm(side)
    along = (upper**2 + wanted**2 - lower**2) / (2 * wanted)
    off = np.sqrt(max(upper**2 - along**2, 0))
    bent, there = shoulder + along * way + off * side, shoulder + wanted * way
    turns = (
        towards(elbow - shoulder, bent - shoulder),
        towards(hand - elbow, there - bent),
    )
    first = shoulder + (now - shoulder) @ turns[0].T
    second = bent + (now - elbow) @ turns[1].T
    share = arm.lower[:, None]
    return (1 - share) * first + share * second, there, turns


def _reached(now: np.ndarray, arm: Arm, move: np.ndarray) -> np.ndarray:
    """(3,) how far a hand really goes, see ``_stretched``."""
    shoulder, hand, turn, longer = _stretched(now, arm, move)
    there = shoulder + longer * turn @ (hand - shoulder)
    if arm.lower is not None:
        goals = _longer(now, shoulder, hand, turn, longer)
        there = _folded(goals, arm, shoulder, there, hand + move)[1]
    return there - hand


def forearm_turn(now: np.ndarray, arm: Arm, move: np.ndarray) -> np.ndarray:
    """(3, 3) how the forearm of an arm turns for its hand to move (see ``_swung``)."""
    shoulder, hand, turn, longer = _stretched(now, arm, move)
    if arm.lower is None:
        return turn
    goals = _longer(now, shoulder, hand, turn, longer)
    there = shoulder + longer * turn @ (hand - shoulder)
    return _folded(goals, arm, shoulder, there, hand + move)[2][1] @ turn


def in_one_piece(
    frames: list[Gaussians], before: list[Gaussians], arms: list[Arm]
) -> list[Gaussians]:
    """The same frames, each hand with the shape that it had before they were changed.

    To follow the video moves nodes, and a hand goes with several of them. Where the pictures
    do not show it, nothing tells them to stay together: the fingers leave the palm. So the
    hand goes where they take it, but as one piece, posed as before; less and less so on
    the forearm.

    Args:
        before: (T,) the same Gaussians, before that.
        arms: See ``follow_arms``.
    """
    frames, off = list(frames), []
    for arm in arms:
        if arm.fingers is None:
            continue
        share = arm.share * arm.fingers.whole
        solid = (frames[0].opacities > SOLID).cpu().numpy()[arm.index]
        own = solid & (share > 0.99)
        if own.sum() < FEWEST:
            continue
        moves = np.flatnonzero(share > 0)
        index, part = torch.from_numpy(arm.index[moves]), share[moves]
        for t, (frame, old) in enumerate(zip(frames, before, strict=True)):
            if frame is old:
                continue
            now, posed = (
                x.positions.double().cpu().numpy()[arm.index] for x in (frame, old)
            )
            turn, move = _rigid(posed[own], now[own], np.ones(own.sum()))
            goals = posed @ turn.T + move
            off.append(np.linalg.norm(goals[own] - now[own], axis=1).max())
            goals = now[moves] + part[:, None] * (goals[moves] - now[moves])
            frames[t] = _mixed(frame, old, index, goals, turn, part)
    if off:
        rest = frames[0].positions[frames[0].opacities > SOLID]
        height = float((rest.amax(dim=0) - rest.amin(dim=0)).max())
        logger.info(
            "Hands kept in one piece: parts of them were off by "
            f"{100 * np.mean(off) / height:.1f}% of the height on average, "
            f"{100 * np.max(off) / height:.1f}% at most"
        )
    return frames


def _mixed(
    frame: Gaussians,
    old: Gaussians,
    index: torch.Tensor,
    goals: np.ndarray,
    turn: np.ndarray,
    share: np.ndarray,
) -> Gaussians:
    """A frame with some Gaussians moved to (N, 3) goals, and turned by (N,) shares to how
    another frame has them, itself turned by (3, 3)."""
    device, kind = frame.positions.device, frame.positions.dtype
    index = index.to(device)
    places, quaternions = frame.positions.clone(), frame.rotations.clone()
    places[index] = torch.from_numpy(goals).to(device, kind)
    spin = Rotation.from_matrix(turn).as_quat()[[3, 0, 1, 2]]
    spin = torch.from_numpy(spin).to(device, kind).expand(len(index), 4)
    there = _quaternion_multiply(spin, old.rotations.to(device, kind)[index])
    here = quaternions[index]
    there = torch.where((there * here).sum(dim=1, keepdim=True) < 0, -there, there)
    part = torch.from_numpy(share).to(device, kind)[:, None]
    mixed = (1 - part) * here + part * there
    quaternions[index] = torch.nn.functional.normalize(mixed, dim=1)
    return replace(frame, positions=places, rotations=quaternions)


def welded(frames: list[Gaussians], arms: list[Arm]) -> list[Gaussians]:
    """The same frames, the forearm of each new hand made one straight piece from the elbow to
    the wrist.

    A new hand comes with the end of a forearm. It goes with the arm of the body, and what the
    asset has of the arm almost: it also goes with nodes, and with the video. But bones do not
    fold between the elbow and the wrist. So the hand stays where it is, the elbow bends for
    the forearm to end at its wrist, and all of the forearm, old and new, is as at rest: it
    only twists, more and more towards the wrist, which alone bends. If the seam is so near to
    the elbow that this folds the skin there, that of the new part goes with it.
    """
    frames, off = list(frames), []
    for arm in arms:
        if (
            arm.new is None
            or arm.new.sum() < FEWEST
            or arm.lower is None
            or arm.fingers is None
        ):
            continue
        solid = (frames[0].opacities > SOLID).cpu().numpy()[arm.index]
        every = np.stack(
            [x.positions.double().cpu().numpy()[arm.index] for x in frames]
        )
        bone = _forearm_of(arm, every, solid)
        if bone is None:
            continue
        index = torch.from_numpy(arm.index)
        old = np.where(arm.new, 1, np.clip(arm.share / FOLLOWS, 0, 1))
        moves = np.flatnonzero(~bone.hand & (old > 0))
        placed = [_straight(now, arm, bone) for now in every]
        # The same way around in all frames.
        twists = np.unwrap([x.twist for x in placed])
        twists -= 2 * np.pi * np.round(np.median(twists) / (2 * np.pi))
        # Next to each, on the same side of the seam, to tell how it turns.
        near = np.empty((len(old), AROUND // 2), int)
        for own in (np.flatnonzero(arm.new), np.flatnonzero(~arm.new)):
            tree = cKDTree(bone.rest[own])
            near[own] = own[tree.query(bone.rest[own], k=AROUND // 2)[1]]
        for t, (now, one, twist) in enumerate(zip(every, placed, twists, strict=True)):
            goals = now + old[:, None] * (one.at(bone, twist) - now)
            goals[bone.hand] = now[bone.hand]
            turns = _local(now, goals, near[moves])
            frames[t] = _placed_at(frames[t], index[moves], goals[moves], turns)
            off.append(one.off)
    if off:
        logger.info(
            "Forearms made straight up to the wrist of their new hands: they were "
            f"{np.degrees(np.mean(off)):.0f} degrees off on average, "
            f"{np.degrees(np.max(off)):.0f} at most"
        )
    return frames


@dataclass
class _Forearm:
    """The forearm of an arm at rest, in the size that it has in the scene.

    Attributes:
        rest: (N, 3) the Gaussians of the arm.
        hand, old: (N,) booleans: those of the hand, which stay; and those that tell where the
            forearm of the asset is.
        elbow, wrist: (3,) and (3,) where it starts and ends.
        axis: (3,) from the one to the other.
        bends: (N,) how much they go with the hand where the wrist bends, from 0 to 1.
        twists: (N,) how much they twist with it, from 0 at the elbow to 1 at the wrist.
        new: (M,) which came with the hand, and are not of it.
        beside, share: (M, K) and (M,) the old ones that are the next to each of these, and
            how much it goes with their skin, from 1 at the seam to 0.
    """

    rest: np.ndarray
    hand: np.ndarray
    old: np.ndarray
    elbow: np.ndarray
    wrist: np.ndarray
    axis: np.ndarray
    bends: np.ndarray
    twists: np.ndarray
    new: np.ndarray
    beside: np.ndarray
    share: np.ndarray


def _forearm_of(arm: Arm, every: np.ndarray, solid: np.ndarray) -> _Forearm | None:
    """The forearm of an arm with a new hand; None if too little of the asset tells it.

    Args:
        every: (T, N, 3) the Gaussians of the arm.
        solid: (N,) booleans: which show where it is.
    """
    fingers, lower = arm.fingers, arm.lower
    hand = fingers.whole >= 1
    own = arm.new & hand
    old = ~arm.new & solid & (arm.share > FOLLOWS) & ~hand
    # Not what the elbow folds, but if the new hand comes with most of the forearm.
    straight = old & (lower > 0.9)
    old = straight if straight.sum() >= FEWEST else old & (lower > 0.5)
    ring = ~arm.new & (lower > 0.2) & (lower < 0.8) & (arm.share > 0.5)
    if min(own.sum(), old.sum(), ring.sum()) < FEWEST:
        logger.info("Too little of the forearm of a new hand is known: left as it is")
        return None
    # The size of the arm now.
    size = [np.linalg.norm(x[own] - x[own].mean(axis=0)) for x in every]
    rest = fingers.rest
    grown = np.median(size) / np.linalg.norm(rest[own] - rest[own].mean(axis=0))
    rest, wrist = rest * grown, fingers.wrist * grown
    # All that is left of it, if the new hand starts next to the elbow.
    tells = ~arm.new & solid & (arm.share > FOLLOWS) & (lower > 0.5)
    tells &= fingers.whole <= 0
    far = float(np.linalg.norm(wrist - rest[ring].mean(axis=0)))
    rest, wrist = _in_line(rest, wrist, tells, arm.new, hand, far)
    axis = wrist - rest[old].mean(axis=0)
    axis /= np.linalg.norm(axis)
    length = float((wrist - rest[ring].mean(axis=0)) @ axis)
    elbow = wrist - length * axis
    down = (rest - elbow) @ axis / length
    # From the edge of the hand on, which may be at a slant, for no gap to open there.
    bends = np.where(hand, 1, _next_to(rest[own], rest, BENDING * length))
    twists = np.where(hand, 1, bends + (1 - bends) * down.clip(0, 1))
    new = np.flatnonzero(arm.new & ~hand)
    skin = np.flatnonzero(~arm.new & solid & (arm.share > FOLLOWS))
    away, beside = cKDTree(rest[skin]).query(rest[new], k=AROUND // 2)
    share = np.clip(1 - away[:, 0] / (SEAM * length), 0, 1)
    share *= share * (3 - 2 * share)
    return _Forearm(
        rest, hand, old, elbow, wrist, axis, bends, twists, new, skin[beside], share
    )


def _in_line(
    rest: np.ndarray,
    wrist: np.ndarray,
    old: np.ndarray,
    new: np.ndarray,
    hand: np.ndarray,
    length: float,
) -> tuple[np.ndarray, np.ndarray]:
    """The arm at rest and its wrist, (N, 3) and (3,), the forearm that came with a new hand in
    line with that of the asset. That of the body, put at the end of it, may go another way.

    Its middle is laid on the line of the other one, from the seam on, where its skin stays as
    it is. The hand turns with its end.

    Args:
        old: (N,) booleans: what tells the way of the forearm of the asset.
        new, hand: (N,) and (N,) booleans: what came with the hand, and the hand itself.
        length: That of the forearm.
    """
    cuff = new & ~hand
    if min(cuff.sum(), old.sum()) < SLICES * AROUND:
        return rest, wrist
    there = rest[cuff].mean(axis=0) - rest[old].mean(axis=0)
    middles, stub = _middles(rest[cuff], there, WIDTH * length)
    if stub is None:
        return rest, wrist
    # How far each is from the seam, and the middle of the forearm there.
    start = np.quantile((rest[cuff] - middles[0]) @ stub, 0.01)
    places = np.r_[start, (middles - middles[0]) @ stub]
    middles = np.r_[[middles[0] + start * stub], middles]
    end = float((wrist - middles[1]) @ stub)
    if end <= places[1]:
        return rest, wrist
    # Only what is next to the seam: the muscles are not even around the bones further up.
    near = old & ((rest - middles[0]) @ stub > start - BESIDE * length)
    way = _middles(rest[near], stub, WIDTH * length)[1]
    if way is None or way @ stub > np.cos(np.radians(ALIKE)):
        return rest, wrist
    ahead = new | hand
    points = np.r_[rest[ahead], wrist[None]]
    far = np.clip((points - middles[1]) @ stub, start, end)
    middle = np.column_stack([np.interp(far, places, x) for x in middles.T])
    share = np.clip((far - start) / (end - start) / TURNED, 0, 1)
    share *= share * (3 - 2 * share)
    turn = Rotation.from_matrix(towards(stub, way)).as_rotvec()
    # What is past the wrist is as far from its middle as before.
    off = Rotation.from_rotvec(np.outer(share, turn)).apply(points - middle)
    across = middle - middles[0] - np.outer((middle - middles[0]) @ stub, stub)
    points = middles[0] + np.outer(far - start, way) + off
    # The hand is one piece, wherever its edge is: it all goes with the wrist, and what is next
    # to it goes along, for no gap to open there.
    last = np.array([np.interp(end, places, x) for x in middles.T])
    whole = Rotation.from_rotvec(turn).apply(np.r_[rest[ahead], wrist[None]] - last)
    whole += middles[0] + (end - start) * way
    along = _next_to(
        rest[new & hand], np.r_[rest[ahead], wrist[None]], BENDING * length
    )
    along[-1] = 1
    points += along[:, None] * (whole - points)
    logger.info(
        "The forearm of a new hand was "
        f"{np.degrees(np.linalg.norm(turn)):.0f} degrees off that of the asset, "
        f"its middle up to {100 * np.linalg.norm(across, axis=1).max() / end:.0f}% "
        "of its length off a line: laid in line with it"
    )
    rest = rest.copy()
    rest[ahead] = points[:-1]
    return rest, points[-1]


def _next_to(piece: np.ndarray, points: np.ndarray, reach: float) -> np.ndarray:
    """(N,) 1 for the points of a piece, down to 0 for those from some distance of it on."""
    share = np.clip(1 - cKDTree(piece).query(points)[0] / reach, 0, 1)
    return share * share * (3 - 2 * share)


def _middles(
    points: np.ndarray, way: np.ndarray, width: float
) -> tuple[np.ndarray, np.ndarray | None]:
    """(K, 3) the middles of slices of a piece of an arm, of some width, about along a (3,) way,
    and the (3,) line through them; None if there are too few. Only slices that are there on all
    sides: the ends may be cut at a slant, and the elbow is open."""
    middles, line = np.empty((0, 3)), way / np.linalg.norm(way)
    for _ in range(3):
        a = np.linalg.svd(line[None])[2][1:]  # (2, 3) across the arm
        slices = np.floor(points @ line / width).astype(int)
        found = []
        for k in np.unique(slices):
            own = points[slices == k]
            if len(own) < AROUND:
                continue
            middle = middle_of(own, line)
            side = np.arctan2(*((own - middle) @ a.T).T) / (2 * np.pi) * SIDES
            side = np.floor(side).astype(int) % SIDES
            if np.bincount(side, minlength=SIDES).min() > 1:
                found.append(middle)
        if len(found) < SLICES:
            return middles, None
        middles = np.array(found)
        found = np.linalg.svd(middles - middles.mean(axis=0))[2][0]
        line = found * np.sign(found @ line)
    return middles, line


@dataclass
class _Straight:
    """Where the forearm of an arm goes in a frame.

    Attributes:
        goals: (N, 3) the arm, its elbow bent for the forearm to end at the wrist.
        lower: (N,) how much each goes with the forearm.
        wrist, turn: (3,) and (3, 3) where the forearm ends, and how it turns from rest.
        bend, twist: (3,) and a number: how the hand turns from it, at rest: the rotation
            vector across it, and the angle about it, which comes first.
        off: The angle between what it was and what the new hand had of it.
    """

    goals: np.ndarray
    lower: np.ndarray
    wrist: np.ndarray
    turn: np.ndarray
    bend: np.ndarray
    twist: float
    off: float

    def at(self, bone: _Forearm, twist: float) -> np.ndarray:
        """(N, 3) the arm, its forearm twisted by an angle at the wrist."""
        points = bone.rest - bone.wrist
        about = Rotation.from_rotvec(np.outer(twist * bone.twists, bone.axis))
        across = Rotation.from_rotvec(np.outer(bone.bends, self.bend))
        points = self.wrist + across.apply(about.apply(points)) @ self.turn.T
        # How far the elbow takes the skin from there.
        folds = (1 - self.lower)[:, None] * (self.goals - points)
        folds[bone.new] = bone.share[:, None] * folds[bone.beside].mean(axis=1)
        return points + folds


def _straight(now: np.ndarray, arm: Arm, bone: _Forearm) -> _Straight:
    """How to make the forearm of an arm straight in a frame, from its (N, 3) Gaussians."""

    def turned(own: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        return _rigid(bone.rest[own], now[own], np.ones(own.sum()))

    turn, move = turned(bone.old)
    palm, there = turned(arm.fingers.palm)
    there = palm @ bone.wrist + there
    goals = _brought(now, arm, turn @ bone.wrist + move, there)
    # Where the elbow is then, as the forearm tells: what is around it folds.
    first, start = _rigid(bone.rest[bone.old], goals[bone.old], np.ones(bone.old.sum()))
    way = there - first @ bone.elbow - start
    cuff = arm.new & ~bone.hand
    off = 0.0
    if cuff.sum() >= FEWEST:
        other = turned(cuff)[0] @ bone.axis
        off = float(np.arccos(np.clip((turn @ bone.axis) @ other, -1, 1)))
    turn = towards(first @ bone.axis, way) @ first
    # The hand from the forearm: a twist about it, then what the wrist bends.
    change = Rotation.from_matrix(turn.T @ palm)
    x, y, z, w = change.as_quat()
    twist = 2 * np.arctan2(np.dot([x, y, z], bone.axis), w)
    bend = change * Rotation.from_rotvec(twist * bone.axis).inv()
    lower = np.where(arm.new, 1, arm.lower)
    return _Straight(goals, lower, there, turn, bend.as_rotvec(), float(twist), off)


def _local(before: np.ndarray, after: np.ndarray, near: np.ndarray) -> np.ndarray:
    """(N, 3, 3) how points turn, from (N, K) those next to each."""
    a, b = before[near], after[near]
    a, b = a - a.mean(axis=1, keepdims=True), b - b.mean(axis=1, keepdims=True)
    u, _, vt = np.linalg.svd(np.einsum("nki,nkj->nij", b, a))
    u[:, :, 2] *= np.linalg.det(u @ vt)[:, None]
    return u @ vt


def _brought(
    now: np.ndarray, arm: Arm, here: np.ndarray, there: np.ndarray
) -> np.ndarray:
    """(N, 3) an arm whose end goes from here to there, turned about the shoulder and bent at
    the elbow."""
    # The end of the upper arm: not what is far from the hand, which may be the elbow.
    upper, ring = now[arm.lower < 0.5], (arm.lower > 0.2) & (arm.lower < 0.8)
    elbow = now[ring & (arm.share > 0.5)].mean(axis=0)
    far = np.argsort(np.linalg.norm(upper - elbow, axis=1))[-FEWEST:]
    shoulder = upper[far].mean(axis=0)
    turn = towards(here - shoulder, there - shoulder)
    goals = shoulder + (now - shoulder) @ turn.T
    end = shoulder + turn @ (here - shoulder)
    goals, end, _ = _folded(goals, arm, shoulder, end, there)
    # What an arm of this length does not reach: along all of it.
    return goals + np.outer(_down(goals, shoulder, end), there - end)


def _down(points: np.ndarray, start: np.ndarray, end: np.ndarray) -> np.ndarray:
    """(N,) how far points are from one end to another, from 0 to 1."""
    way = end - start
    return np.clip((points - start) @ way / (way @ way), 0, 1)


def _swung(
    frame: Gaussians,
    points: np.ndarray,
    arm: Arm,
    move: np.ndarray,
    spin: np.ndarray | None = None,
    along: float = 0.0,
) -> Gaussians:
    """A frame with an arm turned about the shoulder, and made a bit longer or shorter, its
    elbow bent if this is not enough, to move its hand.

    Args:
        points: (N, 3) the Gaussians of the frame, those of the arm where it starts from.
        move: (3,) that of the hand.
        spin: (3,) rotation vector of the hand about the wrist, if its fingers are known.
        along: How much the hand turns with the forearm too, from 0 to 1: a hidden hand does.
    """
    now = points[arm.index]
    if along:
        turned = along * Rotation.from_matrix(forearm_turn(now, arm, move)).as_rotvec()
        spin = turned if spin is None else spin + turned
    shoulder, hand, turn, longer = _stretched(now, arm, move)
    goals = _longer(now, shoulder, hand, turn, longer)
    there = shoulder + longer * turn @ (hand - shoulder)
    bends = np.tile(Rotation.from_matrix(turn).as_rotvec(), (len(now), 1))
    if arm.lower is not None:
        goals, there, (upper, lower) = _folded(goals, arm, shoulder, there, hand + move)
        ways = [Rotation.from_matrix(x @ turn).as_rotvec() for x in (upper, lower)]
        bends = (1 - arm.lower)[:, None] * ways[0] + arm.lower[:, None] * ways[1]
    loose = arm.share
    if arm.fingers is not None:
        # The picture shows well how the hand is turned: it stays so, but for the spin.
        whole = arm.fingers.whole
        own = now - hand
        if spin is not None:
            own = own @ Rotation.from_rotvec(spin).as_matrix().T
        goals += whole[:, None] * (own + there - goals)
        loose = arm.share * (1 - whole)
    goals = now + arm.share[:, None] * (goals - now)
    turns = loose[:, None] * bends
    if arm.fingers is not None and spin is not None:
        turns += (arm.share * arm.fingers.whole)[:, None] * spin
    turns = Rotation.from_rotvec(turns).as_matrix()
    return _placed_at(frame, torch.from_numpy(arm.index), goals, turns)


def _tips(
    mask: np.ndarray,
    arm: Arm,
    points: np.ndarray,
    place: np.ndarray,
    radius: float,
    t: int,
    cameras: Cameras,
) -> Tips | None:
    """The fingertips that a picture shows past a ball, in the scene.

    Args:
        points: (N, 3) the Gaussians.
    """
    forearm = points[arm.index][(arm.fingers.whole < 0.5) & (arm.share > 0.9)]
    if not len(forearm):
        return None
    middles = np.stack([place, forearm.mean(axis=0)])
    pixels, depths = cameras.project(middles, np.array([t, t]))
    size = cameras.intrinsics[0, 0] * radius / depths[0]
    found = find_tips(mask, pixels[0], size, pixels[1])
    if found is None:
        return None
    aside = cameras.axes[t].T @ np.append(found[0], 0.0)
    ray = (place - cameras.eyes[t]) / np.linalg.norm(place - cameras.eyes[t])
    aside -= (aside @ ray) * ray
    return Tips(aside / np.linalg.norm(aside), found[1])


def _grips(
    arm: Arm,
    points: list[np.ndarray],
    places: np.ndarray,
    radius: float,
    run: np.ndarray,
    shown: bool,
    tips: list[Tips | None],
    cameras: Cameras,
) -> np.ndarray:
    """(R, 3) how to move a hand, in some frames, for its fingers to lie on the object that
    it holds as they are, bent as little as possible: away from the camera, and to the
    fingertips (``tips``) that the pictures show. If they show (``shown``) that nothing is
    in front of the object, the hand is not."""
    assert arm.fingers is not None
    steps = np.arange(-1.5, 1.51, 0.15) * 2 * radius
    asides = np.zeros(1) if tips[run[0]] is None else np.arange(0, 0.61, 0.15) * radius
    costs = np.empty((len(run), len(asides), len(steps)))
    ways = np.zeros((len(run), 2, 3))
    for k, t in enumerate(run):
        ray = places[t] - cameras.eyes[t]
        ray /= np.linalg.norm(ray)
        tip = tips[t]
        aside = np.zeros(3) if tip is None else tip.aside
        ways[k] = aside, ray
        now = points[t][arm.index]
        away = now[arm.hand] - places[t]
        along = away @ ray
        inside = np.linalg.norm(away - along[:, None] * ray, axis=1) < 0.9 * radius
        for j, shift in enumerate(asides):
            for i, step in enumerate(steps):
                center = places[t] - step * ray - shift * aside
                costs[k, j, i] = close(now, arm.fingers, center, radius, tip)[1]
        if shown and inside.mean() > 0.5:
            front = along[inside] + steps[:, None] < 0
            costs[k] += front.mean(axis=1) / GAP**2
    costs += GRIP * (steps**2 + asides[:, None] ** 2) / radius**2
    # The frames next to it tell too.
    near = np.abs(run[:, None] - run) <= 2
    costs = np.einsum("kl,lji->kji", near.astype(float), costs)
    best = costs.reshape(len(run), -1).argmin(axis=1)
    j, i = np.unravel_index(best, costs.shape[1:])
    return asides[j][:, None] * ways[:, 0] + steps[i][:, None] * ways[:, 1]


def _hold(
    frames: list[Gaussians],
    chosen: np.ndarray,
    fingers: Fingers,
    known: np.ndarray,
    before: np.ndarray,
    after: np.ndarray,
    parts: np.ndarray,
    places: np.ndarray,
    radius: float,
    tips: list[Tips | None],
) -> None:
    """Bend the fingers of a hand, in place, to lie on the object where it holds it.

    Args:
        chosen: (N,) which Gaussians are those of the arm.
        known: (K,) the frames where it does.
        before, after, parts: (T,), (T,) and (2, T) which of them are next to each frame,
            and how much of them stays there.
    """

    def now(t: int) -> np.ndarray:
        return frames[t].positions.double().cpu().numpy()[chosen]

    spins = np.stack(
        [close(now(t), fingers, places[t], radius, tips[t])[0] for t in known]
    )
    for run in np.split(np.arange(len(known)), np.flatnonzero(np.diff(known) > 1) + 1):
        spins[run] = median_filter(spins[run], (5, 1, 1), mode="nearest")
    bend_all(frames, chosen, fingers, spins, before, after, parts)
    told = np.degrees(np.linalg.norm(spins, axis=2))
    logger.info(
        f"Fingers bent by {told.mean():.0f} degrees more or less at each joint, on "
        f"average, to lie on the object, {told.max():.0f} at most"
    )


def bend_all(
    frames: list[Gaussians],
    chosen: np.ndarray,
    fingers: Fingers,
    spins: np.ndarray,
    before: np.ndarray,
    after: np.ndarray,
    parts: np.ndarray,
) -> None:
    """Bend the fingers of an arm, in place, by the (K, F, 3) turns of some frames, less and
    less away from them: see ``_hold``."""
    index = torch.from_numpy(chosen)
    for t, frame in enumerate(frames):
        spin = parts[0, t] * spins[before[t]] + parts[1, t] * spins[after[t]]
        if not spin.any():
            continue
        points = frame.positions.double().cpu().numpy()[chosen]
        moved, turned = bend(points, fingers, spin)
        frames[t] = _placed_at(frame, index, moved, turned)


def _placed_at(
    frame: Gaussians, index: torch.Tensor, goals: np.ndarray, turned: np.ndarray
) -> Gaussians:
    """A frame with some Gaussians moved to (N, 3) goals, turned by (N, 3, 3)."""
    device, kind = frame.positions.device, frame.positions.dtype
    index = index.to(device)
    places, quaternions = frame.positions.clone(), frame.rotations.clone()
    places[index] = torch.from_numpy(goals).to(device, kind)
    turns = Rotation.from_matrix(turned).as_quat()[:, [3, 0, 1, 2]]
    turns = torch.from_numpy(turns).to(device, kind)
    quaternions[index] = _quaternion_multiply(turns, quaternions[index])
    return replace(frame, positions=places, rotations=quaternions)


def _without_clothes(
    frames: list[Gaussians],
    ties: "_Ties",
    skin: np.ndarray,
    turns: np.ndarray,
    positions: np.ndarray,
    asset_frame: int,
) -> np.ndarray:
    """(N,) how much each Gaussian belongs to an arm, less those that only are next to it:
    the side of a loose shirt. ActionMeshV2 does not know where a hidden arm is, but well
    what goes with it: they stay with the trunk."""
    arms = ties.arms.copy()
    some = np.flatnonzero(arms > 0)
    times = np.unique(np.linspace(0, len(frames) - 1, SOME).astype(int))
    rest = frames[asset_frame].positions.double().cpu().numpy()[some]
    trunk = (
        _Ties(skin[asset_frame], ties.skin_arms, positions[asset_frame]).arms < STILL
    )
    nodes = positions[:, trunk]
    near = cKDTree(nodes[asset_frame]).query(rest, k=NEAREST)[1]
    height = np.ptp(positions[asset_frame], axis=0).max()
    shares = np.full((len(times), len(some)), np.nan)
    for k, t in enumerate(times):
        now = frames[t].positions.double().cpu().numpy()[some]
        # Where the trunk takes them, as the closest nodes of it tell; and the arm.
        turn, _ = _rigid(nodes[asset_frame], nodes[t], np.ones(trunk.sum()))
        carried = (rest[:, None] - nodes[asset_frame][near]) @ turn.T + nodes[t][near]
        carried = carried.mean(axis=1)
        with_arm, _ = ties.moved(skin[t : t + 1], turns[t : t + 1], some)
        apart = with_arm[0] - carried
        far = (apart**2).sum(axis=1)
        tells = far > (APART * height) ** 2
        shares[k, tells] = ((now - carried) * apart).sum(axis=1)[tells] / far[tells]
    # The arm of ActionMeshV2 is right in some frames at least.
    told = np.isfinite(shares).sum(axis=0) >= 3
    part = np.ones(len(some))
    part[told] = np.nanquantile(shares[:, told], 0.75, axis=0)
    part = np.clip(part, 0, 1)
    # As those around: no holes.
    near = cKDTree(rest).query(rest, k=min(AROUND, len(rest)))[1]
    for _ in range(3):
        part = part[near].mean(axis=1)
    arms[some] *= np.clip((part - 0.25) / 0.5, 0, 1)
    return arms


def _limb(
    whole: np.ndarray, share: np.ndarray, places: np.ndarray, solid: np.ndarray
) -> np.ndarray:
    """(N,) how much Gaussians belong to an arm whose hand is new, or that the asset does not
    have, from how much they would without clothes, and seem to. ActionMeshV2 often moves
    such an arm too little: all of it then seems to be loose clothes. These go much less with
    it than what is around them."""
    part = share / np.maximum(whole, 1e-6)
    if solid.sum() < LIMB:
        return share
    near = cKDTree(places[solid]).query(places, k=LIMB)[1]
    usual = np.median(part[solid][near], axis=1)
    kept = (4 * part / np.maximum(usual, 0.25)).clip(0, 1)
    near = cKDTree(places).query(places, k=AROUND)[1]
    for _ in range(3):
        kept = kept[near].mean(axis=1)
    trust = np.clip((usual - 0.25) / 0.25, 0, 1)
    return whole * np.maximum(part, trust * kept)


def seen_by(body: BodyMotion, camera: Camera, t: int) -> np.ndarray:
    """(V, 3) the skin at a frame, in front of the camera of the scene there."""
    one = replace(body, vertices=body.vertices[[t]], focals=body.focals[[t]])
    skin = _in_scene(one, Cameras.still(camera, 1))[0]
    return skin @ camera.viewmat[:3, :3].T + camera.viewmat[:3, 3]


def _in_scene(body: BodyMotion, cameras: Cameras) -> np.ndarray:
    """(T, V, 3) the skin in the scene, where the pictures show it, but for its size: the
    scene seen from each camera has the same scale for all."""
    out = np.empty_like(body.vertices)
    focal = cameras.intrinsics[0, 0]
    for t, vertices in enumerate(body.vertices):
        middle = np.median(vertices, axis=0)
        pixel = body.focals[t] * middle[:2] / middle[2] + body.center
        ray = np.linalg.solve(cameras.intrinsics, [*pixel, 1.0])
        # Another focal length: seen as large from another distance, and the same side.
        place = ray * middle[2] * focal / body.focals[t]
        turn = towards(middle, ray)
        seen = (vertices - middle) @ turn.T + place
        out[t] = seen @ cameras.axes[t] + cameras.eyes[t]
    return out


def _on_asset(
    skin: np.ndarray,
    solid: np.ndarray,
    arms: np.ndarray,
    cameras: Cameras,
    asset_frame: int,
) -> np.ndarray:
    """(T, V, 3) the skin at the size of the asset: seen from the camera, only the asset
    tells how far, thus how large, the body is. Then moved the same way at every frame, to
    lie on the asset in its own."""
    axis, eye = cameras.axes[asset_frame][2], cameras.eyes[asset_frame]
    still = arms < STILL
    depth = np.median((skin[asset_frame][still] - eye) @ axis)
    rest = cKDTree(solid)
    size = float(np.median((solid - eye) @ axis)) / depth
    for _ in range(STEPS):
        placed = eye + size * (skin[asset_frame] - eye)
        _, near = rest.query(placed[still])
        gaps = (solid[near] - placed[still]) @ axis
        size *= 1 + float(np.median(gaps)) / (size * depth)
    eyes = cameras.eyes[:, None]
    skin = eyes + size * (skin - eyes)

    # The asset is not exactly as the picture shows it, least of all in depth.
    turn, move = np.eye(3), np.zeros(3)
    middle = skin[asset_frame].mean(axis=0)
    for _ in range(STEPS):
        placed = (skin[asset_frame] - middle) @ turn.T + middle + move
        away, near = rest.query(placed)
        weights = 1 / (1 + (away / (np.median(away) + 1e-9)) ** 2)
        more, shift = _rigid(placed, solid[near], weights)
        turn = more @ turn
        move = more @ (middle + move) + shift - middle
    logger.info(
        f"The body lies on the asset within {100 * np.median(away) / np.ptp(solid[:, 1]):.1f}"
        "% of its height"
    )
    out = np.empty_like(skin)
    base = cameras.axes[asset_frame]
    for t, vertices in enumerate(skin):
        # In the frame of the camera, which may move.
        between = cameras.axes[t].T @ base
        center = vertices.mean(axis=0)
        fix = between @ turn @ between.T
        out[t] = (vertices - center) @ fix.T + center + between @ move
    return out


def _neighbors(faces: np.ndarray, count: int) -> sparse.csr_matrix:
    """(V, V) ones where two points of the skin are close to each other along it."""
    a, b = np.concatenate([faces[:, [i, j]] for i, j in ((0, 1), (1, 2), (2, 0))]).T
    once = sparse.coo_matrix((np.ones(len(a)), (a, b)), shape=(count, count)).tocsr()
    once = ((once + once.T + sparse.eye(count)) > 0).astype(float)
    links = once
    for _ in range(RINGS - 1):
        links = ((links @ once) > 0).astype(float)
    return links.tocsr()


def _turns(skin: np.ndarray, asset_frame: int, links: sparse.csr_matrix) -> np.ndarray:
    """(T, V, 3, 3) how the skin around each point turns from the frame of the asset."""
    count = np.asarray(links.sum(axis=1))
    rest = skin[asset_frame]
    around = links @ rest / count
    out = np.empty((*skin.shape, 3))
    for t, vertices in enumerate(skin):
        products = np.einsum("vi,vj->vij", vertices, rest).reshape(-1, 9)
        spread = (links @ products / count).reshape(-1, 3, 3)
        spread -= np.einsum("vi,vj->vij", links @ vertices / count, around)
        u, _, vt = np.linalg.svd(spread)
        u[:, :, 2] *= np.linalg.det(u @ vt)[:, None]
        out[t] = u @ vt
    return out


class _Ties:
    """Points tied to the skin next to them.

    Args:
        rest: (V, 3) the skin.
        arms: (V,) how much of an arm it is.
        points: (N, 3) the points, there.
    """

    def __init__(self, rest: np.ndarray, arms: np.ndarray, points: np.ndarray):
        away, self.near = cKDTree(rest).query(points, k=NEAREST)
        weights = 1 / (away + 1e-3 * np.ptp(rest, axis=0).max()) ** 2
        self.weights = weights / weights.sum(axis=1, keepdims=True)
        self.skin_arms = arms
        self.arms = (self.weights * arms[self.near]).sum(axis=1).clip(0, 1)
        self.offsets = points[:, None] - rest[self.near]

    def moved(
        self, skin: np.ndarray, turns: np.ndarray, chosen: np.ndarray | None = None
    ) -> tuple[np.ndarray, np.ndarray]:
        """(T, N, 3) where (T, V, 3) skin turned by (T, V, 3, 3) takes the points, and
        (T, N, 3, 3) how it turns them."""
        chosen = slice(None) if chosen is None else chosen
        near, weights = self.near[chosen], self.weights[chosen]
        spun = turns[:, near]
        places = np.einsum("tnkij,nkj->tnki", spun, self.offsets[chosen])
        places = np.einsum("nk,tnki->tni", weights, places + skin[:, near])
        mean = np.einsum("nk,tnkij->tnij", weights, spun)
        return places, _orthogonal(mean)


def _orthogonal(matrices: np.ndarray) -> np.ndarray:
    """The rotations closest to (..., 3, 3) matrices."""
    u, _, vt = np.linalg.svd(matrices)
    u[..., 2] *= np.linalg.det(u @ vt)[..., None]
    return u @ vt


def _between(a: np.ndarray, b: np.ndarray, share: np.ndarray) -> np.ndarray:
    """(T, K, 3, 3) rotations, from one to another by (K,) shares."""
    between = Rotation.from_matrix((b @ np.swapaxes(a, 2, 3)).reshape(-1, 3, 3))
    turns = between.as_rotvec().reshape(*a.shape[:2], 3) * share[None, :, None]
    turns = Rotation.from_rotvec(turns.reshape(-1, 3)).as_matrix()
    return turns.reshape(a.shape) @ a


def _near_arms(rest: np.ndarray, arms: np.ndarray, points: np.ndarray) -> np.ndarray:
    """(N,) weights of points of the trunk: those next to the arms count the most."""
    away = cKDTree(rest[arms > 0.5]).query(points)[0]
    return np.exp(-away / (0.1 * np.ptp(rest, axis=0).max()))


def _rigid(
    a: np.ndarray, b: np.ndarray, weights: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    """The rotation and the move that bring (N, 3) points closest to others."""
    weights = weights / weights.sum()
    before, after = weights @ a, weights @ b
    spread = np.einsum("n,ni,nj->ij", weights, b - after, a - before)
    turn = _orthogonal(spread)
    return turn, after - turn @ before
