"""Where a hand is in a picture, by its color, if it comes out of a sleeve.

The outline of a person does not tell where a hand is in front of the clothes. Its color does:
that which is under the hand of a model of the body, about in place, and seldom around it.
"""

import numpy as np
from actionmeshv2.representations.gaussians.bodies import BodyMotion
from actionmeshv2.representations.gaussians.hands import Hand
from scipy import ndimage
from scipy.spatial import cKDTree

# How far around a hand to look, in sizes of it, and up to where it may be; from where on it
# is something else, and how far inside its outline it is sure
AROUND, FAR, OUT, IN = 1.6, (0.6, 0.4, 0.25), 0.12, 0.04
NEAR = 0.25  # how much less likely it is away from the model of the body
ROUNDS = 3
# Tones: from where on, steps and how many of them, see ``tone``
LOW, STEP, STEPS = (
    np.array([-0.3, -0.9, -4]),
    np.array([0.05, 0.075, 0.3]),
    (24, 24, 14),
)
RARE = 1e-5  # share of the pixels that every tone has at least
REDDER = 0.06  # than green, all skins are
# Share of the forearm of the color of the hand, at most: it is bare otherwise; and share of
# the frames where it may seem so
SLEEVE, SLEEVES = 0.5, 0.25
BESIDE = 0.15  # how far most of it may be from that of the model
SMALLEST, LARGEST = 0.4, 1.8  # sizes that it may have, those of the model
LEAST, KNOWN = 3, 0.1  # frames, and share of them, that show it


def tone(colors: np.ndarray) -> np.ndarray:
    """(..., 3) how red and how blue colors are beside green, and how bright, in
    logarithms."""
    logs = np.log(colors + 0.02)
    red, green, blue = logs[..., 0], logs[..., 1], logs[..., 2]
    return np.stack([red - green, blue - green, logs.mean(axis=-1)], axis=-1)


def bare_hand(
    body: BodyMotion,
    hand: Hand,
    pixels: np.ndarray,
    pictures: list[np.ndarray],
    masks: list[np.ndarray],
) -> list[np.ndarray | None] | None:
    """(T,) masks of a hand, None where its color does not tell it, or for all of them.

    Args:
        pixels: (T, V, 2) where the skin of the body is in each picture.
        pictures: (T,) (H, W, 3) between 0 and 255.
        masks: (T,) (H, W) booleans, the person in each.
    """
    whole = hand.weights.sum(axis=1)
    own = whole > 0.5
    looks = [
        _look(spots, own, body.arms > 0.5, picture, mask)
        for spots, picture, mask in zip(pixels, pictures, masks, strict=True)
    ]
    some = [look for look in looks if look is not None]
    if not some:
        return None
    cells, away, rest = (np.concatenate([x[k] for x in some]) for k in (1, 2, 3))
    even = np.concatenate([np.full(len(x[0]), 1 / len(x[0])) for x in some])
    index = tuple(cells.T)
    like = ((away < IN) & (away < rest)).astype(float)
    other = (away > OUT).astype(float)
    for _ in range(ROUNDS + 1):
        ratio = _shares(index, even * like) / _shares(index, even * other)
        like = 1 / (1 + ratio[index] ** -2 * np.exp((away / NEAR) ** 2))
        other = 1 - like
        like[away > FAR[0]] = 0

    # No sleeve: what is around a hand has its color then, only darker or brighter.
    bare = [
        (ratio[tuple(cells[forearm].T)] > 1).mean() > SLEEVE
        for _, cells, _, _, forearm, *_ in some
        if forearm.sum() > 20
    ]
    if np.mean(bare or [0]) > SLEEVES:
        return None

    out: list[np.ndarray | None] = []
    for look, mask in zip(looks, masks, strict=True):
        out.append(None if look is None else _found(*look, ratio, mask.shape))
    if sum(x is not None for x in out) < max(LEAST, KNOWN * len(out)):
        return None
    return out


def _look(
    spots: np.ndarray,
    own: np.ndarray,
    arm: np.ndarray,
    picture: np.ndarray,
    mask: np.ndarray,
) -> tuple | None:
    """The pixels of a person around a hand: (N, 2) where, (N, 3) their tones, how far from
    the hand and from the rest of the body, both in sizes of it; which are on the forearm,
    how red they are, and how many it covers."""
    height, width = mask.shape
    size = np.ptp(spots[own], axis=0).max()
    middle = spots[own].mean(axis=0)
    x0, y0 = np.maximum((middle - AROUND * size).astype(int), 0)
    x1, y1 = np.maximum((middle + AROUND * size).astype(int) + 1, 0)
    ys, xs = np.nonzero(mask[y0:y1, x0:x1])
    if len(xs) < 20:
        return None
    where = np.column_stack([xs + x0, ys + y0])
    tones = tone(picture[where[:, 1], where[:, 0]] / 255)
    cells = np.round((tones - LOW) / STEP).astype(int).clip(0, np.array(STEPS) - 1)
    away = cKDTree(spots[own]).query(where)[0] / size
    rest = cKDTree(spots[~own]).query(where)[0] / size
    near = arm & ~own & (np.linalg.norm(spots - middle, axis=1) < 1.2 * size)
    forearm = np.zeros(len(where), bool)
    if near.any():
        forearm = cKDTree(spots[near]).query(where)[0] < IN * size
    covered = len(np.unique(np.round(spots[own]).astype(int) // 2, axis=0)) * 4
    return where, cells, away, rest, forearm & (away > OUT), tones[:, 0], covered


def _shares(index: tuple[np.ndarray, ...], weights: np.ndarray) -> np.ndarray:
    counts = np.zeros(STEPS)
    np.add.at(counts, index, weights)
    counts = ndimage.gaussian_filter(counts, 1)
    return counts / max(counts.sum(), 1e-12) + RARE


def _found(
    where: np.ndarray,
    cells: np.ndarray,
    away: np.ndarray,
    rest: np.ndarray,
    forearm: np.ndarray,
    red: np.ndarray,
    covered: int,
    ratio: np.ndarray,
    shape: tuple[int, int],
) -> np.ndarray | None:
    """The mask of a hand in a picture, from what ``_look`` tells, and how much more often
    each tone is on the hand than around it."""
    like = ratio[tuple(cells.T)] > 1
    if forearm.sum() > 20 and like[forearm].mean() > SLEEVE:
        return None
    weights = np.exp(-((away / NEAR) ** 2))
    # A face behind it may be next to it, and of its color: nearer to the model then.
    for far in FAR:
        mask = np.zeros(shape, bool)
        some = where[like & (away < far)]
        mask[some[:, 1], some[:, 0]] = True
        mask = ndimage.binary_opening(ndimage.binary_closing(mask))
        labels, count = ndimage.label(mask)
        if count == 0:
            return None
        # The part that is where the hand of the body is.
        own = labels[where[:, 1], where[:, 0]]
        near = np.bincount(own, weights, count + 1)
        near[0] = 0
        kept = own == near.argmax()
        if kept.sum() < LARGEST * covered:
            break
    else:
        return None
    if kept.sum() < SMALLEST * covered:
        return None
    if np.median(red[kept]) < REDDER or np.median(away[kept]) > BESIDE:
        return None
    return labels == near.argmax()
