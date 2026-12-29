"""A hand that lies on somebody: on the skin and not through it, its palm on what faces it.

Many places of the hand are tried in each frame. What each costs is known from how far its
skin is from that of the other person, and the way through the frames that costs the least is
the one that it takes.
"""

from collections.abc import Callable
from functools import partial

import numpy as np
from scipy.ndimage import (
    binary_closing,
    distance_transform_edt,
    gaussian_filter,
    gaussian_filter1d,
    map_coordinates,
    median_filter,
)

# In meters: the cells in which the distance to the surface is known, how far around it
CELL, NEAR = 0.015, 0.2
WITHIN, MET = 0.4, 0.8  # meters in which the surface is met; share of the directions
# In meters: between the places tried; how far they go in the picture, and in depth, which
# tells less; how deep the skin may be, as clothes and skin give way
APART, ACROSS, ALONG, DEEP = 0.02, 0.08, 0.32, 0.005
# What a place costs, for each meter: in the picture, in depth, as deep as the hand is in the
# other person, as far as it is from them, as far as its palm is, and from frame to frame
IMAGE, DEPTH, INSIDE, AWAY, PALM, JUMP = 1.0, 0.5, 8.0, 4.0, 2.0, 1.5
FACES = 0.04  # as many meters if the palm looks away from what it touches
# As many if it is behind the other person but seen, or before them but not
BEHIND = 0.3
TOUCHES, REACH = 0.05, 0.03  # share of the skin that touches; meters from which it does
QUICK = 40.0  # what the square of a move from frame to frame costs, for it to be slow
POINTS, KEPT, SMOOTH = 250, 400, 2.0


def palm_way(
    wrists: np.ndarray, knuckles: np.ndarray, tips: np.ndarray, turns: np.ndarray
) -> np.ndarray:
    """(T, 3) where the palm looks to: the side to which the fingers bend, over all frames.

    Args:
        wrists, knuckles, tips: (T, 3), (T, F, 3) and (T, F, 3) those of the fingers.
        turns: (T, 3, 3) how the palm turns from a pose to that of each frame.
    """
    middle = knuckles.mean(axis=1)
    along = middle - wrists
    along /= np.linalg.norm(along, axis=1, keepdims=True)
    bent = tips.mean(axis=1) - middle
    bent -= (bent * along).sum(axis=1, keepdims=True) * along
    # The same in the frame of the palm.
    way = np.einsum("tji,tj->ti", turns, bent).sum(axis=0)
    ways = np.einsum("tij,j->ti", turns, way / np.linalg.norm(way))
    ways -= (ways * along).sum(axis=1, keepdims=True) * along
    return ways / np.linalg.norm(ways, axis=1, keepdims=True)


def height_over(points: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """(X, Y, Z) how far the cells of a grid are from the surface of somebody, below 0 inside,
    and (3,) where the grid starts, both in meters, from their (N, 3) points.

    From inside, the surface is met in almost all directions, even if it has holes.
    """
    start = np.quantile(points, 0.001, axis=0) - NEAR
    end = np.quantile(points, 0.999, axis=0) + NEAR
    shape = np.ceil((end - start) / CELL).astype(int) + 1
    index = np.rint((points - start) / CELL).astype(int)
    index = index[((index >= 0) & (index < shape)).all(axis=1)]
    surface = np.zeros(shape, dtype=bool)
    surface[tuple(index.T)] = True
    surface = binary_closing(surface, np.ones((3, 3, 3), dtype=bool))
    met = np.zeros(shape, dtype=np.uint8)
    for way in np.ndindex(3, 3, 3):
        way = np.array(way) - 1
        if not way.any():
            continue
        seen = surface.copy()
        for _ in range(int(WITHIN / CELL / np.linalg.norm(way))):
            seen |= _shifted(seen, way)
        met += seen
    inside = (met >= MET * 26) & ~surface
    # One cell alone tells nothing.
    solid = surface | median_filter(inside.astype(np.uint8), 3).astype(bool)
    # The surface is the outer layer of what is solid: an arm is hardly more than that.
    out = distance_transform_edt(~solid)
    deep = np.maximum(distance_transform_edt(solid) - 1, 0)
    return (out - deep) * CELL, start


def _shifted(cells: np.ndarray, way: np.ndarray) -> np.ndarray:
    """These cells, one step this way."""
    moved = np.zeros_like(cells)
    to = tuple(slice(max(w, 0), n + min(w, 0)) for w, n in zip(way, cells.shape))
    by = tuple(slice(max(-w, 0), n + min(-w, 0)) for w, n in zip(way, cells.shape))
    moved[to] = cells[by]
    return moved


def lie_on(
    skins: list[np.ndarray],
    outs: list[np.ndarray],
    palms: np.ndarray,
    surfaces: list[np.ndarray],
    sight: np.ndarray,
    shown: np.ndarray,
    drawn: Callable[[int, np.ndarray], np.ndarray],
    unit: float,
) -> np.ndarray:
    """(T, 3) how a hand moves to lie on somebody in all of these frames.

    Args:
        skins, outs: (M, 3) and (M, 3) in each frame: the skin of the hand, and the way out.
        palms: (T, 3) where its palm looks to.
        surfaces: (N, 3) in each frame: the points of the other person.
        sight: (T, 3) the way from the camera to the hand.
        shown: (T,) how much of the hand the pictures show, from 0 to 1.
        drawn: Whether the picture of a frame shows this person at (N, 3) points.
        unit: The size of a meter.
    """
    ticks = np.arange(-ALONG, ALONG + APART / 2, APART)
    tried = np.stack(np.meshgrid(ticks, ticks, ticks, indexing="ij"), axis=-1)
    tried = tried.reshape(-1, 3)
    tried = tried[np.linalg.norm(tried, axis=1) <= ALONG]
    places, costs = [], []
    for n, (skin, out) in enumerate(zip(skins, outs)):
        way = sight[n] / np.linalg.norm(sight[n])
        depth = tried @ way
        across = np.linalg.norm(tried - depth[:, None] * way, axis=1)
        within = (across / ACROSS) ** 2 + (depth / ALONG) ** 2 <= 1
        moves = tried[within]
        cost = IMAGE * across[within] + DEPTH * np.abs(depth[within])
        touch = _touch(
            skin,
            out,
            palms[n],
            surfaces[n],
            moves,
            way,
            shown[n],
            partial(drawn, n),
            unit,
        )
        cost = cost + touch
        best = np.argsort(cost)[:KEPT]
        places.append(moves[best])
        costs.append(cost[best])
    # The way through the frames that costs the least.
    total, before = costs[0], []
    for n in range(1, len(places)):
        steps = np.linalg.norm(places[n][:, None] - places[n - 1][None], axis=2)
        each = JUMP * steps + QUICK * steps**2 + total
        before.append(each.argmin(axis=1))
        total = each.min(axis=1) + costs[n]
    index = [int(total.argmin())]
    for links in before[::-1]:
        index.append(int(links[index[-1]]))
    moves = np.array([place[i] for place, i in zip(places, index[::-1])])
    return gaussian_filter1d(moves, SMOOTH, axis=0, mode="nearest") * unit


def _touch(
    skin: np.ndarray,
    out: np.ndarray,
    palm: np.ndarray,
    surface: np.ndarray,
    moves: np.ndarray,
    way: np.ndarray,
    shown: float,
    drawn: Callable[[np.ndarray], np.ndarray],
    unit: float,
) -> np.ndarray:
    """(K,) what each of these (K, 3) moves of the hand costs in how it touches the surface,
    and in how much of the hand is behind it if the picture shows the hand, or before it if the
    picture does not."""
    some = np.linspace(0, len(skin) - 1, min(POINTS, len(skin))).astype(int)
    points, inner = skin[some] / unit, out[some] @ palm > 0.3
    high, start = height_over(surface / unit)
    # The part of the grid that the hand may get to.
    margin = ALONG + 2 * CELL
    low = np.floor((points.min(axis=0) - margin - start) / CELL).astype(int)
    top = np.ceil((points.max(axis=0) + margin - start) / CELL).astype(int)
    low, top = np.maximum(low, 0), np.minimum(top, high.shape)
    if (top - low < 2).any():
        return np.zeros(len(moves))
    high = high[tuple(slice(a, b) for a, b in zip(low, top))]
    start = start + low * CELL
    where = ((points[None] + moves[:, None] - start) / CELL).transpose(2, 0, 1)
    above = map_coordinates(high, where, order=1, mode="nearest")
    lowest = np.quantile(above, TOUCHES, axis=1)
    cost = INSIDE * np.maximum(-lowest - DEEP, 0) + AWAY * np.maximum(lowest, 0)
    cells = np.stack(np.indices(high.shape), axis=-1).reshape(-1, 3)
    behind = np.zeros(len(cells), dtype=bool)
    for step in range(3, int(WITHIN / CELL)):
        nearer = np.rint(cells - step * way).astype(int)
        nearer = np.clip(nearer, 0, np.array(high.shape) - 1)
        behind |= high[tuple(nearer.T)] <= 0
    behind = behind.reshape(high.shape).astype(float)
    behind = map_coordinates(behind, where, order=1, mode="nearest")
    places = (points[None] + moves[:, None]).reshape(-1, 3) * unit
    before = (1 - behind) * ~drawn(places).reshape(behind.shape).astype(bool)
    cost += BEHIND * (shown * behind + (1 - shown) * before).mean(axis=1)
    if inner.any():
        # The way out of the other person, against the way that the palm looks to.
        faced = np.stack(np.gradient(gaussian_filter(high, 1), CELL), axis=-1) @ palm
        faced = np.clip(faced, -1, 1)
        at_palm = above[:, inner]
        cost += PALM * np.minimum(np.abs(at_palm), REACH).mean(axis=1)
        looks = map_coordinates(faced, where[:, :, inner], order=1, mode="nearest")
        close = np.abs(at_palm) < REACH
        looks = (looks * close).sum(axis=1) / np.maximum(close.sum(axis=1), 1)
        cost += FACES * (1 + looks) / 2
    return cost
