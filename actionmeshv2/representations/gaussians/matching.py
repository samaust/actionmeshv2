"""Finds how 3D Gaussians are seen in a picture, by matching renders of them to it.

- ``match_camera``: the camera that sees an asset, known to be seen about from the front;
- ``match_object``: the place, the rotation and the size of another asset, of any
  orientation, for that camera. One picture does not tell a small object from a larger one
  further away: this comes from what it touches, or from its known size.

Pixels where an object is hidden by another one are left out of the comparisons.
"""

import logging
from collections.abc import Callable, Iterable, Sequence
from dataclasses import dataclass

import numpy as np
import torch
from actionmeshv2.representations.gaussians.gaussians import Gaussians, rasterize
from actionmeshv2.video import on_white
from PIL import Image
from scipy.ndimage import gaussian_filter, minimum_filter
from scipy.optimize import least_squares
from scipy.spatial import cKDTree
from scipy.spatial.transform import Rotation

logger = logging.getLogger("actionmeshv2")

PRIOR = 0.05  # weight of the usual values of the camera
MARGIN = 1.2  # side of the windows compared, in sizes of the subject
CAMERA_LEVELS = (96, 3.0), (192, 2.0)  # pixels of the window, blur
# An object of any orientation: rotations compared as they are, then the best of them
# refined, then the best of these in more detail (pixels of the window, blur).
ROTATIONS, COARSE = 768, (40, 1.0)
REFINED, MEDIUM = 24, (64, 1.5)
FINISHED, FINE = 4, (128, 1.5)
RIVAL_ANGLE, RIVAL_COST = 25.0, 1.15  # degrees, and times the best cost, of a rival
MAX_GAIN = 1.6  # of a color, between an asset and the video
SIZE_ERROR = 0.12  # of a size given: where a contact is looked for
NO_CONTACT = 0.25  # gap, in sizes of the object, from which it touches nothing


@dataclass
class Camera:
    """A pinhole camera, OpenCV convention.

    Attributes:
        viewmat: (4, 4) world-to-camera matrix.
        intrinsics: (3, 3), in pixels of the picture.
    """

    viewmat: np.ndarray
    intrinsics: np.ndarray

    def cropped(self, box: tuple[float, float, float], size: int) -> np.ndarray:
        """(3, 3) intrinsics of a square of the picture (left, top, side) resized to
        ``size`` pixels."""
        left, top, side = box
        zoom = size / side
        crop = np.array([[zoom, 0, -zoom * left], [0, zoom, -zoom * top], [0, 0, 1]])
        return crop @ self.intrinsics

    def project(self, points: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """(N, 2) pixels and (N,) depths of (N, 3) points."""
        seen = points @ self.viewmat[:3, :3].T + self.viewmat[:3, 3]
        pixels = seen @ self.intrinsics.T
        return pixels[:, :2] / pixels[:, 2:], seen[:, 2]


@dataclass
class Placement:
    """An object in the scene of a camera.

    Attributes:
        matrix: (4, 4) similarity from the frame of the asset to the scene.
        overlap: Intersection over union of the outlines, rendered and in the picture,
            where nothing hides the object.
        gap: Distance to what it touches, in sizes of the object (negative: inside).
        rivals: Other rotations (3, 3) of the object, in the scene, that match about as
            well: the picture does not tell them apart.
    """

    matrix: np.ndarray
    overlap: float
    gap: float
    rivals: list[np.ndarray]


# ----------------------------------------------------------------------
# Pictures
# ----------------------------------------------------------------------


def seen_from(side: float, up: float = 0.0) -> np.ndarray:
    """(3, 3) axes, right, down and forward as rows, of a camera turned from the front
    (+Z) by degrees to the side (towards +X) and up, looking back at the middle."""
    a, b = np.radians([side, up])
    back = np.array([np.sin(a) * np.cos(b), np.sin(b), np.cos(a) * np.cos(b)])
    right = np.array([np.cos(a), 0.0, -np.sin(a)])
    return np.stack([right, np.cross(right, back), -back])


def render(
    gaussians: Gaussians, viewmat: np.ndarray, intrinsics: np.ndarray, size: int
) -> tuple[np.ndarray, np.ndarray]:
    """(size, size, 3) uint8 render on white, and its (size, size) uint8 alpha."""
    colors, alphas = _rasterized(gaussians, viewmat[None], intrinsics, size)
    image = (colors[0] + 1 - alphas[0]).clamp(0, 1) * 255
    alpha = alphas[0, ..., 0].clamp(0, 1) * 255
    return (
        image.round().byte().cpu().numpy(),
        alpha.round().byte().cpu().numpy(),
    )


def _rasterized(
    gaussians: Gaussians, viewmats: np.ndarray, intrinsics: np.ndarray, size: int
) -> tuple[torch.Tensor, torch.Tensor]:
    """``rasterize`` for (V, 4, 4) arrays and the same (3, 3) intrinsics."""
    device = gaussians.positions.device
    views = torch.from_numpy(np.asarray(viewmats)).float().to(device)
    pixels = torch.from_numpy(intrinsics).float().to(device)
    return rasterize(gaussians, views, pixels.expand(len(views), 3, 3), size)


def _window(alpha: np.ndarray, margin: float = MARGIN) -> tuple[float, float, float]:
    """(left, top, side) of a square around the subject of an (H, W) uint8 mask."""
    rows, columns = (np.flatnonzero((alpha > 0).any(axis=axis)) for axis in (1, 0))
    if not len(rows):
        raise ValueError("a mask is empty: the object is not seen in this frame")
    top, bottom, left, right = rows[0], rows[-1] + 1, columns[0], columns[-1] + 1
    side = np.ceil(max(right - left, bottom - top) * margin)
    left, top = np.round((left + right - side) / 2), np.round((top + bottom - side) / 2)
    return float(left), float(top), float(side)


def _crop(
    image: Image.Image, box: tuple[float, float, float], size: int
) -> Image.Image:
    left, top, side = box
    corners = (left, top, left + side, top + side)
    return image.crop([round(x) for x in corners]).resize((size, size), Image.BOX)


def _extent(gaussians: Gaussians) -> tuple[np.ndarray, float]:
    """(3,) middle and longest side of the box of the Gaussians that are seen."""
    solid = _solid(gaussians)
    low, high = np.quantile(solid, [0.002, 0.998], axis=0)
    return (low + high) / 2, float((high - low).max())


def _length(points: np.ndarray) -> float:
    """Longest dimension of (N, 3) points: along the direction in which they go
    furthest, stray ones aside."""
    directions = Rotation.random(500, rng=np.random.default_rng(0)).as_matrix()[:, 0]
    low, high = np.quantile(points @ directions.T, [0.002, 0.998], axis=0)
    return float((high - low).max())


def _solid(gaussians: Gaussians) -> np.ndarray:
    """(M, 3) centers of the Gaussians that are seen."""
    keep = gaussians.opacities >= 0.1
    return gaussians.positions[keep].double().cpu().numpy()


def _overlap(shown: np.ndarray, target: np.ndarray, visible: np.ndarray) -> float:
    """Intersection over union of two masks, where ``visible``."""
    both = np.stack([shown, target])[:, visible]
    return float(both.all(axis=0).sum() / max(both.any(axis=0).sum(), 1))


def _slopes(
    misfit: Callable[[np.ndarray], np.ndarray], usual: np.ndarray
) -> Callable[[np.ndarray], np.ndarray]:
    """Derivatives of ``misfit`` by differences: renders are rounded, the steps are not
    small."""

    def slopes(params: np.ndarray) -> np.ndarray:
        steps = 0.04 * np.diag(usual)
        changes = [misfit(params + step) - misfit(params - step) for step in steps]
        return np.stack(changes, axis=1) / (2 * 0.04 * usual)

    return slopes


# ----------------------------------------------------------------------
# The camera
# ----------------------------------------------------------------------


def match_camera(
    gaussians: Gaussians,
    frame: Image.Image,
    hidden: np.ndarray | None = None,
    fov: float | None = None,
) -> tuple[Camera, float]:
    """The camera whose render of the Gaussians matches a picture best, and how much the
    outlines overlap (intersection over union). The asset is seen from the front in it,
    but maybe from a little above or below, and from near.

    Args:
        gaussians: The asset, Y-up, its front towards +Z.
        frame: RGBA picture, its alpha the mask of the asset.
        hidden: (H, W) booleans, where something else may hide the asset.
        fov: Degrees that the whole picture of the camera spans horizontally: ``frame``
            has to be this picture, the camera looks at its middle, as it must for a
            scene of several objects. None: ``frame`` may be a crop, and how near the
            camera is comes from the match, which hardly tells: near and wide looks
            like far and narrow.
    """
    middle, height = _extent(gaussians)
    box = _window(np.asarray(frame.getchannel("A")))
    left, top, side = box

    def camera(params: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        # Rotation, shift in the picture, scale, and how near it is.
        axes = Rotation.from_rotvec(params[:3]).as_matrix() @ seen_from(0)
        pixels = side / MARGIN * np.exp(params[5])  # height of the asset
        focal = pixels / params[6]
        distance = height / params[6]
        if known is not None:
            focal, distance = known, known * height / pixels
        place = np.array([left, top]) + side * (0.5 + params[3:5])
        ray = np.array([0, 0, 1.0])
        middle_pixel = place
        if known is not None:
            middle_pixel = np.array(frame.size) / 2
            ray[:2] = (place - middle_pixel) / focal
            ray /= np.linalg.norm(ray)
            axes = _towards(ray) @ axes
        viewmat = np.eye(4)
        viewmat[:3, :3] = axes
        viewmat[:3, 3] = distance * ray - axes @ middle
        intrinsics = np.diag([focal, focal, 1.0])
        intrinsics[:2, 2] = middle_pixel
        return viewmat, intrinsics

    def planes(image: np.ndarray, alpha: np.ndarray) -> np.ndarray:
        # The outline counts as much as the colors, which differ a little.
        return np.dstack([image, 2.0 * alpha]) / 255

    def shown_at(params: np.ndarray, size: int) -> tuple[np.ndarray, np.ndarray]:
        found = Camera(*camera(params))
        return render(gaussians, found.viewmat, found.cropped(box, size), size)

    known = None
    if fov is not None:
        known = frame.width / 2 / np.tan(np.radians(fov) / 2)
    usual_near = 0.4
    params = np.array([0, 0, 0, 0, 0, 0, usual_near])
    usual = np.array([0.35, 0.15, 0.1, 0.1, 0.1, 0.2, 0.3])  # sizes of the unknowns
    bound = np.array([0.6, 0.3, 0.3, 0.3, 0.3, 0.5, 0.39])
    for size, blur in CAMERA_LEVELS:
        crop = _crop(frame, box, size)
        mask = np.asarray(crop.getchannel("A"))
        target = planes(np.asarray(on_white(crop)), mask)
        seen = np.ones((size, size))
        if hidden is not None:
            seen -= np.asarray(_crop(Image.fromarray(hidden), box, size), float)

        def misfit(params: np.ndarray) -> np.ndarray:
            shown = planes(*shown_at(params, size))
            change = (shown - target) * seen[..., None]
            prior = (params - [0, 0, 0, 0, 0, 0, usual_near]) / usual
            change = gaussian_filter(change, (blur, blur, 0)).ravel() / 0.1
            return np.append(change, PRIOR * size * prior)

        params = least_squares(
            misfit,
            params,
            bounds=([*-bound[:6], 0.01], [*bound[:6], 0.79]),
            x_scale=usual,
            jac=_slopes(misfit, usual),
            max_nfev=12,
        ).x
    shown = shown_at(params, size)[1] > 127
    overlap = _overlap(shown, mask > 127, seen > 0.5)
    return Camera(*camera(params)), overlap


def _towards(ray: np.ndarray) -> np.ndarray:
    """(3, 3) smallest rotation from the forward direction (+Z) to a unit one."""
    axis = np.cross([0, 0, 1.0], ray)
    sine = np.linalg.norm(axis)
    angle = np.arctan2(sine, ray[2])
    return Rotation.from_rotvec(axis / max(sine, 1e-12) * angle).as_matrix()


# ----------------------------------------------------------------------
# An object
# ----------------------------------------------------------------------


def match_object(
    gaussians: Gaussians,
    frame: Image.Image,
    camera: Camera,
    others: Gaussians,
    hidden: np.ndarray | None = None,
    size: float | None = None,
    seed: int = 0,
) -> Placement:
    """The place, the rotation and the size of an object in the scene of a camera.

    Args:
        gaussians: The object, in any orientation, place and size.
        frame: RGBA picture, its alpha the mask of the object.
        camera: The camera of the picture (``match_camera``).
        others: What is already in the scene: the object is put at the depth where it
            touches it, on the side the picture shows (in front, or behind).
        hidden: (H, W) booleans, where ``others`` may hide the object.
        size: Longest dimension of the object in the scene, when known: it touches the
            others at about the depth this gives, or is there if it does not (in the
            air). Alone, it is not precise: an error of 1% is 1% of the distance to the
            camera.
        seed: Of the rotations tried.
    """
    mask = np.asarray(frame.getchannel("A"))
    hidden = np.zeros(mask.shape, bool) if hidden is None else hidden
    middle, extent = _extent(gaussians)
    box = _window(mask, 1.6)
    left, top, side = box
    near = _solid(others)
    depth = float(np.median(camera.project(near)[1]))
    into_camera = np.linalg.inv(camera.intrinsics)

    def scale(params: np.ndarray, depth: float) -> float:
        return (
            float(np.exp(params[5])) * side * depth / camera.intrinsics[0, 0] / extent
        )

    def view(params: np.ndarray, base: np.ndarray, depth: float) -> np.ndarray:
        # A small rotation, the middle of the object in the window, and its size in it.
        rotation = Rotation.from_rotvec(params[:3]).as_matrix() @ base
        pixel = [left + side * params[3], top + side * params[4], 1.0]
        # Rather than the object, its distance is scaled: it looks the same.
        out = np.eye(4)
        out[:3, :3] = rotation
        out[:3, 3] = (
            depth * (into_camera @ pixel) / scale(params, depth) - rotation @ middle
        )
        return out

    pictures = {}
    for pixels, _ in (COARSE, MEDIUM, FINE):
        crop = np.asarray(_crop(frame, box, pixels), float) / 255
        covered = _crop(Image.fromarray(hidden), box, pixels)
        pictures[pixels] = crop, 1 - np.asarray(covered, float)

    def compare(views: np.ndarray, level: tuple[int, float]) -> np.ndarray:
        """(V, P) differences between renders and the picture."""
        pixels, blur = level
        crop, seen = pictures[pixels]
        alpha = crop[..., 3:]
        target = crop[..., :3] * alpha
        intrinsics = camera.cropped(box, pixels)
        colors, alphas = _rasterized(gaussians, views, intrinsics, pixels)
        out = []
        for color, shown in zip(colors.cpu().numpy(), alphas.cpu().numpy()):
            # The light is not quite the same: one gain per color.
            weight = seen[..., None] * shown * alpha
            gain = (weight * color * target).sum(axis=(0, 1))
            gain = gain / np.maximum((weight * color**2).sum(axis=(0, 1)), 1e-9)
            gain = np.clip(gain, 1 / MAX_GAIN, MAX_GAIN)
            change = np.dstack([gain * color - target, 1.5 * (shown - alpha)])
            change = change * seen[..., None]
            out.append(gaussian_filter(change, (blur, blur, 0)).ravel() / pixels)
        return np.array(out)

    usual = np.array([0.3, 0.3, 0.3, 0.08, 0.08, 0.2])

    def refine(
        base: np.ndarray,
        params: np.ndarray,
        depth: float,
        level: tuple[int, float],
        steps: int,
    ) -> tuple[float, np.ndarray, np.ndarray]:
        """Cost, rotation and parameters (their own rotation back to none)."""

        def misfit(params: np.ndarray) -> np.ndarray:
            return compare(view(params, base, depth)[None], level)[0]

        def slopes(params: np.ndarray) -> np.ndarray:
            offsets = 0.05 * np.diag(usual)
            views = [
                view(params + s * o, base, depth) for o in offsets for s in (1, -1)
            ]
            changes = compare(np.array(views), level)
            return ((changes[::2] - changes[1::2]) / (0.1 * usual[:, None])).T

        found = least_squares(misfit, params, jac=slopes, x_scale=usual, max_nfev=steps)
        turn = Rotation.from_rotvec(found.x[:3]).as_matrix()
        return 2 * found.cost, turn @ base, np.append(np.zeros(3), found.x[3:])

    # 1. Rotations all around, each of about the size of what is seen of the object.
    rotations = Rotation.random(ROTATIONS, rng=np.random.default_rng(seed)).as_matrix()
    solid = _solid(gaussians) - middle
    solid = solid[np.random.default_rng(seed).permutation(len(solid))[:2000]]
    across = np.ptp(np.einsum("rij,nj->rni", rotations[:, :2], solid), axis=1)
    seen_size = side / 1.6
    starts = np.zeros((ROTATIONS, 6))
    starts[:, 3:5] = 0.5
    starts[:, 5] = np.log(seen_size / side * extent / across.max(axis=1))
    views = np.array([view(p, r, depth) for p, r in zip(starts, rotations)])
    costs = (compare(views, COARSE) ** 2).sum(axis=1)
    order = np.argsort(costs)

    # 2. The best ones refined, then the best of these in more detail.
    kept = _apart(order, rotations, 12.0)[:REFINED]
    found = [refine(rotations[i], starts[i], depth, MEDIUM, 8) for i in kept]
    found.sort(key=lambda x: x[0])
    found = [found[i] for i in _apart(range(len(found)), [f[1] for f in found], 8.0)]
    found = [refine(r, p, depth, FINE, 12) for _, r, p in found[:FINISHED]]
    found.sort(key=lambda x: x[0])
    cost, rotation, params = found[0]

    # 3. The depth, then the rest once more: it changes the perspective a little.
    def placed() -> np.ndarray:
        into_view = scale(params, depth) * view(params, rotation, depth)
        into_view[3, 3] = 1
        return np.linalg.inv(camera.viewmat) @ into_view

    gap, solid = None, _solid(gaussians)
    length = _length(solid)
    for _ in range(2):
        around = None
        if size is not None:
            around = size / (scale(params, depth) * length)
        factor, gap = _touching(
            solid, placed(), camera, near, mask > 127, hidden, box, around
        )
        if around is not None and gap > NO_CONTACT:
            factor = around
        depth *= factor
        cost, rotation, params = refine(rotation, params, depth, FINE, 6)
    if gap > NO_CONTACT and size is None:
        logger.warning(
            f"the object touches nothing (gap: {gap:.1f} times its size): its depth is "
            "a guess, give its size"
        )
    matrix, viewmat = placed(), view(params, rotation, depth)
    shown = render(gaussians, viewmat, camera.cropped(box, FINE[0]), FINE[0])[1] > 127
    crop, seen = pictures[FINE[0]]
    overlap = _overlap(shown, crop[..., 3] > 0.5, seen > 0.5)

    back = camera.viewmat[:3, :3].T
    rivals = [
        back @ r
        for c, r, _ in found[1:]
        if c < RIVAL_COST * cost and _angle(r, rotation) > RIVAL_ANGLE
    ]
    return Placement(matrix, overlap, gap, rivals)


def _angle(a: np.ndarray, b: np.ndarray) -> float:
    """Degrees between two (3, 3) rotations."""
    return float(np.degrees(Rotation.from_matrix(a @ b.T).magnitude()))


def _apart(
    order: Iterable[int], rotations: Sequence[np.ndarray], degrees: float
) -> list[int]:
    """The indices of ``order`` whose rotations are not close to one before."""
    kept: list[int] = []
    for i in order:
        if all(_angle(rotations[i], rotations[j]) > degrees for j in kept):
            kept.append(int(i))
        if len(kept) >= REFINED:
            break
    return kept


def _touching(
    solid: np.ndarray,
    placed: np.ndarray,
    camera: Camera,
    near: np.ndarray,
    visible: np.ndarray,
    hidden: np.ndarray,
    box: tuple[float, float, float],
    around: float | None = None,
) -> tuple[float, float]:
    """The factor of the depth (and of the size) of an object at which it touches others,
    neither in front of what hides it nor behind what it hides, and the gap left between
    them, in sizes of the object.

    Args:
        solid: (M, 3) centers of its Gaussians.
        placed: (4, 4) similarity to the scene, at the depth to change.
        near: (N, 3) centers of the Gaussians of the others.
        visible: (H, W) booleans, where the picture shows the object.
        hidden: (H, W) booleans, where it shows the others.
        around: Only factors close to this one.
    """
    eye = -camera.viewmat[:3, :3].T @ camera.viewmat[:3, 3]
    points = solid @ placed[:3, :3].T + placed[:3, 3]
    middle = (points.min(axis=0) + points.max(axis=0)) / 2
    radius = float(np.linalg.norm(points - middle, axis=1).max())
    # The surface, as a distance from the middle in every direction.
    offsets = points - middle
    surface = np.linalg.norm(offsets, axis=1)
    outer = surface > 0.15 * radius
    tree, surface = cKDTree(offsets[outer] / surface[outer, None]), surface[outer]

    # What is close to the line of sight, and depths of both in a small picture.
    pixels, depths = camera.project(near)
    grid = 48
    left, top, side = box
    cells = np.floor((pixels - [left, top]) / side * grid).astype(int)
    inside = ((cells >= 0) & (cells < grid)).all(axis=1)
    near, cells, depths = near[inside], cells[inside], depths[inside]
    if not len(near):
        if around is not None:
            return around, np.inf
        raise ValueError("the object is far from everything: give its size")
    theirs = np.full((grid, grid), np.inf)
    np.minimum.at(theirs, (cells[:, 1], cells[:, 0]), depths)
    theirs = minimum_filter(theirs, 3)
    pixels, ours_depth = camera.project(points)
    cells = np.floor((pixels - [left, top]) / side * grid).astype(int).clip(0, grid - 1)
    ours = np.full((grid, grid), np.inf)
    np.minimum.at(ours, (cells[:, 1], cells[:, 0]), ours_depth)
    ours = minimum_filter(ours, 3)
    centers = ((np.arange(grid) + 0.5) / grid * side)[:, None]
    rows = (top + centers).astype(int).clip(0, visible.shape[0] - 1)
    columns = (left + centers).astype(int).clip(0, visible.shape[1] - 1).T
    both = np.isfinite(ours) & np.isfinite(theirs)
    front, back = both & visible[rows, columns], both & hidden[rows, columns]

    def gap(factor: float) -> float:
        moved = (near - eye - factor * (middle - eye)) / factor
        distance = np.linalg.norm(moved, axis=1)
        close = distance < 3 * radius
        if not close.any():
            return float(distance.min() - radius) / (2 * radius)
        direction = moved[close] / np.maximum(distance[close, None], 1e-9)
        left_over = distance[close] - surface[tree.query(direction)[1]]
        few = min(5, len(left_over)) - 1  # a stray Gaussian does not count
        return float(np.partition(left_over, few)[few]) / (2 * radius)

    def wrong(factor: float) -> float:
        # Depths on the wrong side of each other, where one hides the other.
        misses = np.zeros((grid, grid))
        with np.errstate(invalid="ignore"):
            misses[front] = (factor * ours - theirs)[front]
            misses[back] = (theirs - factor * ours)[back]
        count = max(int((front | back).sum()), 1)
        return float(np.maximum(misses, 0).sum() / count) / (2 * radius)

    # Every depth around the others.
    now = float(camera.project(middle[None])[1][0])
    reach = 4 * radius
    low = max(depths.min() - reach, 0.05 * now) / now
    high = (depths.max() + reach) / now
    if around is not None:
        low, high = (1 - SIZE_ERROR) * around, (1 + SIZE_ERROR) * around
    factors = np.linspace(low, high, 400)
    gaps = np.array([gap(x) for x in factors])
    costs = np.abs(gaps) + 2 * np.array([wrong(x) for x in factors])
    best = int(costs.argmin())
    return float(factors[best]), float(gaps[best])
