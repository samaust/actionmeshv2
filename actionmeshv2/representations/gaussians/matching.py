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
from scipy.ndimage import (
    binary_erosion,
    distance_transform_edt,
    gaussian_filter,
    gaussian_filter1d,
    minimum_filter,
)
from scipy.optimize import least_squares
from scipy.spatial import cKDTree
from scipy.spatial.transform import Rotation

logger = logging.getLogger("actionmeshv2")

PRIOR = 0.05  # weight of the usual values of the camera
MAX_DRAWN = 10_000_000  # Gaussians drawn at a time, over all views
MARGIN = 1.2  # side of the windows compared, in sizes of the subject
CAMERA_LEVELS = (96, 3.0), (192, 2.0)  # pixels of the window, blur
# An object of any orientation: rotations compared as they are, then the best of them
# refined, then the best of these in more detail (pixels of the window, blur).
ROTATIONS, COARSE = 768, (40, 1.0)
REFINED, MEDIUM = 24, (64, 1.5)
FINISHED, FINE = 4, (128, 1.5)
OBJECT_MARGIN = 1.6  # side of the window around an object, in sizes of it
RIVAL_ANGLE, RIVAL_COST = 25.0, 1.15  # degrees, and times the best cost, of a rival
UNSURE = (
    0.15  # of the size of an object: gap between its mask and that of what hides it
)
MAX_GAIN = 1.6  # of a color, between an asset and the video
MAX_LIGHT, EVEN_LIGHT = 2.0, 0.01  # change of light over an object, and how unusual
SIZE_ERROR = 0.12  # of a size given: where a contact is looked for
CONTACT = 0.05  # gap, in sizes of the object, below which something is against it
INSIDE, WRONG_SIDE = 0.4, 6.0  # what costs a depth: things inside, or on the wrong side
EDGE = 1  # pixels at the outline of an object whose color is a mixture
# Details on an object: blur in pixels of the picture, what is around them in sizes of
# the object, and the most that one counts (logarithm of a color)
DETAIL, AROUND_DETAIL, MAX_DETAIL = 0.8, 0.05, 0.6
HUE, LEAST_MARK = (
    0.15,
    0.02,
)  # weight of the marks of another hue beside them, and noise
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
    parts = [
        rasterize(gaussians, part, pixels.expand(len(part), 3, 3), size)
        for part in views.split(max(1, MAX_DRAWN // len(gaussians)))
    ]
    colors, alphas = zip(*parts)
    return torch.cat(colors), torch.cat(alphas)


def _relit(
    colors: torch.Tensor, target: torch.Tensor, weights: torch.Tensor
) -> torch.Tensor:
    """(V, S, S, 3) renders of an object in the light of a picture: its colors hold the
    light under which it was captured, and turn with it. The light is taken as smooth
    (a gain per color, then one for all that changes slowly over the object), so that
    what is drawn on the object still counts.

    Args:
        target: (S, S, 3) the picture.
        weights: (V, S, S, 1) of the pixels, to find the light.
    """
    gains = (weights * colors * target).sum(dim=(1, 2), keepdim=True)
    gains = gains / (weights * colors**2).sum(dim=(1, 2), keepdim=True).clamp(min=1e-9)
    colors = gains.clamp(1 / MAX_GAIN, MAX_GAIN) * colors

    size = colors.shape[1]
    line = (torch.arange(size).to(colors) + 0.5) / size * 2 - 1
    y, x = torch.meshgrid(OBJECT_MARGIN * line, OBJECT_MARGIN * line, indexing="ij")
    basis = torch.stack([torch.ones_like(x), x, y, x * x, x * y, y * y], dim=2)
    bright = (weights * colors**2).sum(dim=3)
    products = torch.einsum("vij,ija,ijb->vab", bright, basis, basis)
    both = torch.einsum("vijc,ijc,ija->va", weights * colors, target, basis)
    # Rather no change: a gain of 1 everywhere.
    even = torch.eye(6).to(colors)[0]
    total = products[:, 0, 0, None, None].clamp(min=1e-6)
    products = products + EVEN_LIGHT * total * torch.eye(6).to(colors)
    both = both + EVEN_LIGHT * total[..., 0] * even
    light = torch.linalg.solve(products, both) @ basis.flatten(0, 1).T
    light = light.view(-1, size, size, 1).clamp(1 / MAX_LIGHT, MAX_LIGHT)
    return light * colors


def _marks(
    colors: torch.Tensor, main: torch.Tensor, inside: torch.Tensor
) -> torch.Tensor:
    """(V, S, S, 3) what is drawn on an object, from its colors: light makes its main
    color brighter or darker, what is of another hue is a mark.

    Args:
        main: (3,) its main color.
        inside: (V, S, S, 1) the pixels to use, 0 or 1.
    """
    main = main / main.norm().clamp(min=1e-6)
    marks = colors - (colors @ main)[..., None] * main
    count = inside.sum(dim=(1, 2), keepdim=True).clamp(min=1)
    # A cast over all of it is no mark.
    return (marks - (marks * inside).sum(dim=(1, 2), keepdim=True) / count) * inside


def _details(colors: torch.Tensor, inside: torch.Tensor) -> torch.Tensor:
    """(V, S, S, 2) lines and letters on an object, from its colors: how much brighter,
    and how much redder, than around it. Light and shade change slowly over it.

    Args:
        inside: (V, S, S, 1) the pixels to use, 0 or 1.
    """
    logs = torch.log(colors.clamp(min=0) + 0.05)
    redder = 0.4 * (logs[..., 0] - logs[..., 2])
    logs = _blurred(torch.stack([logs.mean(dim=3), redder], dim=3), DETAIL)
    wide = AROUND_DETAIL * colors.shape[1] / OBJECT_MARGIN
    around = _blurred(logs * inside, wide) / _blurred(inside, wide).clamp(min=0.02)
    return ((logs - around) * inside).clamp(-MAX_DETAIL, MAX_DETAIL)


def _blurred(images: torch.Tensor, sigma: float) -> torch.Tensor:
    """(V, S, S, C) images through a Gaussian filter."""
    radius = int(4 * sigma + 0.5)
    offsets = torch.arange(-radius, radius + 1).to(images)
    kernel = torch.exp(-0.5 * (offsets / sigma) ** 2)
    kernel = kernel / kernel.sum()
    views, size, _, channels = images.shape
    out = images.permute(0, 3, 1, 2).reshape(-1, 1, size, size)
    pad = torch.nn.functional.pad(out, [radius] * 4, mode="replicate")
    out = torch.nn.functional.conv2d(pad, kernel[None, None, None])
    out = torch.nn.functional.conv2d(out, kernel[None, None, :, None])
    return out.view(views, channels, size, size).permute(0, 2, 3, 1)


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


def _gap(mask: np.ndarray, hidden: np.ndarray, width: float) -> np.ndarray:
    """(H, W) booleans, the pixels in neither of two masks but close to both: masks
    leave out some of the fingers around what a hand holds."""
    if not hidden.any():
        return np.zeros_like(mask)
    near = distance_transform_edt(~mask) < width
    return near & (distance_transform_edt(~hidden) < width) & ~mask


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


class Matcher:
    """Compares renders of an object, of any rotation, place and size, to a picture of it.

    A view is a (3, 3) rotation to the camera, (6,) parameters, and a depth. The
    parameters are a small rotation vector added to it, the middle of the object in the
    window around it (from 0 to 1), and the logarithm of its size there.

    Args:
        gaussians: The object, in a frame of its own.
        frame: RGBA picture, its alpha the mask of the object.
        camera: The camera of the picture.
        hidden: (H, W) booleans, where something else may hide the object.
    """

    usual = np.array([0.3, 0.3, 0.3, 0.08, 0.08, 0.2])  # sizes of the parameters

    def __init__(
        self,
        gaussians: Gaussians,
        frame: Image.Image,
        camera: Camera,
        hidden: np.ndarray | None = None,
    ):
        self.gaussians, self.camera = gaussians, camera
        self.middle, self.extent = _extent(gaussians)
        self.solid = _solid(gaussians)
        mask = np.asarray(frame.getchannel("A"))
        self.box = _window(mask, OBJECT_MARGIN)
        self.seen_size = self.box[2] / OBJECT_MARGIN
        seen = np.ones(mask.shape, bool)
        if hidden is not None:
            seen = ~hidden & ~_gap(mask > 127, hidden, UNSURE * self.seen_size)
        self._pictures = {
            size: (
                np.asarray(_crop(frame, self.box, size), float) / 255,
                # Nothing is known outside of the picture either.
                np.asarray(_crop(Image.fromarray(seen), self.box, size), float),
            )
            for size, _ in (COARSE, MEDIUM, FINE)
        }

    def scale(self, params: np.ndarray, depth: float) -> float:
        """Size of the object in the scene, in units of its own frame."""
        side = self.box[2] * depth / self.camera.intrinsics[0, 0]
        return float(np.exp(params[5])) * side / self.extent

    def center(self, params: np.ndarray) -> np.ndarray:
        """(2,) pixels of the middle of the object."""
        return np.array(self.box[:2]) + self.box[2] * params[3:5]

    def starts(
        self, rotations: np.ndarray, depth: float, scale: float | None = None
    ) -> np.ndarray:
        """(R, 6) parameters to start from: an object of the size of what is seen of it,
        or of a known ``scale``."""
        out = np.zeros((len(rotations), 6))
        out[:, 3:5] = 0.5
        if scale is not None:
            out[:, 5] = np.log(scale / self.scale(out[0], depth))
            return out
        few = np.random.default_rng(0).permutation(len(self.solid))[:2000]
        points = self.solid[few] - self.middle
        across = np.ptp(np.einsum("rij,nj->rni", rotations[:, :2], points), axis=1)
        side = self.box[2]
        out[:, 5] = np.log(self.seen_size / side * self.extent / across.max(axis=1))
        return out

    def view(self, base: np.ndarray, params: np.ndarray, depth: float) -> np.ndarray:
        """(4, 4) world-to-camera matrix of a render: rather than the object, its
        distance is scaled, which looks the same."""
        rotation = Rotation.from_rotvec(params[:3]).as_matrix() @ base
        ray = np.linalg.solve(
            self.camera.intrinsics, np.append(self.center(params), 1.0)
        )
        out = np.eye(4)
        out[:3, :3] = rotation
        out[:3, 3] = depth * ray / self.scale(params, depth) - rotation @ self.middle
        return out

    def matrix(self, base: np.ndarray, params: np.ndarray, depth: float) -> np.ndarray:
        """(4, 4) similarity from the frame of the object to the scene."""
        into_view = self.scale(params, depth) * self.view(base, params, depth)
        into_view[3, 3] = 1
        return np.linalg.inv(self.camera.viewmat) @ into_view

    def compare(self, views: np.ndarray, level: tuple[int, float]) -> np.ndarray:
        """(V, P) differences between renders at (V, 4, 4) views and the picture."""
        size, blur = level
        intrinsics = self.camera.cropped(self.box, size)
        colors, alphas = _rasterized(self.gaussians, views, intrinsics, size)
        crop, seen = (torch.from_numpy(x).to(colors) for x in self._pictures[size])
        seen, alpha = seen[..., None], crop[..., 3:]
        target = crop[..., :3] * alpha
        colors = _relit(colors, target, seen * alphas * alpha)
        change = torch.cat([colors - target, 1.5 * (alphas - alpha)], dim=3) * seen
        change = _blurred(change, blur) / size
        return change.flatten(1).double().cpu().numpy()

    def compare_marks(self, views: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """How renders at (V, 4, 4) views differ from the picture, whatever the light:
        (V,) in their outlines, as in ``compare``, and (V,) in what is drawn on the
        object, on average over it (variances of colors). A shiny object looks lit in
        the same way however it turns: only its marks tell that it does."""
        size, blur = MEDIUM
        intrinsics = self.camera.cropped(self.box, size)
        colors, alphas = _rasterized(self.gaussians, views, intrinsics, size)
        crop, seen = (torch.from_numpy(x).to(colors) for x in self._pictures[size])
        seen, alpha = seen[..., None], crop[..., 3:]
        change = _blurred(1.5 * (alphas - alpha) * seen, blur) / size
        outlines = (change**2).sum(dim=(1, 2, 3))

        both = torch.minimum(alphas, alpha * seen).permute(0, 3, 1, 2)
        least = -torch.nn.functional.max_pool2d(-both, 2 * EDGE + 1, 1, EDGE)
        inside = (least > 0.9).to(colors).permute(0, 2, 3, 1)
        sure = alpha[..., 0] * seen[..., 0] > 0.9
        if not sure.any():
            return outlines.double().cpu().numpy(), np.zeros(len(views))
        target = crop[..., :3]
        shown = _marks(
            target.expand(len(views), -1, -1, -1), target[sure].median(0)[0], inside
        )
        colors = colors / alphas.clamp(min=0.05)
        pixels = colors[inside[..., 0] > 0]
        main = pixels.median(dim=0)[0] if len(pixels) else target.new_ones(3)
        marks = _marks(colors, main, inside)
        shown, marks = _blurred(shown, blur / 2), _blurred(marks, blur / 2)
        gains = (shown * marks).sum(dim=(1, 2, 3), keepdim=True)
        gains = gains / (marks**2).sum(dim=(1, 2, 3), keepdim=True).clamp(min=1e-9)
        change = shown - gains.clamp(1 / MAX_LIGHT, MAX_LIGHT) * marks
        count = inside.sum(dim=(1, 2, 3)).clamp(min=0.01 * size**2)
        return (
            outlines.double().cpu().numpy(),
            ((change**2).sum(dim=(1, 2, 3)) / count).double().cpu().numpy(),
        )

    def compare_details(self, views: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """As ``compare_marks``, but from the lines and letters on the object, also those
        of the same hue as the rest (the seams of a ball): 1 minus their correlation."""
        size, blur = MEDIUM
        intrinsics = self.camera.cropped(self.box, size)
        colors, alphas = _rasterized(self.gaussians, views, intrinsics, size)
        crop, seen = (torch.from_numpy(x).to(colors) for x in self._pictures[size])
        seen, alpha = seen[..., None], crop[..., 3:]
        change = _blurred(1.5 * (alphas - alpha) * seen, blur) / size
        outlines = (change**2).sum(dim=(1, 2, 3))

        both = torch.minimum(alphas, alpha * seen).permute(0, 3, 1, 2)
        edge = EDGE + 1
        least = -torch.nn.functional.max_pool2d(-both, 2 * edge + 1, 1, edge)
        inside = (least > 0.9).to(colors).permute(0, 2, 3, 1)
        target = crop[..., :3].expand(len(views), -1, -1, -1)
        colors = colors / alphas.clamp(min=0.05)
        a, b = _details(target, inside), _details(colors, inside)
        sizes = (a**2).sum(dim=(1, 2, 3)) * (b**2).sum(dim=(1, 2, 3))
        apart = 1 - (a * b).sum(dim=(1, 2, 3)) / (sizes + 1e-9).sqrt()
        return outlines.double().cpu().numpy(), apart.double().cpu().numpy()

    def refine(
        self,
        base: np.ndarray,
        params: np.ndarray,
        depth: float,
        level: tuple[int, float],
        steps: int,
    ) -> tuple[float, np.ndarray, np.ndarray]:
        """The closest view to the picture around one: its cost, its rotation, and its
        parameters (without a rotation of their own)."""

        def misfit(params: np.ndarray) -> np.ndarray:
            return self.compare(self.view(base, params, depth)[None], level)[0]

        def slopes(params: np.ndarray) -> np.ndarray:
            offsets = 0.05 * np.diag(self.usual)
            views = [
                self.view(base, params + sign * offset, depth)
                for offset in offsets
                for sign in (1, -1)
            ]
            changes = self.compare(np.array(views), level)
            return ((changes[::2] - changes[1::2]) / (0.1 * self.usual[:, None])).T

        found = least_squares(
            misfit, params, jac=slopes, x_scale=self.usual, max_nfev=steps
        )
        turn = Rotation.from_rotvec(found.x[:3]).as_matrix()
        return 2 * found.cost, turn @ base, np.append(np.zeros(3), found.x[3:])

    def search(
        self,
        depth: float,
        scale: float | None = None,
        count: int = REFINED,
        others: Sequence[np.ndarray] = (),
        seed: int = 0,
    ) -> list[tuple[float, np.ndarray, np.ndarray]]:
        """The rotations that match best, all of them tried, as ``refine`` gives them
        (in ``MEDIUM`` detail), the best first, no two alike.

        Args:
            depth: Of the object, about.
            scale: Of the object in the scene, when known.
            count: Of the rotations refined.
            others: More (3, 3) rotations to refine.
            seed: Of the rotations tried.
        """
        rng = np.random.default_rng(seed)
        rotations = Rotation.random(ROTATIONS, rng=rng).as_matrix()
        starts = self.starts(rotations, depth, scale)
        views = np.array([self.view(r, p, depth) for r, p in zip(rotations, starts)])
        costs = (self.compare(views, COARSE) ** 2).sum(axis=1)
        kept = _apart(np.argsort(costs), rotations, 12.0)[:count]
        chosen = [*others, *rotations[kept]]
        starts = self.starts(np.array(chosen), depth, scale)
        found = [self.refine(r, p, depth, MEDIUM, 8) for r, p in zip(chosen, starts)]
        found.sort(key=lambda x: x[0])
        return [found[i] for i in _apart(range(len(found)), [f[1] for f in found], 8.0)]

    def overlap(self, base: np.ndarray, params: np.ndarray, depth: float) -> float:
        """Intersection over union of the outlines, where nothing hides the object."""
        size, _ = FINE
        intrinsics = self.camera.cropped(self.box, size)
        shown = render(
            self.gaussians, self.view(base, params, depth), intrinsics, size
        )[1]
        crop, seen = self._pictures[size]
        return _overlap(shown > 127, crop[..., 3] > 0.5, seen > 0.5)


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
    matcher = Matcher(gaussians, frame, camera, hidden)
    near = _solid(others)
    depth = float(np.median(camera.project(near)[1]))

    # 1. The rotation, among all; the best ones again in more detail.
    found = [
        matcher.refine(rotation, params, depth, FINE, 12)
        for _, rotation, params in matcher.search(depth, seed=seed)[:FINISHED]
    ]
    found.sort(key=lambda x: x[0])
    cost, rotation, params = found[0]

    # 2. The depth, then the rest once more: it changes the perspective a little.
    length = _length(matcher.solid)
    for _ in range(2):
        around = None
        if size is not None:
            around = size / (matcher.scale(params, depth) * length)
        factor, gap = _touching(
            matcher.solid,
            matcher.matrix(rotation, params, depth),
            camera,
            near,
            mask > 127,
            hidden,
            matcher.box,
            around,
        )
        if around is not None and gap > NO_CONTACT:
            factor = around
        depth *= factor
        cost, rotation, params = matcher.refine(rotation, params, depth, FINE, 6)
    if gap > NO_CONTACT and size is None:
        logger.warning(
            f"the object touches nothing (gap: {gap:.1f} times its size): its depth is "
            "a guess, give its size"
        )
    back = camera.viewmat[:3, :3].T
    rivals = [
        back @ r
        for c, r, _ in found[1:]
        if c < RIVAL_COST * cost and _angle(r, rotation) > RIVAL_ANGLE
    ]
    return Placement(
        matcher.matrix(rotation, params, depth),
        matcher.overlap(rotation, params, depth),
        gap,
        rivals,
    )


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
    """The factor of the depth (and of the size) of an object at which the others are the
    most against it, neither in front of what hides it nor behind what it hides, and the
    gap left between them, in sizes of the object (negative: inside).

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
    # Where one hides the other for sure: not at the edges.
    both = np.isfinite(ours) & np.isfinite(theirs)
    front = both & binary_erosion(visible[rows, columns])
    back = both & binary_erosion(hidden[rows, columns])
    back &= binary_erosion(np.isfinite(ours), iterations=2)

    def gaps(factor: float) -> np.ndarray:
        """Distances of the others to the surface (negative: inside), in sizes."""
        moved = (near - eye - factor * (middle - eye)) / factor
        distance = np.linalg.norm(moved, axis=1)
        close = distance < 3 * radius
        if not close.any():
            return np.array([(distance.min() - radius) / (2 * radius)])
        direction = moved[close] / np.maximum(distance[close, None], 1e-9)
        around = surface[tree.query(direction, k=min(4, len(surface)))[1]]
        return (distance[close] - around.reshape(len(direction), -1).mean(axis=1)) / (
            2 * radius
        )

    def wrong(factor: float) -> float:
        """Share of the picture where the one that hides the other is behind it."""
        ahead = (factor * ours[front] - theirs[front]) / (2 * radius)
        behind = (theirs[back] - factor * ours[back]) / (2 * radius)
        misses = np.concatenate([ahead, behind]) / CONTACT
        return float(np.clip(misses, 0, 1).mean()) if len(misses) else 0.0

    # Every depth around the others.
    now = float(camera.project(middle[None])[1][0])
    reach = 4 * radius
    low = max(depths.min() - reach, 0.05 * now) / now
    high = (depths.max() + reach) / now
    if around is not None:
        low, high = (1 - SIZE_ERROR) * around, (1 + SIZE_ERROR) * around
    factors = np.linspace(low, high, 400)
    all_gaps = [gaps(x) for x in factors]
    # A stray Gaussian does not count.
    nearest = np.array([np.sort(x)[: min(5, len(x))][-1] for x in all_gaps])
    # Held, as much as possible of the others is against it, and little inside: hands
    # close around it, and splats are not exact. The first contact is often a wrong one.
    against = np.array([(np.abs(x) < CONTACT).sum() for x in all_gaps], float)
    deep = np.array([np.clip(-x / CONTACT - 1, 0, 2).sum() / 2 for x in all_gaps])
    costs = np.abs(nearest)
    if against.max() >= 5:
        costs = (INSIDE * deep - against) / against.max()
    costs = costs + WRONG_SIDE * np.array([wrong(x) for x in factors])
    best = int(gaussian_filter1d(costs, 1.0, mode="nearest").argmin())
    return float(factors[best]), float(nearest[best])
