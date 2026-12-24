"""Makes the head of skinned Gaussians follow the face of the video, with landmarks.

ActionMeshV2 has a handful of nodes on a head seen in full length, and sees it in a few
patches of the video: the head turns by the wrong angle, its lower part behind the upper
one, and the expression stays that of the first frame. Here facial landmarks (MediaPipe,
478 points) give the head's rotation and the shape of the mouth instead:

1. the landmarks are placed on the Gaussians, triangulated from renders of the head;
2. at every frame of the video, those that expressions leave in place give the head's
   rotation, and what is left at the others is the expression;
3. the head turns as one solid piece, and the neck, moved by the nodes, by a part of what
   this corrects; a few points move the lips and the jaw.

Everything is relative to the first frame, where nothing moves. The face need not be seen
there, only on the asset, from any side, and at some frame: the camera of the first frame is
then found by matching a render of the asset to it. At frames without a face (turned away,
hidden), the head is moved by the nodes, corrected as at the frames around with one.
"""

import logging
import os
from collections.abc import Callable
from dataclasses import dataclass

import numpy as np
import torch
from actionmeshv2.models.layers import fetch_weights
from actionmeshv2.representations.gaussians.gaussians import (
    _quaternion_multiply,
    Gaussians,
    rasterize,
)
from actionmeshv2.representations.gaussians.skinning import _quaternions
from actionmeshv2.video import on_white
from PIL import Image
from scipy.ndimage import gaussian_filter, gaussian_filter1d
from scipy.optimize import least_squares
from scipy.spatial.transform import Rotation

logger: logging.Logger = logging.getLogger("actionmeshv2")

WEIGHTS = "litert-community/MediaPipe-FaceLandmarker"
WEIGHTS_FILE = "face_landmarker.task"
NUM_LANDMARKS = 468  # those of the face, without the irises

# Landmarks, by their index in MediaPipe's face mesh
FOREHEAD, CHIN = 10, 152
EYES = 33, 263  # outer corners
SIDES = 234, 454  # in front of the ears
# Expressions leave these in place (nearly): they give the head's rotation
STABLE = [
    *(33, 133, 263, 362, 168, 6, 197, 195, 5, 4, 1, 10, 151, 9, 8, 109, 338, 67, 297),
    *(21, 251, 54, 284, 103, 332, 127, 356, 234, 454, 93, 323, 98, 327, 2),
]
CORNERS = 61, 291  # of the mouth
UPPER_LIP = [
    *(185, 40, 39, 37, 0, 267, 269, 270, 409),
    *(191, 80, 81, 82, 13, 312, 311, 310, 415),
]
LOWER_LIP = [
    *(146, 91, 181, 84, 17, 314, 405, 321, 375),
    *(95, 88, 178, 87, 14, 317, 402, 318, 324),
]
INNER_LIPS = [13, 82, 312], [14, 87, 317]  # facing each other
LOWER_FACE = [152, 148, 377, 176, 400, 172, 397, 136, 365, 150, 379]  # chin and jaw
# These move the Gaussians
MOVING = [*CORNERS, 13, 82, 312, 14, 87, 317, 152, 148, 377, 172, 397, 136, 365]
# These hold the rest of the face while the points above move
FIXED = [
    *(33, 133, 263, 362, 168, 6, 1, 2, 98, 327, 4, 5, 164, 107, 336, 105, 334, 10),
    *(127, 356, 234, 454, 54, 284),
]

# Sides of the asset where its face is looked for, in degrees from the front
SIDES_AROUND = 0, 45, -45, 90, -90, 135, -135, 180
# Renders that give the landmarks their place: degrees to the side and up, first from the
# side where the face was found, then from its own front
FIRST_VIEWS = [(x, 0) for x in range(-45, 46, 15)]
VIEWS = [(-50, 0), (-35, 0), (-20, 0), (0, 0), (20, 0), (35, 0), (50, 0)]
VIEWS += [(-25, 15), (0, 18), (25, 15), (-25, -15), (0, -18), (25, -15)]
RENDER_SIZE = 640
MAX_TURN = 70.0  # degrees: past this angle to the camera, landmarks are guesses
# Degrees to the camera: past the first angle, the landmarks of a foreshortened face count
# less and less, down to not at all past the second
STEEP_MOUTH = 42.0, 50.0
STEEP_HEAD = 52.0, 66.0
# Degrees between the head turned by the nodes and by the face, past which the latter is
# taken for a false one (on the back of the head, a hand...)
MAX_SURPRISE = 60.0
MAX_MISMATCH = 0.12  # of the landmarks on the asset between renders, as below
MAX_FIT_ERROR = 0.12  # of the rotation, in distances between the eyes
# Pixels between the eyes in the video: the expression is not read below the first, and
# is in full above the second (the noise of the landmarks is a good part of a pixel)
READABLE = 25.0, 50.0
GAP_WEIGHT = 6.0  # of the gap between the lips, among the landmarks of the mouth
STIFFNESS = 3.0  # of the expression: how much of a misfit is taken for noise
REACH = 0.30  # of a moving or fixed point, in distances between the eyes

Detector = Callable[[np.ndarray], np.ndarray | None]


class FaceLandmarker:
    """MediaPipe's Face Landmarker: the landmarks of one face in an image.

    Args:
        weights: Hugging Face repository, or local folder, with ``face_landmarker.task``.
        local_dir: Download folder, as in ``ActionMeshV2.from_pretrained``.
    """

    def __init__(self, weights: str = WEIGHTS, local_dir: str | None = None):
        try:
            import mediapipe  # face only (installed apart)
        except ImportError as error:
            raise ImportError(
                "following a face needs: pip install mediapipe"
            ) from error
        self._mediapipe = mediapipe
        folder = fetch_weights(weights, local_dir, [WEIGHTS_FILE])
        vision = mediapipe.tasks.vision
        options = vision.FaceLandmarkerOptions(
            base_options=mediapipe.tasks.BaseOptions(
                model_asset_path=os.path.join(folder, WEIGHTS_FILE)
            ),
            running_mode=vision.RunningMode.IMAGE,
            min_face_detection_confidence=0.3,
            min_face_presence_confidence=0.3,
        )
        try:
            self._landmarker = vision.FaceLandmarker.create_from_options(options)
        except OSError as error:
            raise OSError(
                f"MediaPipe misses a library of the system ({error}). On Ubuntu or "
                "Debian: apt-get install libegl1 libgles2"
            ) from error

    def close(self) -> None:
        """Frees the model: left to Python's exit, MediaPipe complains."""
        self._landmarker.close()

    def __call__(self, image: np.ndarray) -> np.ndarray | None:
        """(468, 2) pixel positions of the landmarks of the face of an (H, W, 3) uint8
        RGB image, None if it finds none."""
        picture = self._mediapipe.Image(
            image_format=self._mediapipe.ImageFormat.SRGB,
            data=np.ascontiguousarray(image),
        )
        faces = self._landmarker.detect(picture).face_landmarks
        if not faces:
            return None
        height, width = image.shape[:2]
        points = [(p.x * width, p.y * height) for p in faces[0][:NUM_LANDMARKS]]
        return np.array(points)


# ----------------------------------------------------------------------
# Landmarks of pictures
# ----------------------------------------------------------------------


def _detect_in(
    image: np.ndarray, box: tuple[float, float, float], detector: Detector
) -> np.ndarray | None:
    """(468, 2) landmarks in a square (center x, center y, side) of an image, white
    where it goes past; the square is given ``RENDER_SIZE`` pixels if it has fewer."""
    x, y, side = box
    left, top, side = round(x - side / 2), round(y - side / 2), max(8, round(side))
    height, width = image.shape[:2]
    square = np.full((side, side, 3), 255, np.uint8)
    x0, y0, x1, y1 = max(0, left), max(0, top), left + side, top + side
    x1, y1 = min(width, x1), min(height, y1)
    if x0 >= x1 or y0 >= y1:
        return None
    square[y0 - top : y1 - top, x0 - left : x1 - left] = image[y0:y1, x0:x1]
    scale = max(1.0, RENDER_SIZE / side)
    if scale > 1:
        size = (RENDER_SIZE, RENDER_SIZE)
        square = np.asarray(Image.fromarray(square).resize(size, Image.BICUBIC))
        scale = RENDER_SIZE / side
    points = detector(square)
    return None if points is None else points / scale + [left, top]


def _box_of(points: np.ndarray) -> tuple[float, float, float]:
    """The square around the head of a face's landmarks."""
    low, high = points.min(axis=0), points.max(axis=0)
    x, y = (low + high) / 2
    return x, y, 2.4 * float((high - low).max())


def _framed(
    image: np.ndarray, points: np.ndarray, detector: Detector
) -> np.ndarray | None:
    """The landmarks detected again around where they were, until they stay: a mouth can
    pass for a whole face in a picture too small. None if they do not."""
    for _ in range(6):
        x, y, side = _box_of(points)
        again = _detect_in(image, (x, y, side), detector)
        if again is None:
            return None
        points = again
        x1, y1, side1 = _box_of(points)
        if max(abs(x1 - x), abs(y1 - y), abs(side1 - side)) < 0.08 * side:
            return points
    return None


def _find(
    image: np.ndarray,
    alpha: np.ndarray,
    detector: Detector,
    accept: Callable[[np.ndarray], bool] = lambda points: True,
) -> np.ndarray | None:
    """(468, 2) landmarks of the face of a subject at any size, given its (H, W) mask:
    the detector only finds faces that fill a good part of its picture. From large to
    small windows, and from the top of the subject down; None without a face that
    ``accept`` takes."""
    rows = np.flatnonzero((alpha > 127).any(axis=1))
    if len(rows) == 0:
        return None
    top, height = rows[0], rows[-1] + 1 - rows[0]
    for share in (1.3, 0.75, 0.4, 0.22):
        side = share * height
        for y in np.arange(top + 0.42 * side, rows[-1], 0.5 * side):
            band = alpha[max(0, int(y - side / 4)) : int(y + side / 4) + 1] > 127
            columns = np.flatnonzero(band.any(axis=0))
            if len(columns) == 0:
                continue
            for x in np.arange(columns[0], columns[-1] + 1, 0.4 * side):
                points = _detect_in(image, (x, y, side), detector)
                if points is not None:
                    points = _framed(image, points, detector)
                if points is not None and accept(points):
                    return points
    return None


# ----------------------------------------------------------------------
# Landmarks on the Gaussians
# ----------------------------------------------------------------------


def _camera(
    center: np.ndarray, axes: np.ndarray, span: float
) -> tuple[np.ndarray, np.ndarray]:
    """(4, 4) world-to-camera matrix and (3, 3) intrinsics of a far camera on ``center``:
    ``axes``, its right, down and forward directions, as rows; ``span``, the height it
    sees there."""
    distance = 12 * span
    viewmat = np.eye(4)
    viewmat[:3, :3] = axes
    viewmat[:3, 3] = -axes @ center + [0, 0, distance]
    focal = RENDER_SIZE / span * distance
    half = RENDER_SIZE / 2
    return viewmat, np.array([[focal, 0, half], [0, focal, half], [0, 0, 1.0]])


def _render(
    gaussians: Gaussians,
    viewmat: np.ndarray,
    intrinsics: np.ndarray,
    size: int = RENDER_SIZE,
) -> tuple[np.ndarray, np.ndarray]:
    """(size, size, 3) uint8 render on white, and its (size, size) uint8 alpha."""
    device = gaussians.positions.device
    colors, alphas = rasterize(
        gaussians,
        torch.from_numpy(viewmat)[None].float().to(device),
        torch.from_numpy(intrinsics)[None].float().to(device),
        size,
    )
    image = (colors[0] + 1 - alphas[0]).clamp(0, 1) * 255
    alpha = alphas[0, ..., 0].clamp(0, 1) * 255
    return (
        image.round().byte().cpu().numpy(),
        alpha.round().byte().cpu().numpy(),
    )


def _turned(side: float, up: float = 0.0) -> np.ndarray:
    """Axes (see ``_camera``) of a camera turned from the front (+Z) by degrees to the
    side (towards +X) and up, looking back at the middle."""
    a, b = np.radians([side, up])
    back = np.array([np.sin(a) * np.cos(b), np.sin(b), np.cos(a) * np.cos(b)])
    right = np.array([np.cos(a), 0.0, -np.sin(a)])
    return np.stack([right, np.cross(right, back), -back])


def _place(gaussians: Gaussians, detector: Detector) -> np.ndarray:
    """(468, 3) landmarks on the Gaussians, posed as the first frame, whose face may look
    to any side: triangulated from renders around the head."""
    solid = gaussians.positions[gaussians.opacities >= 0.1].double().cpu().numpy()
    low, high = np.quantile(solid, [0.002, 0.998], axis=0)
    span = 1.15 * float((high - low).max())
    for side in SIDES_AROUND:
        viewmat, intrinsics = _camera((low + high) / 2, _turned(side), span)
        points = _find(*_render(gaussians, viewmat, intrinsics), detector)
        if points is None:
            continue
        # The middle of the head: of the Gaussians drawn over the face.
        pixels = (solid @ viewmat[:3, :3].T + viewmat[:3, 3]) @ intrinsics.T
        pixels = pixels[:, :2] / pixels[:, 2:]
        inside = (pixels > points.min(axis=0)) & (pixels < points.max(axis=0))
        center = np.median(solid[inside.all(axis=1)], axis=0)
        size = float(np.ptp(points[:, 1])) / intrinsics[0, 0] * viewmat[2, 3]

        views = [(side + x, up) for x, up in FIRST_VIEWS]
        placed = _triangulated(gaussians, detector, center, size, views)
        for _ in range(2):  # from the front of the face, once it is known
            if placed is None:
                break
            x, _, z = _facing(placed)
            front = np.degrees(np.arctan2(x, z))
            views = [(front + x, up) for x, up in VIEWS]
            placed = _triangulated(gaussians, detector, center, size, views)
        if placed is not None:
            return placed
    raise ValueError("no face was found on the Gaussians, from any side")


def _triangulated(
    gaussians: Gaussians,
    detector: Detector,
    center: np.ndarray,
    size: float,
    views: list[tuple[float, float]],
) -> np.ndarray | None:
    """(468, 3) landmarks of a face of a ``size``, around a ``center``, from its renders
    at ``views`` (see ``_turned``); None if fewer than 3 show it, or if they disagree:
    what looked like a face from one side is not one."""
    matrices, seen = [], []
    for side, up in views:
        viewmat, intrinsics = _camera(center, _turned(side, up), 2.6 * size)
        points = detector(_render(gaussians, viewmat, intrinsics)[0])
        if points is not None:
            matrices.append(intrinsics @ viewmat[:3])
            seen.append(points)
    if len(seen) < 3:
        return None
    matrices, seen = np.array(matrices), np.array(seen)
    weights = np.ones(seen.shape[:2])
    for _ in range(5):  # views that disagree (landmarks hidden there) count less
        placed = _triangulate(matrices, seen, weights)
        shown = np.einsum("vij,nj->vni", matrices[..., :3], placed)
        shown = shown + matrices[:, None, :, 3]
        errors = np.linalg.norm(shown[..., :2] / shown[..., 2:] - seen, axis=-1)
        weights = 1 / (1 + (errors / 3) ** 2)
    eyes = np.linalg.norm(placed[EYES[0]] - placed[EYES[1]])
    error = float(np.median(errors)) * 2.6 * size / RENDER_SIZE
    return placed if error < MAX_MISMATCH * eyes else None


def _triangulate(
    matrices: np.ndarray, seen: np.ndarray, weights: np.ndarray
) -> np.ndarray:
    """(N, 3) points seen at (V, N, 2) pixels by (V, 3, 4) projections, with (V, N)
    weights."""
    # x (p3 X) = p1 X and y (p3 X) = p2 X: two rows per view, of length 1.
    rows = seen[..., None] * matrices[:, None, 2:3] - matrices[:, None, :2]
    rows = rows / np.linalg.norm(rows[..., :3], axis=-1, keepdims=True)
    rows = (rows * weights[..., None, None]).transpose(1, 0, 2, 3)
    rows = rows.reshape(len(rows), -1, 4)
    left = np.einsum("nri,nrj->nij", rows[..., :3], rows[..., :3])
    right = -np.einsum("nri,nr->ni", rows[..., :3], rows[..., 3])
    return np.linalg.solve(left, right[..., None])[..., 0]


# ----------------------------------------------------------------------
# Rotation of the head, and expression
# ----------------------------------------------------------------------


@dataclass
class _Pose:
    """A head seen from afar: a point x of it is drawn at ``scale * (axes @ (x -
    center))[:2] + offset``.

    Attributes:
        axes: (3, 3) right, down and forward directions of the camera, as rows, in the
            frame of the head.
        scale: Pixels per unit.
        offset: (2,) pixel of the center.
        error: Median distance of the landmarks to where they are drawn, in units.
    """

    axes: np.ndarray
    scale: float
    offset: np.ndarray
    error: float

    def turn(self, facing: np.ndarray) -> float:
        """Degrees between the camera and the direction the face looks in."""
        return float(np.degrees(np.arccos(np.clip(-self.axes[2] @ facing, -1, 1))))

    def misses(self, seen: np.ndarray, placed: np.ndarray, center: np.ndarray):
        """(N, 3) moves of the points, in the picture's plane and in the frame of the
        head, that bring them where they are seen."""
        drawn = self.scale * ((placed - center) @ self.axes.T)[:, :2] + self.offset
        return (seen - drawn) / self.scale @ self.axes[:2]


def _fit_pose(
    seen: np.ndarray, placed: np.ndarray, center: np.ndarray, start: np.ndarray
) -> _Pose:
    """The pose that draws the stable landmarks where they are seen, from the axes
    ``start``."""
    target, points = seen[STABLE], placed[STABLE] - center
    middle = target.mean(axis=0)
    drawn = (points @ start.T)[:, :2]
    size = np.linalg.norm(target - middle) / np.linalg.norm(drawn - drawn.mean(axis=0))
    base = Rotation.from_matrix(start)

    def draw(x: np.ndarray) -> np.ndarray:
        axes = (Rotation.from_rotvec(x[:3]) * base).as_matrix()
        return x[3] * (points @ axes.T)[:, :2] + x[4:]

    # In units of the scale at the start, so that all the unknowns are of order 1.
    fit = least_squares(
        lambda x: (draw(x) - (target - middle) / size).ravel(),
        [0, 0, 0, 1, 0, 0],
        loss="soft_l1",
        f_scale=0.03 * float(np.linalg.norm(placed[EYES[0]] - placed[EYES[1]])),
    ).x
    errors = np.linalg.norm(draw(fit) - (target - middle) / size, axis=1)
    return _Pose(
        axes=(Rotation.from_rotvec(fit[:3]) * base).as_matrix(),
        scale=size * fit[3],
        offset=size * fit[4:] + middle,
        error=float(np.median(errors)) / fit[3],
    )


def _smooth(values: np.ndarray, sigma: float) -> np.ndarray:
    """Values smoothed over time (the first axis)."""
    return gaussian_filter1d(values, sigma, axis=0, mode="nearest")


class _Expression:
    """Movements of the lower face: the jaw opens, each lip goes up or down, the corners
    of the mouth go apart, up, and the mouth to a side. An expression is their (6,)
    amounts, in distances between the eyes. Few and smooth, they keep the noise of the
    landmarks out, and the lips from crossing.

    Args:
        placed: (468, 3) landmarks on the head.
    """

    SEEN = [*CORNERS, *UPPER_LIP, *LOWER_LIP, *LOWER_FACE]

    def __init__(self, placed: np.ndarray):
        self.eyes = float(np.linalg.norm(placed[EYES[0]] - placed[EYES[1]]))
        across = (placed[EYES[1]] - placed[EYES[0]]) / self.eyes
        up = placed[FOREHEAD] - placed[CHIN]
        up = up - (up @ across) * across
        up = up / np.linalg.norm(up)
        middle = placed[list(CORNERS)].mean(axis=0)
        half = np.linalg.norm(placed[CORNERS[0]] - placed[CORNERS[1]]) / 2
        self.moves = np.zeros((NUM_LANDMARKS, 6, 3))
        for i in {*self.SEEN, *MOVING}:
            x = float((placed[i] - middle) @ across / half)  # -1 and 1 at the corners
            bump = max(0.0, 1 - x * x)
            opens, upper, lower, wide, smile, aside = 0.0, 0.0, 0.0, 0.0, 0.0, 1.0
            if i in CORNERS:
                opens, wide, smile = 0.35, np.sign(x), 1.0
            elif i in UPPER_LIP:
                upper, wide, smile = bump, x, x * x
            elif i in LOWER_LIP:
                opens, lower = 0.35 + 0.65 * bump, bump
                wide, smile = x, x * x
            else:
                opens = 1.0 if abs(x) < 1 else 0.6
                lower, aside = 0.2 * bump, 0.5
            self.moves[i] = [
                -opens * up, upper * up, lower * up, wide * across, smile * up,
                aside * across,
            ]  # fmt: skip
        self.moves *= self.eyes
        self._weights = np.where(np.isin(self.SEEN, LOWER_FACE), 0.3, 1.0)
        self.gap = float((placed[INNER_LIPS[0][0]] - placed[INNER_LIPS[1][0]]) @ up)
        self.gap = max(self.gap / self.eyes, 0.0)

    def read(self, misses: np.ndarray, axes: np.ndarray) -> np.ndarray:
        """(6,) amounts that explain best the (468, 3) moves of the landmarks seen by a
        camera of (3, 3) ``axes``, which does not see depth."""
        upper, lower = INNER_LIPS

        def rows(values: np.ndarray) -> np.ndarray:
            # The gap between the lips counts most: unlike the place of the chin, it
            # hardly depends on the shape and the rotation given to the head.
            points = values[self.SEEN] * self._weights.reshape(
                -1, *[1] * (values.ndim - 1)
            )
            return np.concatenate(
                [points, GAP_WEIGHT * (values[upper] - values[lower])]
            )

        basis = np.einsum("nkd,pd->nkp", rows(self.moves), axes[:2]) / self.eyes
        target = rows(misses) @ axes[:2].T / self.eyes
        basis = basis.transpose(0, 2, 1).reshape(-1, 6)
        ridge = STIFFNESS * np.eye(6)
        return np.linalg.solve(basis.T @ basis + ridge, basis.T @ target.ravel())

    def bounded(self, amounts: np.ndarray) -> np.ndarray:
        """(T, 6) amounts within reason, lips that do not cross."""
        low = [-0.15, -0.08, -0.08, -0.12, -0.08, -0.08]
        high = [0.5, 0.10, 0.10, 0.12, 0.12, 0.08]
        amounts = np.clip(amounts, low, high)
        # The gap grows as the jaw opens (1) and the lips part (2, 3): a tenth is left.
        change = amounts[:, 0] + amounts[:, 1] - amounts[:, 2]
        share = np.where(change < 0, 0.9 * self.gap / np.maximum(-change, 1e-9), 1.0)
        amounts[:, :3] *= np.minimum(share, 1.0)[:, None]
        return amounts

    def __call__(self, amounts: np.ndarray) -> np.ndarray:
        """(M, 3) moves of the landmarks ``MOVING``."""
        return np.einsum("nkd,k->nd", self.moves[MOVING], amounts)


def _poses(
    frames: list[Image.Image],
    detector: Detector,
    placed: np.ndarray,
    center: np.ndarray,
    nodes: Rotation,
) -> tuple[list[np.ndarray | None], list[_Pose | None]]:
    """The (468, 2) landmarks and the pose at every frame, None without a face or where
    it is not to be trusted.

    Args:
        frames: (T,) RGBA frames.
        placed: (468, 3) landmarks on the head.
        center: (3,) its center.
        nodes: (T,) its rotations from the first frame, by the nodes.
    """
    eyes = np.linalg.norm(placed[EYES[0]] - placed[EYES[1]])
    facing = _facing(placed)
    tracked, poses, last = [], [], None
    for frame, turned in zip(frames, nodes.as_matrix(), strict=True):
        expected = _turned(0) @ turned  # the first frame is seen from the front, nearly
        found: list[_Pose] = []

        def accept(points: np.ndarray) -> bool:
            pose = _fit_pose(points, placed, center, expected)
            surprise = Rotation.from_matrix(pose.axes @ expected.T).magnitude()
            found[:] = [pose]
            return (
                pose.turn(facing) < MAX_TURN
                and pose.error < MAX_FIT_ERROR * eyes
                and np.degrees(surprise) < MAX_SURPRISE
            )

        points = None
        turn = np.degrees(np.arccos(np.clip(-expected[2] @ facing, -1, 1)))
        if turn < MAX_TURN + MAX_SURPRISE:
            image = np.asarray(on_white(frame))
            if last is not None:
                points = _detect_in(image, _box_of(last), detector)
            if points is None or not accept(points):
                alpha = np.asarray(frame.getchannel("A"))
                points = _find(image, alpha, detector, accept)
        last = last if points is None else points
        tracked.append(points)
        poses.append(None if points is None else found[0])
    return tracked, poses


def _facing(placed: np.ndarray) -> np.ndarray:
    """(3,) direction the face looks in."""
    across = placed[EYES[1]] - placed[EYES[0]]
    facing = np.cross(across, placed[FOREHEAD] - placed[CHIN])
    return facing / np.linalg.norm(facing)


def _first_axes(
    gaussians: Gaussians, frame: Image.Image, center: np.ndarray
) -> np.ndarray:
    """(3, 3) axes (see ``_Pose``) at which the first frame sees a part of the Gaussians
    around ``center``, when no landmark tells: from the camera whose render matches the
    whole frame best. The asset is seen from the front in it, but maybe from a little
    above or below, and from near, which adds to it for what is high in the picture."""
    solid = gaussians.positions[gaussians.opacities >= 0.1].double().cpu().numpy()
    low, high = np.quantile(solid, [0.002, 0.998], axis=0)
    middle, height = (low + high) / 2, float((high - low).max())
    left, top, right, bottom = frame.getchannel("A").getbbox()
    side = max(right - left, bottom - top) * 1.2
    x, y = (left + right) / 2, (top + bottom) / 2
    box = (x - side / 2, y - side / 2, x + side / 2, y + side / 2)

    def camera(params: np.ndarray, size: int) -> tuple[np.ndarray, np.ndarray]:
        # Rotation, shift in the picture, scale, and how near it is.
        axes = Rotation.from_rotvec(params[:3]).as_matrix() @ _turned(0)
        distance = height / params[6]
        viewmat = np.eye(4)
        viewmat[:3, :3] = axes
        viewmat[:3, 3] = -axes @ middle + [0, 0, distance]
        focal = size / 1.2 / height * np.exp(params[5]) * distance
        u, v = size * (0.5 + params[3:5])
        return viewmat, np.array([[focal, 0, u], [0, focal, v], [0, 0, 1.0]])

    def picture(image: np.ndarray, alpha: np.ndarray, blur: float) -> np.ndarray:
        # The outline counts as much as the colors, which differ a little.
        planes = np.dstack([image, 2.0 * alpha]) / 255
        return gaussian_filter(planes, (blur, blur, 0)).ravel()

    params = np.array([0, 0, 0, 0, 0, 0, 0.4])
    usual = np.array([0.35, 0.15, 0.1, 0.1, 0.1, 0.2, 0.3])  # sizes of the unknowns
    bound = np.array([0.6, 0.3, 0.3, 0.3, 0.3, 0.5, 0.39])
    for size, blur in ((96, 3.0), (192, 2.0)):
        crop = frame.crop([round(b) for b in box]).resize((size, size), Image.BOX)
        target = picture(
            np.asarray(on_white(crop)), np.asarray(crop.getchannel("A")), blur
        )

        def misfit(params: np.ndarray) -> np.ndarray:
            shown = picture(*_render(gaussians, *camera(params, size), size), blur)
            prior = (params - [0, 0, 0, 0, 0, 0, 0.4]) / usual
            return np.append((shown - target) / 0.1, 0.05 * size * prior)

        def slopes(params: np.ndarray) -> np.ndarray:
            steps = 0.04 * np.diag(usual)
            changes = [misfit(params + step) - misfit(params - step) for step in steps]
            return np.stack(changes, axis=1) / (2 * 0.04 * usual)

        params = least_squares(
            misfit,
            params,
            bounds=([*-bound[:6], 0.01], [*bound[:6], 0.79]),
            x_scale=usual,
            jac=slopes,
            max_nfev=12,
        ).x
    viewmat, intrinsics = camera(params, size)
    shown = _render(gaussians, viewmat, intrinsics, size)[1] > 127
    both = np.stack([shown, np.asarray(crop.getchannel("A")) > 127])
    if both.all(axis=0).sum() < 0.8 * both.any(axis=0).sum():
        logger.warning(
            "the asset does not match the first frame (cut in it?): taken as seen "
            "right from the front, the head may be turned by some degrees"
        )
        return _turned(0)
    # As seen by a far camera on the same line: turned to look straight at the center.
    axes = viewmat[:3, :3]
    ray = axes @ center + viewmat[:3, 3]
    ray = ray / np.linalg.norm(ray)
    turn = np.cross([0, 0, 1.0], ray)
    turn = turn / max(np.linalg.norm(turn), 1e-9) * np.arccos(np.clip(ray[2], -1, 1))
    return Rotation.from_rotvec(turn).as_matrix().T @ axes


def _bridge(values: np.ndarray, turns: np.ndarray, steep: tuple[float, float]) -> None:
    """Fills (T, N) values, in place, where the (T,) angles of the face to the camera are
    too ``steep`` to read them (infinite without a face): from the frames around."""
    times = np.arange(len(turns))
    clear = turns <= steep[0]
    share = np.clip((steep[1] - turns) / (steep[1] - steep[0]), 0, 1)
    for column in values.T:
        between = np.interp(times, times[clear], column[clear])
        column[:] = share * column + (1 - share) * between


def _measure(
    tracked: list[np.ndarray | None],
    poses: list[_Pose | None],
    first: np.ndarray,
    placed: np.ndarray,
    center: np.ndarray,
    nodes: Rotation,
    expression: _Expression,
) -> tuple[Rotation, np.ndarray]:
    """(T,) rotations of the head from the first frame and (T, 6) amounts of expression,
    from the landmarks and the poses at every frame.

    Args:
        first: (3, 3) axes of the camera at the first frame.
        nodes: (T,) rotations of the head by the nodes.
    """
    known = np.array([pose is not None for pose in poses])
    turns = np.full(len(poses), np.inf)
    changes = np.zeros((len(poses), 3))  # of the rotations by the nodes
    amounts = np.zeros((len(poses), 6))
    facing = _facing(placed)
    for t, (points, pose) in enumerate(zip(tracked, poses, strict=True)):
        if pose is not None:
            turns[t] = pose.turn(facing)
            rotation = Rotation.from_matrix(first.T @ pose.axes)
            changes[t] = (nodes[t].inv() * rotation).as_rotvec()
            amounts[t] = expression.read(pose.misses(points, placed, center), pose.axes)
    if known[0]:
        amounts = amounts - amounts[:1]
    elif (clear := turns < STEEP_MOUTH[0]).any():
        # The face of the asset is a guess, and not quite the one of the video: what
        # always differs is its shape. Not so for how open the mouth is (the jaw, and
        # the distance between the lips).
        shape = np.median(amounts[clear], axis=0)
        amounts[known, 3:] -= shape[3:]
        amounts[known, 1:3] -= (shape[1] + shape[2]) / 2
    if known[0]:  # nor is a face steeper than others if it is as in the first frame
        turns = turns - max(0.0, turns[0] - STEEP_MOUTH[0])
    turns[0] = 0  # there, the asset as it is
    _bridge(changes, turns, STEEP_HEAD)
    _bridge(amounts, turns, STEEP_MOUTH)
    return nodes * Rotation.from_rotvec(_smooth(changes, 0.7)), _smooth(amounts, 1.0)


# ----------------------------------------------------------------------
# Motion of the Gaussians
# ----------------------------------------------------------------------


def _step(x: torch.Tensor) -> torch.Tensor:
    """0 up to x = 0, 1 from x = 1, smooth in between."""
    x = x.clamp(0, 1)
    return x * x * (3 - 2 * x)


def _turns(vectors: torch.Tensor) -> torch.Tensor:
    """(N, 3, 3) matrices of (N, 3) rotation vectors."""
    x, y, z = vectors.unbind(dim=1)
    zero = torch.zeros_like(x)
    cross = torch.stack([zero, -z, y, z, zero, -x, -y, x, zero], dim=1)
    return torch.linalg.matrix_exp(cross.view(-1, 3, 3))


def _rigid(rest: torch.Tensor, posed: torch.Tensor) -> tuple[np.ndarray, np.ndarray]:
    """(3, 3) rotation R and (3,) shift p bringing (N, 3) points closest to others: x ->
    R x + p."""
    a, b = rest.mean(dim=0), posed.mean(dim=0)
    u, _, vt = torch.linalg.svd((posed - b).T @ (rest - a))
    u[:, 2] *= torch.linalg.det(u @ vt).sign()
    rotation = u @ vt
    return rotation.cpu().numpy(), (b - rotation @ a).cpu().numpy()


class _Head:
    """The part of the Gaussians that follows the face.

    Args:
        posed: (T,) the Gaussians at every frame, moved by the nodes.
        rest: Those of the first frame, on the device to use.
        placed: (468, 3) landmarks on them.
    """

    def __init__(self, posed: list[Gaussians], rest: Gaussians, placed: np.ndarray):
        positions = rest.positions.double()
        device = positions.device

        def tensor(x: np.ndarray) -> torch.Tensor:
            return torch.as_tensor(x, dtype=torch.float64, device=device)

        self.eyes = float(np.linalg.norm(placed[EYES[0]] - placed[EYES[1]]))
        self.height = float(np.linalg.norm(placed[FOREHEAD] - placed[CHIN]))
        # Coordinates on the head, in heights of the face: level above the chin, and
        # distance to the axis that goes through the middle of the head.
        up = (placed[FOREHEAD] - placed[CHIN]) / self.height
        side = placed[list(SIDES)].mean(axis=0)
        level = (positions - tensor(placed[CHIN])) @ tensor(up) / self.height
        away = positions - tensor(side)
        away = away - (away @ tensor(up))[:, None] * tensor(up)
        solid = rest.opacities >= 0.1
        near = solid & (level > 0) & (level < 1.3) & (away.norm(dim=1) < self.height)
        away = away - away[near].mean(dim=0)
        around = away.norm(dim=1) / self.height

        # Over the neck, the correction of the nodes comes in; from the chin, one solid
        # piece takes over.
        inside = 1 - _step((around - 0.75) / 0.25)
        weight = _step((level + 0.62) / 0.5) * inside
        self.indices = (weight > 0).nonzero()[:, 0]
        self.weight = weight[self.indices]
        self.solid = (_step((level + 0.2) / 0.17) * inside)[self.indices]
        neck = solid & (around < 0.5) & (level > -0.62) & (level < -0.2)
        if int(neck.sum()) < 20:
            raise ValueError("no neck was found under the face")
        chest = solid & (around < 0.9) & (level > -1.0) & (level < -0.5)
        self.skull = near.nonzero()[:, 0]
        middle = positions[neck].mean(dim=0)
        rise = float((middle - tensor(placed[CHIN])) @ tensor(up))
        self.pivot = (middle - rise * tensor(up)).cpu().numpy()
        self.rest = rest
        self.part = rest.subset(self.indices)

        # The points that move the face: a sum of bumps, 0 at the fixed ones.
        knots = tensor(placed[MOVING + FIXED])
        self._spread = REACH * self.eyes
        points = positions[self.indices]
        offsets = points[:, None] - knots[None]
        self._bumps = torch.exp(-offsets.square().sum(-1) / (2 * self._spread**2))
        self._slopes = -offsets / self._spread**2 * self._bumps[..., None]
        between = (knots[:, None] - knots[None]).square().sum(-1)
        between = torch.exp(-between / (2 * self._spread**2))
        eye = torch.eye(len(knots), dtype=torch.float64, device=device)
        self._solve = torch.linalg.inv(between + 1e-3 * eye)[:, : len(MOVING)]
        gap = offsets.norm(dim=-1).amin(dim=1) / (0.5 * self.eyes)
        self._near = (1.6 - gap).clamp(0, 1)[:, None]

        # What is near the head without going with it (a collar) stays with the body.
        follows = self._follows(posed, chest.nonzero()[:, 0])
        ours = _step((follows - 0.55) / 0.25)
        self.weight = self.weight * follows
        self.solid = self.solid * ours
        self._near = self._near * ours[:, None]

    def _follows(self, posed: list[Gaussians], chest: torch.Tensor) -> torch.Tensor:
        """(N,) how much the nodes move the Gaussians with the head, 1, or with the
        chest, 0; 1 if these do not part."""
        points = self.part.positions.double()
        along = torch.zeros(len(points)).to(points)
        apart = torch.zeros(len(points)).to(points)
        for gaussians in posed:
            moved = gaussians.positions.to(points.device)[self.indices].double()
            (a, p), (b, q) = (
                (torch.as_tensor(x).to(points) for x in self._moved(gaussians, part))
                for part in (self.skull, chest)
            )
            body = points @ b.T + q
            way = points @ a.T + p - body
            along += ((moved - body) * way).sum(dim=1)
            apart += way.square().sum(dim=1)
        least = len(posed) * (0.03 * self.height) ** 2
        return ((along + least) / (apart + least)).clamp(0, 1)

    def express(self, moves: np.ndarray) -> tuple[torch.Tensor, torch.Tensor]:
        """(N, 3) centers of the head's Gaussians with (M, 3) moves of the landmarks of
        ``MOVING``, and the (N, 3, 3) stretch there: it flattens the Gaussians between
        lips that close."""
        points = self.part.positions.double()
        pull = self._solve @ torch.as_tensor(moves).to(points)
        stretch = (
            torch.einsum("nkj,ki->nij", self._slopes, pull) * self._near[..., None]
        )
        eye = torch.eye(3).to(points)
        return points + self._bumps @ pull * self._near, eye + stretch

    def _moved(
        self, posed: Gaussians, part: torch.Tensor
    ) -> tuple[np.ndarray, np.ndarray]:
        """Rotation and shift of a part of the Gaussians by the nodes."""
        rest = self.rest.positions
        return _rigid(rest[part].double(), posed.positions.to(rest)[part].double())

    def turned(self, posed: list[Gaussians]) -> Rotation:
        """(T,) rotations of the head from the first frame, by the nodes."""
        return Rotation.from_matrix(
            np.array([self._moved(gaussians, self.skull)[0] for gaussians in posed])
        )

    def pose(
        self, posed: Gaussians, nodes: Rotation, head: Rotation, moves: np.ndarray
    ) -> Gaussians:
        """``posed``, the Gaussians moved by the nodes at a frame, with the head turned
        from the first frame as given instead of as by the ``nodes``, and the face moved.
        """
        moved = posed.positions
        skull, shift = self._moved(posed, self.skull)
        change = (head * nodes.inv()).as_rotvec()

        centers, stretch = self.express(moves)
        device = centers.device

        def tensor(x: np.ndarray) -> torch.Tensor:
            return torch.as_tensor(x, dtype=torch.float64, device=device)

        pivot, anchor = tensor(self.pivot), tensor(skull @ self.pivot + shift)
        part = _stretched(self.part, stretch)
        shapes = part.rotations.double()

        # The neck, and the clothes around it, stay as the nodes move them but for the
        # correction: they need not turn as much as the head does.
        theirs = posed.subset(self.indices.to(moved.device)).to(device)
        turns = _turns(self.weight[:, None] * tensor(change))
        around = theirs.positions.double() - anchor
        around = torch.einsum("nij,nj->ni", turns, around) + anchor
        back = self.part.rotations.double() * tensor([1, -1, -1, -1])
        spin = _quaternion_multiply(_quaternions(turns), theirs.rotations.double())
        spin = _quaternion_multiply(_quaternion_multiply(spin, back), shapes)

        # The head, turned at the top of the neck, where the nodes put it.
        ours = self.solid[:, None]
        whole = tensor(head.as_matrix())
        centers = ours * ((centers - pivot) @ whole.T + anchor) + (1 - ours) * around
        turned = _quaternions(whole[None]).expand(len(centers), 4)
        spin = _blend(spin, _quaternion_multiply(turned, shapes), ours)

        out = Gaussians(
            moved.clone(),
            posed.rotations.clone(),
            posed.scales.clone(),
            posed.opacities,
            posed.colors,
        )
        where = self.indices.to(moved.device)
        out.positions[where] = centers.to(moved)
        out.rotations[where] = spin.to(posed.rotations)
        out.scales[where] = part.scales.to(posed.scales)
        return out


def _blend(a: torch.Tensor, b: torch.Tensor, share: torch.Tensor) -> torch.Tensor:
    """(N, 4) unit quaternions between a (``share`` 0) and b (1)."""
    b = torch.where((a * b).sum(dim=1, keepdim=True) < 0, -b, b)
    return torch.nn.functional.normalize((1 - share) * a + share * b, dim=1)


def _stretched(gaussians: Gaussians, stretch: torch.Tensor) -> Gaussians:
    """The Gaussians under (N, 3, 3) linear maps (their centers aside)."""
    changed = (stretch - torch.eye(3).to(stretch)).abs().amax(dim=(1, 2)) > 1e-4
    if not bool(changed.any()):
        return gaussians
    # The axes of the covariance J R S^2 R^T J^T, from the SVD of J R S.
    axes = gaussians.rotations[changed].double()
    w, xyz = axes[:, :1], axes[:, 1:]
    eye = torch.eye(3).to(stretch)
    columns = [
        e + 2 * w * torch.linalg.cross(xyz, e.expand_as(xyz))
        + 2 * torch.linalg.cross(xyz, torch.linalg.cross(xyz, e.expand_as(xyz)))
        for e in eye
    ]  # fmt: skip
    matrix = stretch[changed] @ torch.stack(columns, dim=2)
    u, scales, _ = torch.linalg.svd(
        matrix * gaussians.scales[changed].double()[:, None]
    )
    u = u * torch.linalg.det(u).sign()[:, None, None]
    rotations, sizes = gaussians.rotations.clone(), gaussians.scales.clone()
    rotations[changed] = _quaternions(u).to(rotations)
    sizes[changed] = scales.clamp_min(1e-9).to(sizes)
    return Gaussians(
        gaussians.positions, rotations, sizes, gaussians.opacities, gaussians.colors
    )


# ----------------------------------------------------------------------
# All together
# ----------------------------------------------------------------------


@torch.no_grad()
def follow_face(
    posed: list[Gaussians],
    frames: list[Image.Image],
    detector: Detector,
    device: torch.device | str = "cuda",
) -> list[Gaussians]:
    """Skinned Gaussians whose head follows the face of the video.

    Args:
        posed: (T,) the Gaussians at every frame, moved by the nodes (``skin_gaussians``:
            the same Gaussians in the same order), Y-up; the first is the asset, seen
            from the front (+Z) in the first frame.
        frames: (T,) RGBA video frames from ``video.preprocess_frames``.
        detector: Gives the landmarks of an image (``FaceLandmarker``).
        device: Device of the renders.

    Raises:
        ValueError: No face was found on the Gaussians or in the video.
    """
    rest = posed[0].to(device)
    placed = _place(rest, detector)
    center = placed[STABLE].mean(axis=0)
    expression, head = _Expression(placed), _Head(posed, rest, placed)
    nodes = head.turned(posed)
    tracked, poses = _poses(frames, detector, placed, center, nodes)
    seen = [t for t, pose in enumerate(poses) if pose is not None]
    if not seen:
        raise ValueError(
            "no face was found in the video, or it looks too far away from the camera"
        )
    pixels = float(np.median([poses[t].scale for t in seen])) * expression.eyes
    low, high = READABLE
    legible = float(np.clip((pixels - low) / (high - low), 0, 1))
    logger.info(
        f"Face: seen in {len(seen)} of {len(frames)} frames, from frame {seen[0]}, "
        f"{pixels:.0f} pixels between the eyes"
    )
    if legible < 1:
        logger.warning(
            f"the face is small in the video: {100 * legible:.0f}% of its expression "
            f"is kept ({high:.0f} pixels between the eyes are needed to read it)"
        )

    if poses[0] is not None:
        first, ramp = poses[0].axes, 2
    else:  # and the head gets more frames to go where the face says
        first, ramp = _first_axes(rest, frames[0], center), 8
    rotations, amounts = _measure(
        tracked, poses, first, placed, center, nodes, expression
    )
    # Nothing moves at the first frame.
    ramp = np.minimum(np.arange(len(frames)) / ramp, 1)[:, None]
    changes = (nodes.inv() * rotations).as_rotvec()
    rotations = nodes * Rotation.from_rotvec(ramp * changes)
    amounts = ramp * expression.bounded(legible * amounts)

    out = [posed[0]]
    for t in range(1, len(posed)):
        moves = expression(amounts[t])
        out.append(head.pose(posed[t], nodes[t], rotations[t], moves))
    return out
