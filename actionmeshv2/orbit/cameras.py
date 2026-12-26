"""Cameras of an orbit video, and the space its subject fills.

``solve`` finds the cameras from the pictures (COLMAP, through pycolmap), background
included: it helps, even though only the subject is reconstructed. ``circle`` assumes a
regular circle instead, for orbits COLMAP cannot solve (few details, plain backdrop).

``Scene.normalized`` puts the cameras in the frame ActionMeshV2 expects of an asset: Y up
(the axis of the orbit), the subject 1 unit high and centered, the first view from +Z.
"""

import logging
import math
import os
import tempfile
from dataclasses import dataclass, replace

import cv2
import numpy as np

logger: logging.Logger = logging.getLogger("actionmeshv2")

WINDOW = 12  # COLMAP matches each frame with this many on both sides, around the loop
# Degrees between the two frames COLMAP starts from, at each attempt (its default, 16, is
# too much for some orbits: few details are still recognized at that angle)
START_ANGLES = (8.0, 6.0, 4.0)
# Threads of COLMAP. By default one per core, which can crash on a server with many: its
# OpenBLAS has room for a few dozen.
THREADS = min(16, os.cpu_count() or 1)
HULL_SAMPLES = 600_000
HULL_AGREEMENT = 0.97  # share of the masks a point of the subject is in
PHOTO_OVERLAP = 0.92  # of the masks of the photo and the first frame, to be one view
# Regular circles: size of the masks, and grid of points, they are compared with
SILHOUETTE_SIZE = 96
SILHOUETTE_GRID = 72
UP = np.array([0.0, 1.0, 0.0])


@dataclass
class View:
    """A picture and its camera.

    Attributes:
        image: (H, W, 3) uint8 RGB picture.
        mask: (H, W) uint8 mask of the subject.
        viewmat: (4, 4) OpenCV world-to-camera matrix.
        intrinsics: (3, 3) pixel intrinsics.
        frame: Index in the orbit; -1 for the photo the orbit was made from.
    """

    image: np.ndarray
    mask: np.ndarray
    viewmat: np.ndarray
    intrinsics: np.ndarray
    frame: int

    @property
    def center(self) -> np.ndarray:
        """(3,) position of the camera."""
        return -self.viewmat[:3, :3].T @ self.viewmat[:3, 3]

    def project(self, points: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """(N, 2) pixels and (N,) depths of (N, 3) points."""
        camera = points @ self.viewmat[:3, :3].T + self.viewmat[:3, 3]
        pixels = camera @ self.intrinsics.T
        return pixels[:, :2] / np.maximum(pixels[:, 2:], 1e-9), camera[:, 2]

    def sees_subject(self, points: np.ndarray) -> np.ndarray:
        """(N,) whether each point falls in the mask."""
        pixels, depths = self.project(points)
        x, y = np.floor(pixels.T).clip(-1, 1e6).astype(int)
        height, width = self.mask.shape
        inside = (x >= 0) & (x < width) & (y >= 0) & (y < height) & (depths > 0)
        seen = np.zeros(len(points), dtype=bool)
        seen[inside] = self.mask[y[inside], x[inside]] > 127
        return seen


@dataclass
class Scene:
    """The views of an orbit.

    Attributes:
        views: The views with a camera, in the order of the orbit, the photo first.
        points: (P, 3) points on the scene (COLMAP's), if any.
        num_frames: Frames of the orbit, those without a camera included.
        error: Mean reprojection error of the points, in pixels (None: no points).
    """

    views: list[View]
    points: np.ndarray
    num_frames: int
    error: float | None = None

    @property
    def orbit(self) -> list[View]:
        """The views without the photo."""
        return [view for view in self.views if view.frame >= 0]

    def moved(self, rotation: np.ndarray, scale: float, origin: np.ndarray) -> "Scene":
        """The scene with each point x at ``scale * rotation (x - origin)``."""
        views = []
        for view in self.views:
            viewmat = np.eye(4)
            viewmat[:3, :3] = view.viewmat[:3, :3] @ rotation.T
            center = scale * rotation @ (view.center - origin)
            viewmat[:3, 3] = -viewmat[:3, :3] @ center
            views.append(replace(view, viewmat=viewmat))
        points = scale * (self.points - origin) @ rotation.T
        return replace(self, views=views, points=points)

    def normalized(self) -> tuple["Scene", np.ndarray]:
        """The scene in the frame of the asset (see the module docstring), and (N, 3)
        points filling the subject."""
        orbit = self.orbit
        centers = np.stack([view.center for view in orbit])
        up = np.linalg.svd(centers - centers.mean(axis=0))[2][2]
        if up @ np.mean([-view.viewmat[1, :3] for view in orbit], axis=0) < 0:
            up = -up
        middle, radius = _subject_ball(orbit)
        front = self.views[0].center - middle
        front = front - (front @ up) * up
        front /= np.linalg.norm(front)
        rotation = np.stack([np.cross(up, front), up, front])

        scene = self.moved(rotation, 1.0 / radius, middle)
        hull = visual_hull(scene.orbit, 1.3)
        low, high = np.quantile(hull, 0.001, axis=0), np.quantile(hull, 0.999, axis=0)
        origin, scale = (low + high) / 2, 1.0 / (high - low)[1]
        return scene.moved(np.eye(3), scale, origin), scale * (hull - origin)

    def azimuths(self) -> np.ndarray:
        """(F,) degrees around the subject of the orbit's views, without jumps, 0 for
        the first and positive counterclockwise seen from above (normalized scene)."""
        x, _, z = np.stack([view.center for view in self.orbit]).T
        turned = np.degrees(np.unwrap(np.arctan2(x, z)))
        return turned - turned[0]

    def elevations(self) -> np.ndarray:
        """(F,) degrees above the horizon of the orbit's views (normalized scene)."""
        centers = np.stack([view.center for view in self.orbit])
        return np.degrees(np.arcsin(centers[:, 1] / np.linalg.norm(centers, axis=1)))


def _box(mask: np.ndarray) -> tuple[int, int, int, int]:
    """(x0, y0, x1, y1) box of a mask."""
    x, y, width, height = cv2.boundingRect((mask > 127).astype(np.uint8))
    return x, y, x + width, y + height


def _subject_ball(views: list[View]) -> tuple[np.ndarray, float]:
    """Center and radius of a ball around the subject, from the boxes of its masks."""
    normal, offset, rays = np.zeros((3, 3)), np.zeros(3), []
    for view in views:
        x0, y0, x1, y1 = _box(view.mask)
        pixel = np.array([(x0 + x1) / 2, (y0 + y1) / 2, 1.0])
        ray = view.viewmat[:3, :3].T @ np.linalg.solve(view.intrinsics, pixel)
        ray /= np.linalg.norm(ray)
        across = np.eye(3) - np.outer(ray, ray)
        normal += across
        offset += across @ view.center
        rays.append((np.hypot(x1 - x0, y1 - y0) / 2, view))
    middle = np.linalg.solve(normal, offset)
    radius = max(
        half * np.linalg.norm(view.center - middle) / view.intrinsics[0, 0]
        for half, view in rays
    )
    return middle, float(radius)


def visual_hull(views: list[View], extent: float) -> np.ndarray:
    """(N, 3) random points of the [-extent, extent] cube that the masks agree on."""
    rng = np.random.default_rng(0)
    low, high = np.full(3, -extent), np.full(3, extent)
    for _ in range(2):  # the second time in the box of the subject only
        points = rng.uniform(low, high, size=(HULL_SAMPLES, 3))
        votes = np.mean([view.sees_subject(points) for view in views], axis=0)
        points = points[votes >= HULL_AGREEMENT]
        if len(points) < 100:
            raise ValueError(
                "the masks of the subject do not agree on any 3D shape: the cameras are "
                "wrong, or the subject moves during the orbit"
            )
        margin = 0.05 * extent
        low, high = points.min(axis=0) - margin, points.max(axis=0) + margin
    return points


# ----------------------------------------------------------------------
# Cameras from the pictures
# ----------------------------------------------------------------------


def solve(
    frames: list[np.ndarray],
    masks: list[np.ndarray],
    photo: tuple[np.ndarray, np.ndarray] | None = None,
) -> Scene:
    """The scene of an orbit, with cameras found by COLMAP.

    Args:
        frames: (H, W, 3) uint8 RGB frames of the orbit.
        masks: (H, W) uint8 masks of the subject.
        photo: The picture the orbit was made from, of any size, and its mask: another
            view, with its own camera.

    Raises:
        RuntimeError: COLMAP placed less than two thirds of the frames.
    """
    import pycolmap  # orbits only

    with tempfile.TemporaryDirectory() as folder:
        images = os.path.join(folder, "images")
        names = [f"orbit/{i:04d}.png" for i in range(len(frames))]
        pictures = dict(zip(names, frames))
        pairs = {
            tuple(sorted((i, (i + step) % len(frames))))
            for i in range(len(frames))
            for step in range(1, WINDOW + 1)
        }
        lines = [f"{names[i]} {names[j]}" for i, j in sorted(pairs) if i != j]
        if photo is not None:
            pictures["photo/photo.png"] = photo[0]
            near = {i % len(frames) for i in range(-WINDOW, WINDOW + 1)}
            lines += [f"photo/photo.png {names[i]}" for i in sorted(near)]
        for name, picture in pictures.items():
            path = os.path.join(images, name)
            os.makedirs(os.path.dirname(path), exist_ok=True)
            cv2.imwrite(path, picture[..., ::-1])
        pairs_file = os.path.join(folder, "pairs.txt")
        with open(pairs_file, "w") as file:
            file.write("\n".join(lines))

        database = os.path.join(folder, "database.db")
        reader = pycolmap.ImageReaderOptions()
        reader.camera_model = "SIMPLE_PINHOLE"
        extraction = pycolmap.FeatureExtractionOptions()
        extraction.num_threads = THREADS
        pycolmap.extract_features(
            database,
            images,
            camera_mode=pycolmap.CameraMode.PER_FOLDER,
            reader_options=reader,
            extraction_options=extraction,
        )
        pairing = pycolmap.ImportedPairingOptions()
        pairing.match_list_path = pairs_file
        matching = pycolmap.FeatureMatchingOptions()
        matching.num_threads = THREADS
        pycolmap.match_image_pairs(
            database, matching_options=matching, pairing_options=pairing
        )
        sparse = os.path.join(folder, "sparse")
        os.makedirs(sparse)
        best = None
        for seed, angle in enumerate(START_ANGLES):
            options = pycolmap.IncrementalPipelineOptions()
            options.random_seed = seed
            options.num_threads = THREADS
            options.mapper.init_min_tri_angle = angle
            models = pycolmap.incremental_mapping(database, images, sparse, options)
            for model in models.values():
                if best is None or model.num_reg_images() > best.num_reg_images():
                    best = model
            if best is not None and best.num_reg_images() >= 0.95 * len(pictures):
                break

    placed = {}
    if best is not None:
        for image in best.images.values():
            if image.has_pose:
                viewmat = np.eye(4)
                viewmat[:3] = image.cam_from_world().matrix()
                intrinsics = best.cameras[image.camera_id].calibration_matrix()
                placed[image.name] = viewmat, intrinsics
    views = [
        View(frames[i], masks[i], *placed[name], frame=i)
        for i, name in enumerate(names)
        if name in placed
    ]
    if len(views) < 2 * len(frames) / 3:
        raise RuntimeError(f"COLMAP placed {len(views)} of {len(frames)} frames")
    if photo is not None:
        if "photo/photo.png" in placed:
            views.insert(0, View(*photo, *placed["photo/photo.png"], frame=-1))
        else:
            views = place_photo(views, photo)
    points = np.stack([point.xyz for point in best.points3D.values()])
    error = float(best.compute_mean_reprojection_error())
    return Scene(views, points, len(frames), error)


def place_photo(views: list[View], photo: tuple[np.ndarray, np.ndarray]) -> list[View]:
    """The views with the photo first, at the camera of the first frame, zoomed so that
    their masks match; without it if they do not, or if the first frame is missing."""
    first, (image, mask) = views[0], photo
    ours, its = _box(first.mask), _box(mask)
    zoom = math.sqrt(
        (its[2] - its[0])
        * (its[3] - its[1])
        / (ours[2] - ours[0])
        / (ours[3] - ours[1])
    )
    shift = [
        (its[i] + its[i + 2]) / 2 - zoom * (ours[i] + ours[i + 2]) / 2 for i in (0, 1)
    ]
    onto = np.array([[zoom, 0, shift[0]], [0, zoom, shift[1]], [0, 0, 1.0]])
    size = first.mask.shape[::-1]
    moved = cv2.warpAffine(mask, onto[:2], size, flags=cv2.WARP_INVERSE_MAP)
    a, b = first.mask > 127, moved > 127
    overlap = (a & b).sum() / (a | b).sum()
    if first.frame != 0 or overlap < PHOTO_OVERLAP:
        logger.warning(
            f"The orbit does not start from the photo ({100 * overlap:.0f}% overlap): "
            "the photo is not used"
        )
        return views
    return [View(image, mask, first.viewmat, onto @ first.intrinsics, -1), *views]


# ----------------------------------------------------------------------
# Cameras on a regular circle
# ----------------------------------------------------------------------


def circle(
    frames: list[np.ndarray],
    masks: list[np.ndarray],
    turn: float,
    photo: tuple[np.ndarray, np.ndarray] | None = None,
) -> Scene:
    """The scene of an orbit assumed to be a regular circle around a point the camera
    aims at: ``turn`` degrees from the first frame to the last (positive:
    counterclockwise seen from above). Its elevation and field of view are those for
    which the masks best agree on a 3D shape."""
    chosen = range(0, len(frames), max(1, len(frames) // 24))
    scale = SILHOUETTE_SIZE / max(masks[0].shape)
    small = [
        cv2.resize(masks[i], None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
        for i in chosen
    ]
    turns = [turn * i / (len(frames) - 1) for i in chosen]

    def agreement(elevation: float, fov: float) -> float:
        return _silhouette_overlap(_on_circle(small, small, turns, elevation, fov))

    best = max(
        (agreement(e, f), e, f) for e in range(-15, 46, 10) for f in (25, 40, 55)
    )
    for step in (5.0, 2.5, 1.0, 0.5):
        _, elevation, fov = best
        around = [(elevation + i * step, fov + j * step) for i, j in np.ndindex(3, 3)]
        around = [(e - step, f - step) for e, f in around]
        best = max([best] + [(agreement(e, f), e, f) for e, f in around])
    overlap, elevation, fov = best
    logger.info(
        f"Circle of {turn:+.0f} degrees: elevation {elevation:.0f}, field of view "
        f"{fov:.0f}, silhouettes {100 * overlap:.0f}% alike"
    )
    turns = [turn * i / (len(frames) - 1) for i in range(len(frames))]
    views = _on_circle(frames, masks, turns, elevation, fov)
    if photo is not None:
        views = place_photo(views, photo)
    return Scene(views, np.zeros((0, 3)), len(frames))


def _on_circle(
    images: list[np.ndarray],
    masks: list[np.ndarray],
    turns: list[float],
    elevation: float,
    fov: float,
) -> list[View]:
    """Views from a circle, ``turns`` degrees around the origin."""
    height, width = masks[0].shape
    focal = max(height, width) / 2 / math.tan(math.radians(fov / 2))
    intrinsics = np.array([[focal, 0, width / 2], [0, focal, height / 2], [0, 0, 1]])
    tilt = math.radians(elevation)
    views = []
    for i, (image, mask, turn) in enumerate(zip(images, masks, turns)):
        turned = math.radians(turn)
        back = np.array(
            [
                math.cos(tilt) * math.sin(turned),
                math.sin(tilt),
                math.cos(tilt) * math.cos(turned),
            ]
        )
        right = np.cross(UP, back)
        right /= np.linalg.norm(right)
        viewmat = np.eye(4)
        viewmat[:3, :3] = np.stack([right, -np.cross(back, right), -back])
        viewmat[2, 3] = 3.0
        views.append(View(image, mask, viewmat, intrinsics, frame=i))
    return views


def _silhouette_overlap(views: list[View]) -> float:
    """Mean overlap (intersection over union) of the masks with the silhouettes of the
    largest shape inside all of them."""
    middle, radius = _subject_ball(views)
    ticks = np.linspace(-1.1 * radius, 1.1 * radius, SILHOUETTE_GRID)
    points = np.stack(np.meshgrid(ticks, ticks, ticks), axis=-1).reshape(-1, 3) + middle
    for view in views:
        points = points[view.sees_subject(points)]
    if len(points) == 0:
        return 0.0
    overlaps = []
    for view in views:
        x, y = np.floor(view.project(points)[0].T).astype(int)
        covered = np.zeros(view.mask.shape, dtype=bool)
        covered[y, x] = True
        mask = view.mask > 127
        overlaps.append((covered & mask).sum() / (covered | mask).sum())
    return float(np.mean(overlaps))
