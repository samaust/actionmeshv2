"""The camera of a video at every frame, when it moves.

``matching.match_camera`` finds the camera that sees the main asset in one frame. How it
moves from there is not told by the asset, which moves too, but by what is around: it
comes from another tool. ViPE (https://github.com/nv-tlabs/vipe) gives it with the depths of
the pictures, which tell how large its world is beside that of the asset.
"""

import glob
import logging
import os
import tempfile
import zipfile
from collections.abc import Callable
from dataclasses import dataclass

import numpy as np
from actionmeshv2.representations.gaussians.gaussians import Gaussians
from actionmeshv2.representations.gaussians.matching import Camera
from actionmeshv2.representations.gaussians.steady import slowly
from scipy.ndimage import binary_erosion
from scipy.spatial.transform import Rotation

logger = logging.getLogger("actionmeshv2")

CELL = 8  # pixels of the squares in which depths are compared
FEWEST = 20  # squares needed
LASTING = 10.0  # frames of the shortest change of the place of the camera


@dataclass
class CameraMotion:
    """How a camera moves, in a world and a unit of its own.

    Attributes:
        viewmats: (T, 4, 4) world-to-camera matrices.
        fov: Degrees that the pictures span horizontally.
        depth: Gives the (H, W) depths of the picture of a frame, in the same unit; the
            size does not have to be that of the picture.
    """

    viewmats: np.ndarray
    fov: float
    depth: Callable[[int], np.ndarray]


@dataclass
class Cameras:
    """The camera of every frame, OpenCV convention.

    Attributes:
        viewmats: (T, 4, 4) world-to-camera matrices.
        intrinsics: (3, 3), in pixels of the picture.
    """

    viewmats: np.ndarray
    intrinsics: np.ndarray

    @staticmethod
    def still(camera: Camera, count: int) -> "Cameras":
        """The same camera at ``count`` frames."""
        return Cameras(np.tile(camera.viewmat, (count, 1, 1)), camera.intrinsics)

    def __getitem__(self, t: int) -> Camera:
        return Camera(self.viewmats[t], self.intrinsics)

    @property
    def axes(self) -> np.ndarray:
        """(T, 3, 3) rotations to the camera."""
        return self.viewmats[:, :3, :3]

    @property
    def eyes(self) -> np.ndarray:
        """(T, 3) places of the camera."""
        return -np.einsum("tji,tj->ti", self.axes, self.viewmats[:, :3, 3])

    def project(
        self, points: np.ndarray, frames: np.ndarray
    ) -> tuple[np.ndarray, np.ndarray]:
        """(N, 2) pixels and (N,) depths of (N, 3) points, each at a frame of its own."""
        seen = np.einsum("nij,nj->ni", self.axes[frames], points)
        seen += self.viewmats[frames, :3, 3]
        pixels = seen @ self.intrinsics.T
        return pixels[:, :2] / pixels[:, 2:], seen[:, 2]

    def lift(
        self, pixels: np.ndarray, depths: np.ndarray, frames: np.ndarray
    ) -> np.ndarray:
        """(N, 3) points at (N, 2) pixels and (N,) depths, each at a frame of its own."""
        rays = np.column_stack([pixels, np.ones(len(pixels))])
        seen = depths[:, None] * np.linalg.solve(self.intrinsics, rays.T).T
        seen -= self.viewmats[frames, :3, 3]
        return np.einsum("nji,nj->ni", self.axes[frames], seen)

    def as_if_still(self, frame: int) -> np.ndarray:
        """(T, 4, 4) motions to the scene of what was found as if the camera had stayed
        where it is at a frame."""
        return np.linalg.inv(self.viewmats) @ self.viewmats[frame]


def towards(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """(3, 3) the smallest rotation from a direction to another."""
    a, b = a / np.linalg.norm(a), b / np.linalg.norm(b)
    axis = np.cross(a, b)
    sine = np.linalg.norm(axis)
    if sine < 1e-9:
        return np.eye(3)
    return Rotation.from_rotvec(axis / sine * np.arctan2(sine, a @ b)).as_matrix()


def _steady_path(viewmats: np.ndarray) -> np.ndarray:
    """(T, 4, 4) the path of a camera whose place does not tremble. From frame to frame, a
    small step aside and a small turn show nearly the same: what is told of a path goes
    from one to the other, and what is near the camera with it. The background, which tells
    the path, stays where it is in the pictures."""
    count = len(viewmats)
    path = Cameras(viewmats, np.eye(3))
    eyes, axes = path.eyes, path.axes
    calm = slowly(eyes, LASTING, np.ones(count))
    # How far the background is: where the steps and the turns make up for each other.
    aside = axes[count // 2, :2]
    steps, turns = (np.diff(x @ aside.T, 2, axis=0) for x in (eyes, axes[:, 2]))
    both = abs((steps * turns).sum())
    if count < 3 or both < 1e-12:
        return viewmats
    far = (steps**2).sum() / both
    out = viewmats.copy()
    for t, (eye, axis) in enumerate(zip(calm, axes, strict=True)):
        turn = towards(axis[2], eyes[t] + far * axis[2] - eye)
        out[t, :3, :3] = axis @ turn.T
        out[t, :3, 3] = -out[t, :3, :3] @ eye
    return out


def moving(
    motion: CameraMotion,
    camera: Camera,
    frame: int,
    asset: Gaussians,
    mask: np.ndarray,
) -> Cameras:
    """The cameras of all frames, in the scene of an asset, from that of one frame.

    Args:
        motion: How the camera moves.
        camera: That of ``frame`` (``match_camera``).
        frame: The frame that shows the asset in its pose.
        asset: The Gaussians of the asset.
        mask: (H, W) booleans, where this frame shows it.
    """
    scale = _scale(motion.depth(frame), camera, asset, mask)
    path = _steady_path(motion.viewmats)
    steps = path @ np.linalg.inv(path[frame])
    steps[:, :3, 3] *= scale
    cameras = Cameras(steps @ camera.viewmat, camera.intrinsics)
    eyes = cameras.eyes
    turns = np.einsum("tij,ij->t", steps[:, :3, :3], np.eye(3))
    logger.info(
        "Camera: moves by up to "
        f"{np.linalg.norm(eyes - eyes[frame], axis=1).max():.2f} units of the asset, "
        f"turns by up to {np.degrees(np.arccos(((turns.min() - 1) / 2).clip(-1, 1))):.1f}"
        " degrees"
    )
    return cameras


def _scale(
    depths: np.ndarray, camera: Camera, asset: Gaussians, mask: np.ndarray
) -> float:
    """Units of the asset in one of a (H, W) depth map, from the front of the asset."""
    solid = asset.positions[asset.opacities >= 0.5].double().cpu().numpy()
    pixels, ours = camera.project(solid)
    height, width = mask.shape
    # Its nearest point in every square of the picture.
    rows, columns = (height - 1) // CELL + 1, (width - 1) // CELL + 1
    cells = np.floor(pixels / CELL).astype(int)
    inside = ((cells >= 0) & (cells < [columns, rows])).all(axis=1)
    cells, ours = cells[inside], ours[inside]
    front = np.full((rows, columns), np.inf)
    np.minimum.at(front, (cells[:, 1], cells[:, 0]), ours)
    y, x = np.meshgrid(
        (np.arange(rows) + 0.5) * CELL, (np.arange(columns) + 0.5) * CELL, indexing="ij"
    )
    y, x = y.clip(0, height - 1), x.clip(0, width - 1)
    sure = binary_erosion(mask, iterations=CELL // 2)[y.astype(int), x.astype(int)]
    theirs = depths[
        (y / height * depths.shape[0]).astype(int),
        (x / width * depths.shape[1]).astype(int),
    ]
    sure &= np.isfinite(front) & np.isfinite(theirs) & (theirs > 0)
    if sure.sum() < FEWEST:
        raise ValueError("the depths of the camera's motion do not show the main asset")
    return float(np.median(front[sure] / theirs[sure]))


def load_vipe(folder: str, frames: np.ndarray, name: str | None = None) -> CameraMotion:
    """The motion of the camera in the results of ViPE.

    Args:
        folder: Its output folder, with ``pose/``, ``intrinsics/`` and ``depth/``.
        frames: (T,) the frames of the video to keep.
        name: That of the video, without its extension, if there are results for several.
    """
    found = sorted(glob.glob(os.path.join(folder, "pose", "*.npz")))
    names = [os.path.splitext(os.path.basename(path))[0] for path in found]
    if len(names) > 1 and name in names:
        names = [name]
    if len(names) != 1:
        raise ValueError(f"{folder}: results for {names or 'no video'}, one is needed")
    sequence = names[0]
    poses = np.load(os.path.join(folder, "pose", f"{sequence}.npz"))
    known = {int(t): i for i, t in enumerate(poses["inds"])}
    missing = [int(t) for t in frames if int(t) not in known]
    if missing:
        raise ValueError(f"{folder}: no camera for frames {missing[:5]}")
    into_world = poses["data"][[known[int(t)] for t in frames]].astype(float)

    path = os.path.join(folder, "intrinsics", f"{sequence}_camera.txt")
    if os.path.exists(path):
        with open(path) as file:
            kinds = {line.split(":")[1].strip() for line in file if ":" in line}
        if kinds - {"PINHOLE"}:
            raise ValueError(f"{path}: only pinhole cameras are supported, not {kinds}")
    values = np.load(os.path.join(folder, "intrinsics", f"{sequence}.npz"))["data"]
    focal, _, middle, _ = np.median(values, axis=0)
    fov = 2 * np.degrees(np.arctan(middle / focal))
    archive = os.path.join(folder, "depth", f"{sequence}.zip")
    return CameraMotion(
        np.linalg.inv(into_world), float(fov), lambda t: _depth(archive, int(frames[t]))
    )


def _depth(archive: str, frame: int) -> np.ndarray:
    """(H, W) depths of a frame, from a zip of EXR images."""
    try:
        import OpenImageIO  # only here: OpenCV may come without EXR
    except ImportError as error:
        raise ImportError("to read ViPE's depths: pip install OpenImageIO") from error

    with tempfile.TemporaryDirectory() as folder:
        path = os.path.join(folder, "depth.exr")
        with zipfile.ZipFile(archive) as file, open(path, "wb") as out:
            out.write(file.read(f"{frame:05d}.exr"))
        image = OpenImageIO.ImageBuf(path).get_pixels(OpenImageIO.FLOAT)
    if image is None:
        raise ValueError(f"{archive}: cannot read the depths of frame {frame}")
    return image[..., 0].astype(float)
