"""An asset made from a picture that was taken from below.

An image-to-3D model gives an upright asset, and does not tell where its camera was. For a
picture taken from below, the asset may look right only from a camera that is too high: a
level ground is not level for it. (From above, the one clip measured was right within a
degree.) If the tilt of the camera is known, the asset can be set right: turned by what is
missing, it would lean, so each of its points slides along its line of sight until it stands
upright again. The picture stays the same; what goes away from the camera gets larger.
"""

import logging

import numpy as np
import torch
from actionmeshv2.representations.gaussians.gaussians import Gaussians
from actionmeshv2.representations.gaussians.matching import Camera
from scipy.spatial.transform import Rotation

logger = logging.getLogger("actionmeshv2")

SMALL = 3.0  # degrees that are not worth a correction: tools are not more precise
LARGE = 35.0  # degrees above which the asset, or the tilt, is something else
CHUNK = 100_000


def tilt_of(camera: Camera, up: np.ndarray | None = None) -> float:
    """Degrees that a camera looks above the horizon (below: negative).

    Args:
        up: (3,) the normal of the ground, if not that of the asset (+Y).
    """
    normal = np.array([0, 1.0, 0]) if up is None else up / np.linalg.norm(up)
    return float(np.degrees(np.arcsin(np.clip(camera.viewmat[2, :3] @ normal, -1, 1))))


def straighten(
    gaussians: Gaussians, camera: Camera, tilt: float
) -> tuple[Gaussians, Camera]:
    """An asset that looks the same from a camera of another tilt, still upright, its feet
    where they were; and this camera.

    Args:
        gaussians: The asset, Y-up.
        camera: The one that matches it (``matching.match_camera``).
        tilt: Degrees that the camera really looked above the horizon.
    """
    missing = tilt - tilt_of(camera)
    if abs(missing) < SMALL:
        logger.info(
            f"The tilt of the camera is that of the asset within {SMALL:.0f} degrees"
        )
        return gaussians, camera
    if abs(missing) > LARGE:
        raise ValueError(
            f"the camera would be {abs(missing):.0f} degrees off for this asset: is the "
            "tilt right (above the horizon: positive), and the asset upright?"
        )
    axes, move = camera.viewmat[:3, :3], camera.viewmat[:3, 3]
    forward = axes[2] * [1, 0, 1]
    forward /= np.linalg.norm(forward)
    aside = np.cross(forward, [0, 1.0, 0])
    # Seen from the camera, all turns about the feet: up goes away from it.
    turn = Rotation.from_rotvec(np.radians(-missing) * aside).as_matrix()
    feet = _feet(gaussians)
    new = np.eye(4)
    new[:3, :3] = axes @ turn
    new[:3, 3] = axes @ feet + move - new[:3, :3] @ feet
    straight = Camera(new, camera.intrinsics)
    found = tilt_of(straight)
    assert abs(found - tilt) < 0.1, (found, tilt)
    logger.info(
        f"The camera looked {tilt:.0f} degrees above the horizon, not "
        f"{tilt_of(camera):.0f}: the asset is made upright for it"
    )
    return _slid(gaussians, camera.viewmat, new, forward, feet), straight


def _slid(
    gaussians: Gaussians,
    old: np.ndarray,
    new: np.ndarray,
    forward: np.ndarray,
    feet: np.ndarray,
) -> Gaussians:
    """The Gaussians, each moved along its line of sight.

    A point x, p from the old camera, goes to s p, in the frame of the new one. The upright
    plane through the feet, across the view, has to stay upright: with n its normal, from
    the old camera, m from the new one and f the feet, m.(s p) = m.f there. What is d in
    front of the plane stays in front of it, d s now: s = m.f / (m.p - d). This is a
    projective map: what is straight stays so.

    Args:
        old, new: (4, 4) world-to-camera matrices.
        forward: (3,) level direction of the view.
        feet: (3,) a point that both see at the same place.
    """
    device, kind = gaussians.positions.device, gaussians.positions.dtype
    n, m = old[:3, :3] @ forward, new[:3, :3] @ forward
    f = old[:3, :3] @ feet + old[:3, 3]
    points = gaussians.positions.double().cpu().numpy() @ old[:3, :3].T + old[:3, 3]
    below = points @ (m - n) + n @ f
    least = 0.2 * (m @ f)
    solid = gaussians.opacities.cpu().numpy() >= 0.5
    if (below[solid] <= least).any():
        raise ValueError(
            "the asset is too near its camera, or too large, for this tilt"
        )
    below = np.maximum(below, least)
    s = (m @ f) / below
    back = new[:3, :3].T
    positions = (s[:, None] * points - new[:3, 3]) @ back.T
    # The derivative of the map, for their shapes.
    slopes = -(s / below)[:, None] * (m - n)
    slopes = s[:, None, None] * np.eye(3) + points[:, :, None] * slopes[:, None]
    slopes = back @ slopes @ old[:3, :3]
    turns = gaussians.rotations.double().cpu().numpy()[:, [1, 2, 3, 0]]
    turns = Rotation.from_quat(turns).as_matrix()
    spread = gaussians.scales.double().cpu().numpy()
    axes, scales = [], []
    for part in np.array_split(np.arange(len(points)), len(points) // CHUNK + 1):
        u, size, _ = np.linalg.svd(slopes[part] @ turns[part] * spread[part, None])
        u[:, :, 2] *= np.linalg.det(u)[:, None]
        axes.append(u)
        scales.append(size)
    quaternions = Rotation.from_matrix(np.concatenate(axes)).as_quat()[:, [3, 0, 1, 2]]
    return Gaussians(
        torch.from_numpy(positions).to(device, kind),
        torch.from_numpy(quaternions).to(device, gaussians.rotations.dtype),
        torch.from_numpy(np.concatenate(scales)).to(device, gaussians.scales.dtype),
        gaussians.opacities,
        gaussians.colors,
    )


def _feet(gaussians: Gaussians) -> np.ndarray:
    """(3,) the middle of the lowest points of an asset."""
    solid = gaussians.positions[gaussians.opacities >= 0.5].double().cpu().numpy()
    soles = solid[solid[:, 1] <= np.quantile(solid[:, 1], 0.01)]
    return (soles.min(axis=0) + soles.max(axis=0)) / 2
