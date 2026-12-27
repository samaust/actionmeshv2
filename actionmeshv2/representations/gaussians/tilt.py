"""An asset made from a picture that was taken from below.

An image-to-3D model gives an upright asset, and does not tell where its camera was. For a
picture taken from below, the asset may look right only from a camera that is too high: a
level ground is not level for it. (From above, the one clip measured was right within a
degree.) Either the character was not upright, and the whole scene has to be turned, or the
shape of the asset is wrong in depth, which its picture does not tell. Then each of its
points slides along its line of sight until it stands as it should from the right camera:
the picture stays the same, and what goes away from the camera gets larger. Most often it is
some of both. A model of the human body, which sees the person in the same picture, tells
how much of each.
"""

import logging

import numpy as np
import torch
from actionmeshv2.representations.gaussians.bodies import BodyMotion, seen_by
from actionmeshv2.representations.gaussians.cameras import Cameras
from actionmeshv2.representations.gaussians.gaussians import (
    _quaternion_multiply,
    Gaussians,
)
from actionmeshv2.representations.gaussians.matching import Camera
from scipy.spatial import cKDTree
from scipy.spatial.transform import Rotation

logger = logging.getLogger("actionmeshv2")

SMALL = 3.0  # degrees that are not worth a correction: tools are not more precise
LARGE = 35.0  # degrees above which the asset, or the tilt, is something else
SOLID = 0.5  # opacity of the Gaussians that show where the asset is
STILL = 0.05  # share of an arm in a point of the skin, under which it tells the depth
SOME = 24  # frames that are compared with the body
BANDS = 16  # of the height, whose depths are compared with those of the body
ENDS = 0.05  # share of the points of a band left out in front, and behind
STEP = 0.25  # degrees between the angles that are tried


def tilt_of(camera: Camera, up: np.ndarray | None = None) -> float:
    """Degrees that a camera looks above the horizon (below: negative).

    Args:
        up: (3,) the normal of the ground, if not that of the asset (+Y).
    """
    normal = np.array([0, 1.0, 0]) if up is None else up / np.linalg.norm(up)
    return float(np.degrees(np.arcsin(np.clip(camera.viewmat[2, :3] @ normal, -1, 1))))


def set_level(
    frames: list[Gaussians],
    positions: np.ndarray,
    rotations: np.ndarray,
    cameras: Cameras,
    asset_frame: int,
    tilt: float,
    body: BodyMotion | None = None,
) -> tuple[list[Gaussians], np.ndarray, np.ndarray, Cameras]:
    """An animation for which +Y is up, straightened as far as a body tells, and the cameras
    that see it as before.

    It is not the asset that is made right, before it moves: ActionMeshV2 knows upright
    ones, and the frame of the asset tells less than all of them.

    Args:
        frames: (T,) the same Gaussians at every frame, those of an asset that is Y-up.
        positions, rotations: (T, K, 3) and (T, K, 3, 3) the nodes that moved them.
        cameras: That of each picture.
        asset_frame: The frame that shows the pose of the asset.
        tilt: Degrees that the camera of this frame really looked above the horizon.
        body: That of the same person, over the same frames. None: the shape of the asset
            is right, only the scene is turned.
    """
    camera = cameras[asset_frame]
    before = tilt_of(camera)
    missing = tilt - before
    if abs(missing) < SMALL:
        logger.info(
            f"The tilt of the camera is that of the asset within {SMALL:.0f} degrees"
        )
        return frames, positions, rotations, cameras
    if abs(missing) > LARGE:
        raise ValueError(
            f"the camera would be {abs(missing):.0f} degrees off for this asset: is the "
            "tilt right (above the horizon: positive), and the asset upright?"
        )
    feet = _feet(frames[asset_frame])
    straight, slide = camera, 0.0
    if body is not None:
        slide = _slide_to(frames, cameras, body, camera, feet, missing)
        straight = _higher(camera, feet, slide)
        slider = _Slider(camera, straight, feet)
        frames = [slider.gaussians(frame) for frame in frames]
        positions, rotations = slider.nodes(positions, rotations, asset_frame)
    logger.info(
        f"The camera looked {tilt:.0f} degrees above the horizon, not {before:.0f}: the "
        f"asset is straightened by {slide:.0f} degrees, "
        f"{'as the body tells' if body is not None else 'no body tells more'}, and the "
        f"scene turned by {missing - slide:.0f}"
    )
    level = _higher(straight, feet, missing - slide)
    # From the frame of the first to that of the last, both see the asset the same way.
    matrix = np.linalg.inv(level.viewmat) @ straight.viewmat
    turn, move = matrix[:3, :3], matrix[:3, 3]
    out = [frame.transformed(torch.from_numpy(matrix)) for frame in frames]
    moves = cameras.viewmats @ np.linalg.inv(camera.viewmat)
    return (
        out,
        (positions @ turn.T + move).astype(positions.dtype),
        (turn @ rotations @ turn.T).astype(rotations.dtype),
        Cameras(moves @ level.viewmat, cameras.intrinsics),
    )


class _Slider:
    """Moves points along their lines of sight, for a camera that looked higher.

    A point x, p from the old camera, goes to s p, in the frame of the new one. The upright
    plane through the feet, across the view, has to stay upright: with n its normal, from
    the old camera, m from the new one and f the feet, m.(s p) = m.f there. What is d in
    front of the plane stays in front of it, d s now: s = m.f / (m.p - d). This is a
    projective map: what is straight stays so.

    Args:
        old, new: The cameras.
        feet: (3,) a point that both see at the same place.
    """

    def __init__(self, old: Camera, new: Camera, feet: np.ndarray):
        self.old, self.new = old.viewmat, new.viewmat
        axes, forward = self.old[:3, :3], _forward(old)
        place = axes @ feet + self.old[:3, 3]
        normal, level = axes @ forward, self.new[:3, :3] @ forward
        self.slope, self.offset = level - normal, normal @ place
        self.far = level @ place

    def factors(self, points: np.ndarray) -> np.ndarray:
        """(N,) how many times as far (N, 3) points, in front of the old camera, go."""
        return self.far / np.maximum(points @ self.slope + self.offset, 0.2 * self.far)

    def __call__(self, points: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """(N, 3) where points of the scene go, and (N, 3, 3) the derivative there."""
        old, new, slope = (
            torch.from_numpy(x).to(points.device)
            for x in (self.old, self.new, self.slope)
        )
        seen = points.double() @ old[:3, :3].T + old[:3, 3]
        # Never behind the camera: only stray points are so close to it.
        below = (seen @ slope + self.offset).clamp(min=0.2 * self.far)
        s = self.far / below
        out = (s[:, None] * seen - new[:3, 3]) @ new[:3, :3]
        slopes = seen[:, :, None] * (-(s / below)[:, None] * slope)[:, None]
        slopes = slopes + s[:, None, None] * torch.eye(3).to(slopes)
        return out, new[:3, :3].T @ slopes @ old[:3, :3]

    def gaussians(self, frame: Gaussians) -> Gaussians:
        """The same Gaussians. Each keeps its axes, turned, and gets larger along them: so
        they stay the same from one frame to the next."""
        places, slopes = self(frame.positions)
        turns = _closest_rotations(slopes)
        spins = torch.from_numpy(
            Rotation.from_matrix(turns.cpu().numpy()).as_quat()[:, [3, 0, 1, 2]]
        ).to(places)
        own = Rotation.from_quat(
            frame.rotations.double().cpu().numpy()[:, [1, 2, 3, 0]]
        ).as_matrix()
        own = torch.from_numpy(own).to(places)
        # Along each axis, as it is after the turn.
        larger = torch.einsum("nji,nkj,nkl,nli->ni", own, turns, slopes, own)
        return Gaussians(
            places.to(frame.positions.dtype),
            _quaternion_multiply(spins.to(frame.rotations.dtype), frame.rotations),
            frame.scales * larger.to(frame.scales.dtype),
            frame.opacities,
            frame.colors,
        )

    def nodes(
        self, positions: np.ndarray, rotations: np.ndarray, asset_frame: int
    ) -> tuple[np.ndarray, np.ndarray]:
        """The (T, K, 3) nodes, and their (T, K, 3, 3) rotations from the asset."""
        count, size = positions.shape[:2]
        places, slopes = self(torch.from_numpy(positions.reshape(-1, 3)))
        turns = _closest_rotations(slopes).reshape(count, size, 3, 3).numpy()
        rotations = turns @ rotations @ turns[asset_frame].transpose(0, 2, 1)
        places = places.reshape(count, size, 3).numpy()
        return places.astype(positions.dtype), rotations.astype(np.float32)


def _slide_to(
    frames: list[Gaussians],
    cameras: Cameras,
    body: BodyMotion,
    camera: Camera,
    feet: np.ndarray,
    missing: float,
) -> float:
    """Degrees, from 0 to those that are missing, by which to straighten an animation for
    its depths to be those of a body, from the feet to the head, in most frames."""
    steps = 1 + int(np.ceil(abs(missing) / STEP))
    angles = np.linspace(0, missing, steps)
    sliders = [_Slider(camera, _higher(camera, feet, x), feet) for x in angles]
    solid = (frames[0].opacities >= SOLID).cpu().numpy()
    costs = []
    for t in np.unique(np.linspace(0, len(frames) - 1, SOME).astype(int)):
        points = frames[t].positions.double().cpu().numpy()[solid]
        bands = _depths(points, cameras[t], seen_by(body, cameras[t], t), body.arms)
        if bands is None:
            continue
        middles, ratios = bands
        # Seen from the camera of the asset, whose map it is.
        between = camera.viewmat @ np.linalg.inv(cameras[t].viewmat)
        middles = middles @ between[:3, :3].T + between[:3, 3]
        gaps = np.array([ratios - np.log(x.factors(middles)) for x in sliders])
        gaps -= np.median(gaps, axis=1, keepdims=True)
        costs.append(np.abs(gaps).mean(axis=1))
    if len(costs) < 3:
        raise ValueError("the body (--body) is not where the main asset is")
    best = np.argmin(costs, axis=1)
    chosen = int(np.median(best))
    costs = np.mean(costs, axis=0)
    logger.info(
        "Depths of the main asset off those of the body, from the feet to the head: by "
        f"{100 * costs[0]:.1f}%, {100 * costs[chosen]:.1f}% once straightened by "
        f"{angles[chosen]:.1f} degrees ({min(angles[best], key=abs):.1f} to "
        f"{max(angles[best], key=abs):.1f} at each frame)"
    )
    return float(angles[chosen])


def _depths(
    points: np.ndarray, camera: Camera, skin: np.ndarray, arms: np.ndarray
) -> tuple[np.ndarray, np.ndarray] | None:
    """The middle of each band of the height of a person, but the arms, (B, 3) in front of
    the camera, and (B,) the logarithm of how much farther a body has it, up to a constant.

    Args:
        points: (N, 3) the person in the scene.
        skin: (V, 3) the body in front of the camera, at any size.
        arms: (V,) how much of an arm it is.
    """
    points = points @ camera.viewmat[:3, :3].T + camera.viewmat[:3, 3]
    skin = skin * np.median(points[:, 2]) / np.median(skin[:, 2])
    # Clothes hang there, and the arms of an asset may be anywhere.
    points = points[arms[cKDTree(skin).query(points)[1]] < STILL]
    skin = skin[arms < STILL]
    heights = [x[:, 1] / x[:, 2] for x in (points, skin)]
    low, high = heights[1].min(), heights[1].max()
    bands = [((h - low) / (high - low) * BANDS).astype(int) for h in heights]
    middles, ratios = [], []
    for k in range(BANDS):
        a, b = points[bands[0] == k], skin[bands[1] == k]
        if min(len(a), len(b)) < 10:
            continue
        # Halfway from the front to the back: clothes, and hair, are on both sides.
        depths = [np.quantile(x[:, 2], [ENDS, 1 - ENDS]).mean() for x in (a, b)]
        middle = np.append(np.median(a[:, :2] / a[:, 2:], axis=0), 1.0)
        middles.append(middle * depths[0])
        ratios.append(np.log(depths[1] / depths[0]))
    if len(middles) < BANDS / 2:
        return None
    return np.array(middles), np.array(ratios)


def _higher(camera: Camera, feet: np.ndarray, angle: float) -> Camera:
    """A camera turned, about the feet, to look higher by some degrees."""
    aside = np.cross(_forward(camera), [0, 1.0, 0])
    turn = Rotation.from_rotvec(np.radians(-angle) * aside).as_matrix()
    axes, move = camera.viewmat[:3, :3], camera.viewmat[:3, 3]
    new = np.eye(4)
    new[:3, :3] = axes @ turn
    new[:3, 3] = axes @ feet + move - new[:3, :3] @ feet
    return Camera(new, camera.intrinsics)


def _forward(camera: Camera) -> np.ndarray:
    """(3,) the level direction of the view."""
    forward = camera.viewmat[2, :3] * [1, 0, 1]
    return forward / np.linalg.norm(forward)


def _closest_rotations(matrices: torch.Tensor) -> torch.Tensor:
    """(N, 3, 3) the rotations closest to matrices that are not far from one, but for their
    size (Newton)."""
    sizes = torch.linalg.det(matrices).pow(1 / 3)
    out = matrices / sizes[:, None, None]
    for _ in range(6):
        out = (out + torch.linalg.inv(out).mT) / 2
    return out


def _feet(gaussians: Gaussians) -> np.ndarray:
    """(3,) the middle of the lowest points of an asset."""
    solid = gaussians.positions[gaussians.opacities >= SOLID].double().cpu().numpy()
    soles = solid[solid[:, 1] <= np.quantile(solid[:, 1], 0.01)]
    return (soles.min(axis=0) + soles.max(axis=0)) / 2
