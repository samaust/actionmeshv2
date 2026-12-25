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

import numpy as np
import torch
from actionmeshv2.representations.gaussians.cameras import Cameras
from actionmeshv2.representations.gaussians.gaussians import (
    _quaternion_multiply,
    Gaussians,
)
from scipy import sparse
from scipy.spatial import cKDTree
from scipy.spatial.transform import Rotation

logger = logging.getLogger("actionmeshv2")

NEAREST = 4  # points of the skin that a Gaussian is tied to
RINGS = 2  # of neighbors around a point of the skin, which tell how it turns
STEPS = 30  # to place the body on the asset
STILL = 0.05  # share of an arm in a point, under which it belongs to the trunk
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
    """

    vertices: np.ndarray
    faces: np.ndarray
    arms: np.ndarray
    focals: np.ndarray
    center: np.ndarray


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
    )


def follow_arms(
    frames: list[Gaussians],
    positions: np.ndarray,
    rotations: np.ndarray,
    body: BodyMotion,
    cameras: Cameras,
    asset_frame: int = 0,
) -> tuple[list[Gaussians], np.ndarray, np.ndarray]:
    """The same Gaussians, their arms moved as those of a body, and the nodes with them.

    Args:
        frames: (T,) the same Gaussians at every frame.
        positions, rotations: (T, K, 3) and (T, K, 3, 3) the nodes that moved them.
        body: That of the same person, over the same frames.
        cameras: That of each picture.
        asset_frame: The frame that shows the pose of the asset, which is left as it is.
    """
    posed = frames[asset_frame]
    centers = posed.positions.double().cpu().numpy()
    solid = centers[(posed.opacities > SOLID).cpu().numpy()]
    skin = _in_scene(body, cameras)
    skin = _on_asset(skin, solid, body.arms, cameras, asset_frame)
    links = _neighbors(body.faces, skin.shape[1])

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
    turns = _turns(skin, asset_frame, links)

    ties = _Ties(skin[asset_frame], body.arms, positions[asset_frame])
    moved, turned = ties.moved(skin, turns)
    share = ties.arms[None, :, None]
    new_positions = (1 - share) * positions + share * moved
    turned = turned @ rotations[asset_frame]
    new_rotations = _between(rotations, turned, ties.arms)

    ties = _Ties(skin[asset_frame], body.arms, centers)
    out = []
    changes = []
    chosen = np.flatnonzero(ties.arms > 0)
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
    )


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
        turn = _towards(middle, ray)
        seen = (vertices - middle) @ turn.T + place
        out[t] = seen @ cameras.axes[t] + cameras.eyes[t]
    return out


def _towards(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """(3, 3) the smallest rotation from a direction to another."""
    a, b = a / np.linalg.norm(a), b / np.linalg.norm(b)
    axis = np.cross(a, b)
    sine = np.linalg.norm(axis)
    if sine < 1e-9:
        return np.eye(3)
    return Rotation.from_rotvec(axis / sine * np.arctan2(sine, a @ b)).as_matrix()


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
