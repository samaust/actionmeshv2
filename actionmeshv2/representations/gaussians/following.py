"""Corrects the motion of skinned Gaussians with the video that they follow.

ActionMeshV2 generates the motion of the nodes from features of the video, never compared
to its pictures: it drifts, by more the further from the frame of the asset, until the
character is beside its own outline. Here renders of the Gaussians are compared to the
pictures, by their outline and their colors, and the nodes moved and turned to match:

1. each Gaussian follows the nodes that stay close to it at every frame, so that an arm does
   not take the body along;
2. nodes that stay close to each other move together, as rigidly as possible;
3. each frame starts from the correction of the one before, going away from the frame of
   the asset, which is exact and stays as it is;
4. the corrections then change smoothly over the frames.

One camera hardly shows depth: errors along its rays are corrected by the second point only.
"""

import logging

import numpy as np
import torch
from actionmeshv2.representations.gaussians.cameras import Cameras
from actionmeshv2.representations.gaussians.gaussians import (
    _quaternion_multiply,
    Gaussians,
    rasterize,
)
from actionmeshv2.representations.gaussians.matching import _window
from actionmeshv2.representations.gaussians.steady import HELD, slowly
from PIL import Image
from scipy.ndimage import binary_dilation

logger: logging.Logger = logging.getLogger("actionmeshv2")

SIZE = 192  # pixels of the pictures compared
MARGIN = 1.35  # their side, in lengths of the character
STEPS, DECAY = 60, 0.97  # of the optimizer for each frame
STEP = 0.003  # of the nodes, in heights of the asset
NEAREST = 6  # nodes that a Gaussian follows, and that a node is tied to
COLOR = 1.0  # weight of the colors, relative to the outline
RIGID, STEADY, TURNING = 3.0, 0.2, 0.02  # weights of what keeps the nodes together
AROUND, BESIDE = 4.0, 4  # weight of the pixels this close to what hides the character
MAX_LIGHT = 1.6  # gain of the colors
LASTING = 7.0  # frames of the shortest change of a correction
MIN_SEEN = 0.02  # part of the picture that shows the character, for it to be followed


def follow_video(
    frames: list[Gaussians],
    positions: np.ndarray,
    rotations: np.ndarray,
    pictures: list[Image.Image],
    hidden: list[np.ndarray],
    cameras: Cameras,
    asset_frame: int = 0,
    device: torch.device | str = "cuda",
) -> tuple[list[Gaussians], np.ndarray, np.ndarray]:
    """The same Gaussians, moved to match the pictures, and the nodes with them.

    Args:
        frames: (T,) the same Gaussians at every frame (see ``skin_gaussians``).
        positions, rotations: (T, K, 3) and (T, K, 3, 3) the nodes that moved them.
        pictures: (T,) RGBA, the mask of the character as their alpha.
        hidden: (T,) (H, W) booleans, where something may hide it.
        cameras: That of each picture.
        asset_frame: The frame to leave as it is.
    """
    follower = _Follower(frames, positions, cameras, device)
    count, num_nodes = positions.shape[:2]
    moves = torch.zeros(count, num_nodes, 3, device=device)
    turns = torch.zeros(count, num_nodes, 3, device=device)
    for side in (range(asset_frame + 1, count), range(asset_frame - 1, -1, -1)):
        move, turn = moves[asset_frame], turns[asset_frame]
        for t in side:
            move, turn = follower.follow(t, move, turn, pictures[t], hidden[t])
            moves[t], turns[t] = move, turn
    # Each frame is matched to its picture alone, so what is found trembles.
    trust = np.ones(count)
    trust[asset_frame] = HELD
    moves, turns = (
        torch.from_numpy(slowly(x.double().cpu().numpy(), LASTING, trust)).to(x)
        for x in (moves, turns)
    )

    out = []
    with torch.no_grad():
        for t, frame in enumerate(frames):
            centers, quaternions = follower.posed(t, moves[t], turns[t])
            out.append(
                Gaussians(
                    centers.cpu().to(frame.positions.dtype),
                    quaternions.cpu().to(frame.rotations.dtype),
                    frame.scales,
                    frame.opacities,
                    frame.colors,
                )
                if t != asset_frame
                else frame
            )
    height = np.ptp(positions[asset_frame], axis=0).max()
    far = moves.norm(dim=2).mean(dim=1).cpu().numpy() / height
    logger.info(
        "Motion corrected with the video: nodes moved by "
        f"{100 * far.mean():.1f}% of the height, {100 * far.max():.1f}% at frame "
        f"{far.argmax()}"
    )
    turned = _rotations(turns).cpu().numpy() @ rotations
    return out, (positions + moves.cpu().numpy()), turned.astype(rotations.dtype)


class _Follower:
    """The Gaussians and the nodes that they follow.

    Args:
        frames, positions, cameras, device: See ``follow_video``.
    """

    def __init__(
        self,
        frames: list[Gaussians],
        positions: np.ndarray,
        cameras: Cameras,
        device: torch.device | str,
    ):
        self.frames, self.cameras, self.device = frames, cameras, device
        self.nodes = torch.from_numpy(np.asarray(positions)).float().to(device)
        self.height = float((self.nodes[0].amax(0) - self.nodes[0].amin(0)).max())
        # The nodes that stay the closest to each other.
        apart = torch.cdist(self.nodes, self.nodes).amax(dim=0)
        apart.fill_diagonal_(float("inf"))
        self.spacing = float(apart.amin(dim=1).median())
        gaps, ties = apart.topk(NEAREST, largest=False)
        self.ties = ties
        self.stiffness = (self.spacing / gaps).clamp(max=1) ** 2
        # And to each Gaussian.
        some = np.unique(np.linspace(0, len(frames) - 1, 10).astype(int))
        furthest = torch.zeros(len(frames[0]), len(self.nodes[0]), device=device)
        for t in some:
            centers = frames[t].positions.float().to(device)
            furthest = torch.maximum(furthest, torch.cdist(centers, self.nodes[t]))
        gaps, self.nearest = furthest.topk(NEAREST, largest=False)
        weights = ((gaps - gaps[:, :1]) / self.spacing) ** 2
        weights = torch.exp(-0.5 * (weights + (gaps / (2 * self.spacing)) ** 2))
        weights = weights.clamp(min=1e-12)  # far from every node: the nearest ones
        self.weights = weights / weights.sum(dim=1, keepdim=True)

    def posed(
        self, t: int, move: torch.Tensor, turn: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """(N, 3) centers and (N, 4) quaternions of the Gaussians of a frame, its nodes
        moved by (K, 3) and turned by (K, 3) rotation vectors."""
        frame, nodes = self.frames[t], self.nodes[t][self.nearest]
        centers = frame.positions.float().to(self.device)
        turned = torch.einsum(
            "nkij,nkj->nki", _rotations(turn)[self.nearest], centers[:, None] - nodes
        )
        weights = self.weights[..., None]
        centers = (weights * (turned + nodes + move[self.nearest])).sum(dim=1)
        mean = (weights * turn[self.nearest]).sum(dim=1)
        angle = (mean.square().sum(dim=1, keepdim=True) + 1e-12).sqrt()
        axis = (angle / 2).sin() * mean / angle
        quaternions = torch.cat([(angle / 2).cos(), axis], dim=1)
        rotations = frame.rotations.float().to(self.device)
        return centers, _quaternion_multiply(quaternions, rotations)

    def follow(
        self,
        t: int,
        start: torch.Tensor,
        start_turn: torch.Tensor,
        picture: Image.Image,
        hidden: np.ndarray,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """(K, 3) moves and turns of the nodes of a frame, from those of the one before,
        for the character to match its picture."""
        alpha = np.asarray(picture.getchannel("A"))
        if not (alpha > 127).any():
            return start, start_turn
        box = _window(alpha, MARGIN)
        target, seen = self._target(picture, hidden, box)
        mask, area = target[..., 3:], target[..., 3].sum()
        if (mask * seen).sum() < MIN_SEEN * SIZE**2:
            return start, start_turn
        camera = self.cameras[t]
        view = torch.from_numpy(camera.viewmat[None]).float().to(self.device)
        pixels = camera.cropped(box, SIZE)[None]
        pixels = torch.from_numpy(pixels).float().to(self.device)
        frame = self.frames[t].to(self.device)
        nodes = self.nodes[t]
        arms = nodes[:, None] - nodes[self.ties]  # (K, NEAREST, 3)

        move = start.clone().requires_grad_()
        turn = start_turn.clone().requires_grad_()
        step = STEP * self.height
        optimizer = torch.optim.Adam(
            [
                {"params": [move], "lr": step},
                {"params": [turn], "lr": 0.5 * step / self.spacing},
            ],
            betas=(0.8, 0.95),
        )
        schedule = torch.optim.lr_scheduler.ExponentialLR(optimizer, DECAY)
        with torch.enable_grad():
            for _ in range(STEPS):
                centers, quaternions = self.posed(t, move, turn)
                shown = Gaussians(
                    centers, quaternions, frame.scales, frame.opacities, frame.colors
                )
                colors, alphas = (x[0] for x in rasterize(shown, view, pixels, SIZE))
                with torch.no_grad():  # the light of the picture
                    weights = seen * mask * alphas
                    gains = (weights * colors * target[..., :3]).sum(dim=(0, 1))
                    gains /= (weights * colors**2).sum(dim=(0, 1)).clamp(min=1e-6)
                    gains = gains.clamp(1 / MAX_LIGHT, MAX_LIGHT)
                outline = (seen * (alphas - mask).abs()).sum() / area
                change = (colors * gains - target[..., :3]).abs()
                loss = outline + COLOR * (seen * mask * change).sum() / area

                # As rigid as possible, and close to the frame before.
                bent = torch.einsum("kmij,kmj->kmi", _less_one(turn)[self.ties], arms)
                bent = move[:, None] - move[self.ties] - bent
                bent = (self.stiffness[..., None] * bent**2).sum()
                moved = ((move - start) ** 2).sum()
                loss = loss + (RIGID * bent + STEADY * moved) / (
                    self.spacing**2 * len(nodes)
                )
                twist = ((turn[:, None] - turn[self.ties]) ** 2).sum() / len(nodes)
                loss = loss + TURNING * twist
                optimizer.zero_grad()
                loss.backward()
                optimizer.step()
                schedule.step()
        return move.detach(), turn.detach()

    def _target(
        self,
        picture: Image.Image,
        hidden: np.ndarray,
        box: tuple[float, float, float],
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """The square ``box`` of a picture, (S, S, 4) in premultiplied RGBA, and the
        (S, S, 1) weights: of the part of each pixel that shows if the character is there.
        """

        def crop(image: np.ndarray) -> torch.Tensor:
            left, top, side = box
            square = Image.fromarray(image.astype(np.uint8)).transform(
                (SIZE, SIZE),
                Image.Transform.EXTENT,
                (left, top, left + side, top + side),
                Image.Resampling.BILINEAR,
            )
            return torch.from_numpy(np.array(square)).float().to(self.device) / 255

        rgba = np.asarray(picture.convert("RGBA")).astype(np.float32)
        rgba[..., :3] *= rgba[..., 3:] / 255
        known = crop(255 * ~binary_dilation(hidden, iterations=2))
        # What shows around an object, fingers say, is small, and tells the most.
        near = torch.nn.functional.max_pool2d(
            crop(255 * hidden)[None], 2 * BESIDE + 1, 1, BESIDE
        )[0]
        return crop(rgba), (known * (1 + (AROUND - 1) * near))[..., None]


def _less_one(turns: torch.Tensor) -> torch.Tensor:
    """(..., 3, 3) rotation matrices of (..., 3) rotation vectors, less the identity."""
    angles = (turns.square().sum(dim=-1, keepdim=True) + 1e-12).sqrt()
    x, y, z = (turns / angles).unbind(-1)
    zero = torch.zeros_like(x)
    cross = torch.stack([zero, -z, y, z, zero, -x, -y, x, zero], dim=-1)
    cross = cross.unflatten(-1, (3, 3))
    angles = angles[..., None]
    return angles.sin() * cross + (1 - angles.cos()) * (cross @ cross)


def _rotations(turns: torch.Tensor) -> torch.Tensor:
    """(..., 3, 3) rotation matrices of (..., 3) rotation vectors."""
    return torch.eye(3).to(turns) + _less_one(turns)
