"""3D Gaussians fitted to the views of an orbit (needs gsplat and a GPU).

3D Gaussian splatting of the subject alone, with one color per Gaussian (no view
dependence: the renderer of the animation has none either). The Gaussians start in the
space the subject fills. As in "3D Gaussian Splatting as Markov Chain Monte Carlo", they
are pushed to be few and small, move at random, and those that fade are moved onto others,
up to a fixed number. The cameras are refined along with them.

One frame in ``HOLDOUT`` is kept out of the training: how well the Gaussians predict it
(``Fit.scores``) tells how much the orbit agrees with a single, frozen 3D scene.
"""

import logging
import math
from dataclasses import dataclass

import cv2
import numpy as np
import torch
import torch.nn.functional as F
from actionmeshv2.orbit.cameras import Scene, View
from actionmeshv2.representations.gaussians.gaussians import Gaussians
from scipy.spatial import cKDTree
from tqdm import tqdm

logger: logging.Logger = logging.getLogger("actionmeshv2")

SH_C0 = 0.28209479177387814
HOLDOUT = 8
SCORE_HEIGHT = 512  # scores are measured with the subject at this height, in pixels


@dataclass
class TrainingConfig:
    """Settings of the training."""

    iterations: int = 10_000
    max_gaussians: int = 250_000
    initial_gaussians: int = 60_000
    # Learning rates; those of the positions and cameras fall to 1% of their start
    position_lr: float = 4e-4
    scale_lr: float = 5e-3
    rotation_lr: float = 1e-3
    opacity_lr: float = 5e-2
    color_lr: float = 5e-3
    camera_lr: float = 1e-4
    # Loss: L1 and SSIM, and the pull towards transparent and small Gaussians
    ssim_weight: float = 0.2
    opacity_weight: float = 0.01
    scale_weight: float = 0.01
    # Number of Gaussians: revised every so many iterations, until this share of them
    revise_every: int = 100
    revise_until: float = 0.8
    growth: float = 1.05
    min_opacity: float = 0.005
    noise: float = 5e5
    # The photo is drawn this often: it has the detail the orbit lost
    photo_share: float = 0.1
    # Final clean-up: only the Gaussians that faded; most stay faint, and add up
    final_min_opacity: float = 0.005
    final_max_scale: float = 0.1
    seed: int = 0


@dataclass
class Fit:
    """Result of ``train``.

    Attributes:
        gaussians: The Gaussians, on the CPU, in the frame of the scene.
        scores: PSNR of each frame kept out of the training, by its index.
        viewmats: (V, 4, 4) refined cameras of the scene's views.
    """

    gaussians: Gaussians
    scores: dict[int, float]
    viewmats: torch.Tensor

    @property
    def score(self) -> float:
        """Mean of ``scores``, in dB."""
        return float(np.mean(list(self.scores.values())))


class _Crop:
    """A view cut to its subject, on the training device."""

    def __init__(self, view: View, device: str, margin: float = 0.08):
        x, y, width, height = cv2.boundingRect((view.mask > 127).astype(np.uint8))
        pad = int(margin * max(width, height)) + 1
        x0, y0 = max(0, x - pad), max(0, y - pad)
        x1 = min(view.mask.shape[1], x + width + pad)
        y1 = min(view.mask.shape[0], y + height + pad)
        self.width, self.height = x1 - x0, y1 - y0
        self.subject_height = height
        rgb = torch.from_numpy(view.image[y0:y1, x0:x1].copy()).to(device)
        mask = torch.from_numpy(view.mask[y0:y1, x0:x1].copy()).to(device)
        self.mask = mask[..., None].float() / 255
        self.rgb = rgb.float() / 255 * self.mask  # premultiplied
        intrinsics = view.intrinsics.copy()
        intrinsics[:2, 2] -= [x0, y0]
        self.intrinsics = torch.from_numpy(intrinsics).float().to(device)


def render(
    gaussians: Gaussians,
    viewmat: torch.Tensor,
    intrinsics: torch.Tensor,
    width: int,
    height: int,
) -> tuple[torch.Tensor, torch.Tensor]:
    """(H, W, 3) colors, premultiplied by the (H, W, 1) alphas, of one view."""
    from gsplat import rasterization  # 3D Gaussians only (installed apart)

    colors, alphas, _ = rasterization(
        means=gaussians.positions,
        quats=gaussians.rotations,
        scales=gaussians.scales,
        opacities=gaussians.opacities,
        colors=(gaussians.colors[:, 0] * SH_C0 + 0.5).clamp_min(0),
        viewmats=viewmat[None],
        Ks=intrinsics[None],
        width=width,
        height=height,
        near_plane=0.001,
    )
    return colors[0], alphas[0]


def match_colors(scene: Scene) -> None:
    """Give the frames of the orbit the colors of the photo, if there is one: the mean
    and spread of each channel over the subject, as in the first frame."""
    if scene.views[0].frame >= 0:
        return
    photo, first = (
        view.image[view.mask > 200].astype(np.float32) for view in scene.views[:2]
    )
    gain = (photo.std(axis=0) / np.maximum(first.std(axis=0), 1e-3)).clip(0.8, 1.25)
    bias = photo.mean(axis=0) - gain * first.mean(axis=0)
    for view in scene.orbit:
        fixed = view.image.astype(np.float32) * gain + bias
        view.image = fixed.round().clip(0, 255).astype(np.uint8)


def train(
    scene: Scene,
    hull: np.ndarray,
    config: TrainingConfig,
    device: str = "cuda",
    progress: bool = True,
) -> Fit:
    """Fit Gaussians to a normalized scene.

    Args:
        scene: The views (``Scene.normalized``).
        hull: (N, 3) points filling the subject.
        config: Settings.
        device: Training device.
        progress: Show a progress bar.
    """
    torch.manual_seed(config.seed)
    rng = np.random.default_rng(config.seed)
    crops = [_Crop(view, device) for view in scene.views]
    has_photo = scene.views[0].frame < 0
    orbit = np.arange(int(has_photo), len(crops))
    held_out = orbit[HOLDOUT // 2 :: HOLDOUT]
    training = np.setdiff1d(orbit, held_out)

    model = _Model(scene, hull, config, device)
    cameras = _Cameras(scene, held_out, config, device)
    order: list[int] = []
    bar = tqdm(range(config.iterations), desc="Fitting", disable=not progress)
    for step in bar:
        if not order:
            order = list(rng.permutation(training))
        photo = has_photo and rng.random() < config.photo_share
        index = 0 if photo else int(order.pop())
        crop = crops[index]
        decay = 0.01 ** (step / config.iterations)
        gaussians = model.gaussians()
        colors, alphas = render(
            gaussians, cameras.viewmat(index), crop.intrinsics, crop.width, crop.height
        )
        # On a random background, a wrong silhouette costs as much as a wrong color.
        background = torch.rand(3, device=device)
        image = colors + (1 - alphas) * background
        target = crop.rgb + (1 - crop.mask) * background
        loss = (1 - config.ssim_weight) * (image - target).abs().mean()
        loss = loss + config.ssim_weight * (1 - _ssim(image, target))
        loss = loss + config.opacity_weight * gaussians.opacities.mean()
        loss = loss + config.scale_weight * gaussians.scales.mean()
        loss.backward()
        model.step(decay)
        cameras.step(decay)
        last = config.revise_until * config.iterations
        if step and step % config.revise_every == 0 and step < last:
            model.revise()
        if step % 100 == 0:
            bar.set_postfix(loss=f"{loss.item():.4f}", gaussians=len(model))

    with torch.no_grad():
        gaussians = _clean(model.gaussians(), scene, config)
        viewmats = torch.stack([cameras.viewmat(i) for i in range(len(crops))])
        scores = {}
        for index in held_out:
            crop = crops[index]
            colors, alphas = render(
                gaussians, viewmats[index], crop.intrinsics, crop.width, crop.height
            )
            scores[scene.views[index].frame] = _score(colors, alphas, crop)
    return Fit(gaussians.to("cpu"), scores, viewmats.cpu())


class _Model:
    """The Gaussians in training: raw parameters, their optimizer and their number."""

    def __init__(
        self, scene: Scene, hull: np.ndarray, config: TrainingConfig, device: str
    ):
        self.config = config
        rng = np.random.default_rng(config.seed)
        views = scene.orbit
        found = scene.points[(np.abs(scene.points) < 2.0).all(axis=1)]
        if len(found):
            votes = np.mean([view.sees_subject(found) for view in views], axis=0)
            found = found[votes > 0.9]
        count = min(config.initial_gaussians, config.max_gaussians) - len(found)
        points = np.concatenate(
            [found, hull[rng.permutation(len(hull))[: max(count, 0)]]]
        )
        spacing = cKDTree(points).query(points, k=4, workers=-1)[0][:, 1:].mean(axis=1)
        start = {
            "positions": torch.from_numpy(points),
            "scales": torch.from_numpy(spacing).clamp(1e-5, 0.05).log()[:, None],
            "rotations": torch.tensor([[1.0, 0.0, 0.0, 0.0]]),
            "opacities": torch.tensor([math.log(0.1 / 0.9)]),
            "colors": torch.from_numpy((_mean_colors(points, views) - 0.5) / SH_C0),
        }
        shapes = {
            "positions": (3,), "scales": (3,), "rotations": (4,), "opacities": (),
            "colors": (3,),
        }  # fmt: skip
        self.parameters = {
            name: value.float()
            .expand(len(points), *shapes[name])
            .contiguous()
            .to(device)
            .requires_grad_()
            for name, value in start.items()
        }
        self.rates = {
            "positions": config.position_lr,
            "scales": config.scale_lr,
            "rotations": config.rotation_lr,
            "opacities": config.opacity_lr,
            "colors": config.color_lr,
        }
        self.optimizer = torch.optim.Adam(
            [
                {"params": [parameter], "lr": self.rates[name], "name": name}
                for name, parameter in self.parameters.items()
            ],
            eps=1e-15,
        )
        self.position_rate = config.position_lr

    def __len__(self) -> int:
        return len(self.parameters["positions"])

    def gaussians(self) -> Gaussians:
        """The Gaussians of the parameters."""
        p = self.parameters
        return Gaussians(
            p["positions"],
            F.normalize(p["rotations"], dim=1),
            p["scales"].exp(),
            p["opacities"].sigmoid(),
            p["colors"][:, None],
        )

    def step(self, decay: float) -> None:
        """One step of the optimizer, then a random move of the faint Gaussians."""
        self.position_rate = self.rates["positions"] * decay
        for group in self.optimizer.param_groups:
            if group["name"] == "positions":
                group["lr"] = self.position_rate
        self.optimizer.step()
        self.optimizer.zero_grad(set_to_none=True)
        with torch.no_grad():
            gaussians = self.gaussians()
            faint = torch.sigmoid(
                -100 * (gaussians.opacities - self.config.min_opacity)
            )
            noise = torch.randn_like(gaussians.positions) * gaussians.scales
            noise = _rotate(gaussians.rotations, noise * gaussians.scales)
            amount = self.config.noise * self.position_rate * faint
            self.parameters["positions"].add_(noise * amount[:, None])

    @torch.no_grad()
    def revise(self) -> None:
        """Move the Gaussians that faded onto others, and add new ones the same way."""
        opacities = self.parameters["opacities"].sigmoid()
        dead = (opacities <= self.config.min_opacity).nonzero()[:, 0]
        total = min(self.config.max_gaussians, int(self.config.growth * len(self)))
        added = max(0, total - len(self))
        alive = opacities * (opacities > self.config.min_opacity)
        if len(dead) + added == 0 or alive.sum() == 0:
            return
        chosen = _sample(alive, len(dead) + added)
        # Each and its copies share its opacity: together they look as it did.
        copies = torch.bincount(chosen, minlength=len(opacities)) + 1
        shared = 1 - (1 - opacities.clamp(max=0.9999)) ** (1 / copies)
        self.parameters["opacities"].copy_(torch.logit(shared.clamp(1e-4, 0.9999)))
        self._copy(chosen, dead)

    def _copy(self, chosen: torch.Tensor, dead: torch.Tensor) -> None:
        """Copy the ``chosen`` Gaussians over the ``dead`` ones, then after the last."""
        over, after = chosen[: len(dead)], chosen[len(dead) :]
        for group in self.optimizer.param_groups:
            old = group["params"][0]
            data = old.detach()
            data[dead] = data[over]
            new = torch.cat([data, data[after]]).requires_grad_()
            state = self.optimizer.state.pop(old, {})
            for key in ("exp_avg", "exp_avg_sq"):
                if key in state:
                    state[key][dead] = 0
                    zeros = torch.zeros_like(data[after])
                    state[key] = torch.cat([state[key], zeros])
            group["params"] = [new]
            self.optimizer.state[new] = state
            self.parameters[group["name"]] = new


class _Cameras:
    """The cameras in training: a small move each, none for the first one, which holds
    the frame; those kept out of the training move as their neighbors."""

    def __init__(
        self,
        scene: Scene,
        held_out: np.ndarray,
        config: TrainingConfig,
        device: str,
    ):
        self.start = torch.from_numpy(
            np.stack([view.viewmat for view in scene.views])
        ).float()
        self.start = self.start.to(device)
        self.held_out = set(held_out.tolist())
        self.rate = config.camera_lr
        self.moves = torch.zeros(len(self.start), 6, device=device, requires_grad=True)
        self.optimizer = torch.optim.Adam([self.moves], lr=self.rate, eps=1e-15)

    def viewmat(self, index: int) -> torch.Tensor:
        """(4, 4) camera of a view."""
        if index == 0:
            return self.start[0]
        move = self.moves[index]
        if index in self.held_out:
            near = [i for i in (index - 1, index + 1) if i < len(self.moves)]
            move = self.moves[near].detach().mean(dim=0)
        # Turned about the subject, at the origin, then shifted.
        change = torch.eye(4, device=move.device)
        x, y, z = move[:3]
        zero = torch.zeros_like(x)
        cross = torch.stack([zero, -z, y, z, zero, -x, -y, x, zero]).view(3, 3)
        change[:3, :3] = torch.linalg.matrix_exp(cross)
        change[:3, 3] = move[3:]
        return self.start[index] @ change

    def step(self, decay: float) -> None:
        """One step of the optimizer, for the camera that was used."""
        if self.moves.grad is None:
            return
        used = self.moves.grad.abs().sum(dim=1) > 0
        before = self.moves.detach().clone()
        self.optimizer.param_groups[0]["lr"] = self.rate * decay
        self.optimizer.step()
        self.optimizer.zero_grad(set_to_none=True)
        with torch.no_grad():  # Adam's momentum would move the others
            self.moves[~used] = before[~used]


def _sample(weights: torch.Tensor, count: int) -> torch.Tensor:
    """(count,) random indices, drawn in proportion to the weights."""
    edges = weights.double().cumsum(0)
    draws = torch.rand(count, dtype=torch.float64, device=weights.device) * edges[-1]
    return torch.searchsorted(edges, draws).clamp_max(len(weights) - 1)


def _rotate(quaternions: torch.Tensor, vectors: torch.Tensor) -> torch.Tensor:
    """(N, 3) vectors turned by (N, 4) unit quaternions (w, x, y, z)."""
    w, axis = quaternions[:, :1], quaternions[:, 1:]
    twice = 2 * torch.linalg.cross(axis, vectors)
    return vectors + w * twice + torch.linalg.cross(axis, twice)


def _mean_colors(points: np.ndarray, views: list[View]) -> np.ndarray:
    """(N, 3) mean color of each point over a few views, in [0, 1]."""
    total = np.zeros((len(points), 3))
    chosen = views[:: max(1, len(views) // 12)]
    for view in chosen:
        x, y = view.project(points)[0].T
        height, width = view.mask.shape
        x, y = x.astype(int).clip(0, width - 1), y.astype(int).clip(0, height - 1)
        total += view.image[y, x] / 255
    return total / len(chosen)


def _clean(gaussians: Gaussians, scene: Scene, config: TrainingConfig) -> Gaussians:
    """The Gaussians without the faint, the huge, and those outside the subject."""
    centers = gaussians.positions.double().cpu().numpy()
    votes = np.mean([view.sees_subject(centers) for view in scene.orbit], axis=0)
    keep = torch.from_numpy(votes > 0.8).to(gaussians.positions.device)
    keep &= gaussians.opacities >= config.final_min_opacity
    keep &= gaussians.scales.amax(dim=1) <= config.final_max_scale
    return Gaussians(
        gaussians.positions[keep],
        gaussians.rotations[keep],
        gaussians.scales[keep],
        gaussians.opacities[keep],
        gaussians.colors[keep],
    )


# ----------------------------------------------------------------------
# Measures
# ----------------------------------------------------------------------


def _score(colors: torch.Tensor, alphas: torch.Tensor, crop: _Crop) -> float:
    """PSNR of a render on white, over the subject, at ``SCORE_HEIGHT``: orbits of
    different sizes compare."""
    images = torch.stack(
        [colors + 1 - alphas, crop.rgb + 1 - crop.mask, crop.mask.expand_as(crop.rgb)]
    )
    scale = SCORE_HEIGHT / crop.subject_height
    images = F.interpolate(
        images.permute(0, 3, 1, 2).clamp(0, 1),
        size=(round(crop.height * scale), round(crop.width * scale)),
        mode="bilinear",
        antialias=True,
    )
    shot, target, mask = images
    error = ((shot - target) ** 2)[mask > 0.5].mean()
    return float(-10 * torch.log10(error.clamp_min(1e-10)))


def _ssim(a: torch.Tensor, b: torch.Tensor, size: int = 11) -> torch.Tensor:
    """Mean structural similarity of two (H, W, 3) images."""
    x = torch.arange(size, device=a.device, dtype=a.dtype) - size // 2
    window = torch.exp(-(x**2) / (2 * 1.5**2))
    window = (window / window.sum()).expand(3, 1, size)

    def blur(image: torch.Tensor) -> torch.Tensor:
        image = F.conv2d(image, window[..., None], padding=(size // 2, 0), groups=3)
        return F.conv2d(image, window[:, :, None], padding=(0, size // 2), groups=3)

    a, b = a.permute(2, 0, 1)[None], b.permute(2, 0, 1)[None]
    mean_a, mean_b = blur(a), blur(b)
    var_a = blur(a * a) - mean_a**2
    var_b = blur(b * b) - mean_b**2
    both = blur(a * b) - mean_a * mean_b
    c1, c2 = 0.01**2, 0.03**2
    top = (2 * mean_a * mean_b + c1) * (2 * both + c2)
    return (top / ((mean_a**2 + mean_b**2 + c1) * (var_a + var_b + c2))).mean()
