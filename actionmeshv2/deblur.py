# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

"""Removes the motion blur of a video with RawMoment, before it is used for anything else.

RawMoment (https://github.com/script-Yang/rawmoment) restores a blurred RAW picture, as a
sensor measures it: one color per pixel, darker, with noise. A video has none of this left.
But RawMoment was trained on RAW pictures made from the frames of videos, and the same is
done here (``to_raw``), with the least noise that it knows.

It redraws the whole picture, each frame without the others. So what was sharp changes too,
and flickers. ``blend`` keeps it only where something moves enough to be blurred.

This file needs only numpy, OpenCV, tqdm and PyTorch, and the ``rawmoment`` package for the model:
its versions of diffusers and transformers are not those of the rest of this repository, so it
runs in an environment of its own (see inference/deblur_video.py).
"""

import math
import os
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from functools import partial

import cv2
import numpy as np
import torch
from tqdm import tqdm

# What RawMoment was trained with (section A of its supplementary material).
BLACK = 1 / 16  # level of black in the RAW picture
GAMMA = 1.6  # how much darker it is than the video
ISO, SHOT, READ = 100, 3.2420549e-5, 5.508944e-7  # the least noise
GAINS = (2.15, 1.0, 1.7)  # of the white balance: the middle of its ranges
CFA = ((0, 0, 0), (0, 1, 1), (1, 0, 1), (1, 1, 2))  # row, column and color of each sample

OVERLAP = 128  # pixels that two tiles share
COLOR = 24.0  # pixels: colors that vary slower than this are those of the video
AROUND = 48  # pixels kept around the subject


def to_raw(
    picture: np.ndarray, seed: int = 0
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """What a sensor would measure of an (H, W, 3) picture in [0, 1]: (4, H, W) samples and
    where they are, and the (8,) settings of the sensor, as RawMoment takes them."""
    height, width = picture.shape[:2]
    balance = 1 / np.array(GAINS)
    light = balance * (1 - BLACK) * picture.astype(np.float64) ** GAMMA
    noise = np.random.default_rng(seed).standard_normal(light.shape)
    light = np.clip(light + noise * np.sqrt(SHOT * light + READ), 0, 1 - BLACK)
    light = np.clip(light / balance, 0, 1 - BLACK) / (1 - BLACK)
    values = np.zeros((4, height, width), np.float32)
    where = np.zeros_like(values)
    for channel, (y, x, color) in enumerate(CFA):
        values[channel, y::2, x::2] = light[y::2, x::2, color]
        where[channel, y::2, x::2] = 1
    settings = [math.log2(ISO / 100) / 8, math.log10(SHOT) / 12]
    settings += [math.log10(READ + 1e-12) / 12, *(np.log2(balance) / 4), BLACK, 1.0]
    return (
        torch.from_numpy(values),
        torch.from_numpy(where),
        torch.tensor(settings, dtype=torch.float32),
    )


def tiles(
    box: tuple[int, int, int, int], size: int, height: int, width: int
) -> list[tuple[int, int]]:
    """Corners (y, x) of the squares of ``size`` pixels that cover a box (x0, y0, x1, y1) of
    a picture, which is as large as a square at least."""

    def along(start: int, end: int, length: int) -> list[int]:
        count = max(1, math.ceil((end - start - OVERLAP) / (size - OVERLAP)))
        if count == 1:
            firsts = [(start + end - size) / 2]
        else:
            firsts = np.linspace(start, end - size, count)
        return [int(np.clip(round(first), 0, length - size)) for first in firsts]

    x0, y0, x1, y1 = box
    return [(y, x) for y in along(y0, y1, height) for x in along(x0, x1, width)]


def _fade(size: int) -> np.ndarray:
    """(size, size, 1) weights of the pixels of a tile, less towards its edges."""
    ramp = np.minimum(np.arange(size) + 1, np.arange(size)[::-1] + 1)
    ramp = np.clip(ramp / OVERLAP, 0, 1).astype(np.float32)
    return (ramp[:, None] * ramp[None])[..., None]


class RawMoment:
    """The model.

    Its two parts are never on the GPU together: the pictures of a video are all encoded, then
    all restored, then all decoded. This is what a card of 24 GB needs, and changes nothing in
    the result: 17 GiB at most. The part that waits is in the memory of the computer (about
    16 GB).

    Args:
        folder: Clone of its repository, with ``weights/`` and ``pretrained_models/`` as its
            README tells.
        size: Side of the squares that it restores: 512 or 1024, each has its weights.
        steps: Of the sampler. More look sharper, and are further from the truth (see
            examples/blur/README.md): 5, not the 40 of the paper.
        device: Where it runs.
    """

    def __init__(
        self, folder: str, size: int = 1024, steps: int = 5, device: str = "cuda"
    ):
        from rawmoment.models import build_stage2
        from rawmoment.utils import read_config

        config = read_config(os.path.join(folder, "configs", f"stage2_{size}.yaml"))
        config["device"] = "cpu"
        config["model"]["gradient_checkpointing"] = False
        for key in ("base", "stage1_weights", "stage2_weights"):
            config["model"][key] = os.path.join(folder, config["model"][key])
        config["prompt"]["cache"] = os.path.join(folder, config["prompt"]["cache"])
        self.model = build_stage2(config, load_trained=True).eval().requires_grad_(False)
        self.size, self.steps, self.device = size, steps, device

    def __call__(self, picture: np.ndarray, seed: int = 0) -> np.ndarray:
        """A (size, size, 3) picture in [0, 1], restored. For several, ``many`` is much
        faster: the parts of the model move only once."""
        return next(self.many([lambda: picture], seed))

    def many(
        self, pictures: list[Callable[[], np.ndarray]], seed: int = 0
    ) -> Iterator[np.ndarray]:
        """(size, size, 3) pictures in [0, 1], restored, in the same order.

        Args:
            pictures: Functions that give them, called when each is needed.
            seed: The same for all: the same noise at the same place flickers less.
        """
        stage1, denoiser = self.model.stage1, self.model.denoiser
        codes = []
        with self._on_device(stage1):
            for picture in tqdm(pictures, desc="Encoding", unit="square"):
                values, where, _ = self._raw(picture(), seed)
                with self._running():
                    codes.append(stage1.raw_posterior(values, where)[0].cpu())
        with self._on_device(denoiser):
            for i, picture in enumerate(tqdm(pictures, desc="Restoring", unit="square")):
                raw = self._raw(picture(), seed)
                with self._running():
                    codes[i] = self._sampled(raw, codes[i].to(self.device), seed).cpu()
        with self._on_device(stage1):
            for code in tqdm(codes, desc="Decoding", unit="square"):
                with self._running():
                    restored = stage1.decode(code.to(self.device)).clamp(0, 1)[0]
                    restored = restored.float().permute(1, 2, 0).cpu().numpy()
                yield restored

    def _raw(self, picture: np.ndarray, seed: int) -> list[torch.Tensor]:
        """What ``to_raw`` gives, on the device, as a batch of one."""
        return [part[None].to(self.device) for part in to_raw(picture, seed)]

    def _sampled(
        self, raw: list[torch.Tensor], code: torch.Tensor, seed: int
    ) -> torch.Tensor:
        """The code of the restored picture, from that of the RAW one: the middle of
        ``Stage2Model.restore`` of RawMoment, the same step by step."""
        from diffusers import FlowMatchEulerDiscreteScheduler
        from rawmoment.models.stage2 import configure_schedule

        generator = torch.Generator(device=code.device).manual_seed(seed)
        latents = torch.randn(
            code.shape, device=code.device, dtype=code.dtype, generator=generator
        )
        spatial, conditions = self.model.denoiser.encode_conditions(*raw)
        config = self.model.scheduler.config
        scheduler = FlowMatchEulerDiscreteScheduler.from_config(config)
        tokens = code.shape[-2] * code.shape[-1]
        configure_schedule(scheduler, self.steps, tokens, code.device)
        for step in scheduler.timesteps:
            sigma = (step / config.num_train_timesteps).expand(len(code))
            velocity = self.model.denoiser(latents, code, spatial, conditions, sigma)
            latents = scheduler.step(velocity, step, latents, return_dict=False)[0]
        return latents

    @contextmanager
    def _running(self) -> Iterator[None]:
        """Without gradients, in the precision that RawMoment was tested with."""
        kind = torch.device(self.device).type
        with torch.inference_mode(), torch.autocast(kind, dtype=torch.bfloat16):
            yield

    @contextmanager
    def _on_device(self, part: torch.nn.Module) -> Iterator[None]:
        """A part of the model on the device, then back."""
        part.to(self.device)
        try:
            yield
        finally:
            part.to("cpu")
            if torch.device(self.device).type == "cuda":
                torch.cuda.empty_cache()


def restore_all(
    frames: list[np.ndarray], model, boxes: list[tuple[int, int, int, int] | None]
) -> Iterator[np.ndarray]:
    """(H, W, 3) uint8 frames, each restored within a box (x0, y0, x1, y1) (None:
    everywhere), in the same order.

    Args:
        frames: The frames, of any sizes.
        model: Restores squares of ``model.size`` pixels, one by one, or all of them in
            its own order if it has ``many`` (``RawMoment``).
        boxes: Where the subject is in each.
    """
    corners = []
    for frame, box in zip(frames, boxes, strict=True):
        height, width = frame.shape[:2]
        large = max(height, model.size), max(width, model.size)
        corners.append(tiles(box or (0, 0, width, height), model.size, *large))
    squares = [
        partial(_square, frame, y, x, model.size)
        for frame, places in zip(frames, corners)
        for y, x in places
    ]
    if hasattr(model, "many"):
        restored = model.many(squares)
    else:
        restored = (model(square()) for square in squares)
    for frame, box, places in zip(frames, boxes, corners):
        parts = [next(restored) for _ in places]
        yield _joined(frame, box, places, parts, model.size)
    restored.close()  # nothing stays on the GPU


def restore(
    frame: np.ndarray, model, box: tuple[int, int, int, int] | None = None
) -> np.ndarray:
    """One frame, as ``restore_all``."""
    return next(restore_all([frame], model, [box]))


def _large(frame: np.ndarray, size: int) -> np.ndarray:
    """A frame in [0, 1]. One smaller than a square goes on as in a mirror."""
    down, right = (max(0, size - length) for length in frame.shape[:2])
    large = cv2.copyMakeBorder(frame, 0, down, 0, right, cv2.BORDER_REFLECT_101)
    return large.astype(np.float32) / 255


def _square(frame: np.ndarray, y: int, x: int, size: int) -> np.ndarray:
    return _large(frame, size)[y : y + size, x : x + size]


def _joined(
    frame: np.ndarray,
    box: tuple[int, int, int, int] | None,
    places: list[tuple[int, int]],
    parts: list[np.ndarray],
    size: int,
) -> np.ndarray:
    """A frame with the restored squares in it, at their corners (y, x)."""
    large = _large(frame, size)
    total, weights = np.zeros_like(large), np.zeros((*large.shape[:2], 1), np.float32)
    fade = _fade(size)
    for (y, x), new in zip(places, parts, strict=True):
        part = large[y : y + size, x : x + size]
        # A generated picture may have another tint: blur does not change it.
        tint = cv2.GaussianBlur(part, (0, 0), COLOR) - cv2.GaussianBlur(
            new, (0, 0), COLOR
        )
        total[y : y + size, x : x + size] += (new + tint) * fade
        weights[y : y + size, x : x + size] += fade
    known = weights > 0
    result = np.where(known, total / np.maximum(weights, 1e-6), large)
    if box is not None:
        # Fades out around the box, not at the edges of the squares.
        inside = np.zeros(large.shape[:2], np.float32)
        inside[box[1] : box[3], box[0] : box[2]] = 1
        inside = cv2.GaussianBlur(inside, (0, 0), AROUND / 6)[..., None]
        result = large + (result - large) * inside * known
    height, width = frame.shape[:2]
    result = np.clip(result[:height, :width] * 255, 0, 255)
    return result.round().astype(np.uint8)


def box_of(mask: np.ndarray, around: int = AROUND) -> tuple[int, int, int, int] | None:
    """The box (x0, y0, x1, y1) of a mask, with some pixels around. None if it is empty."""
    rows, columns = np.nonzero(mask.any(axis=1))[0], np.nonzero(mask.any(axis=0))[0]
    if len(rows) == 0:
        return None
    height, width = mask.shape
    return (
        int(max(columns[0] - around, 0)),
        int(max(rows[0] - around, 0)),
        int(min(columns[-1] + 1 + around, width)),
        int(min(rows[-1] + 1 + around, height)),
    )


def blur_lengths(frames: list[np.ndarray], shutter: float = 0.5) -> list[np.ndarray]:
    """(T,) (H, W) how many pixels each point of the frames moves while the shutter is open.

    Args:
        frames: (T,) (H, W, 3) uint8 frames, two at least.
        shutter: The share of the time between two frames when it is open.
    """
    scale = min(1.0, 960 / max(frames[0].shape[:2]))
    small = [
        cv2.cvtColor(
            cv2.resize(f, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA),
            cv2.COLOR_RGB2GRAY,
        )
        for f in frames
    ]
    flow = cv2.DISOpticalFlow_create(cv2.DISOPTICAL_FLOW_PRESET_MEDIUM)
    height, width = frames[0].shape[:2]
    lengths = []
    for t, now in enumerate(small):
        others = [small[i] for i in (t - 1, t + 1) if 0 <= i < len(small)]
        moves = [np.linalg.norm(flow.calc(now, other, None), axis=2) for other in others]
        length = np.maximum.reduce(moves) * shutter / scale
        lengths.append(cv2.resize(length, (width, height)))
    return lengths


def blend(
    frame: np.ndarray, restored: np.ndarray, length: np.ndarray, least: float = 3.0
) -> np.ndarray:
    """The restored frame where the blur is ``least`` pixels long or more, and around it as
    far as it is long; else the frame as it was."""
    moving = (length >= least).astype(np.uint8)
    if not moving.any():
        return frame.copy()
    reach = int(np.clip(np.percentile(length[moving > 0], 90), 5, 61)) | 1
    moving = cv2.dilate(moving, np.ones((reach, reach), np.uint8))
    share = cv2.GaussianBlur(moving.astype(np.float32), (0, 0), 4)[..., None]
    mixed = frame + (restored.astype(np.float32) - frame) * share
    return mixed.round().clip(0, 255).astype(np.uint8)
