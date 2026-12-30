# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

"""A copy of a video without its motion blur, with RawMoment (experimental, see
examples/blur/README.md).

    python inference/deblur_video.py --input video.mp4 --masks masks/character \\
        --rawmoment ../rawmoment --output frames_sharp

Give the copy instead of the video to what looks at single pictures closely. It has its own
environment, as RawMoment needs other versions of diffusers and transformers.

Writes OUTPUT/frame_#####.png, all frames of the video at its size.
"""

import argparse
import os
import re
import time

import cv2
import numpy as np
import torch
from actionmeshv2.deblur import (
    blend,
    blur_lengths,
    box_of,
    RawMoment,
    restore_all,
)


def _read(path: str) -> list[np.ndarray]:
    """(T,) (H, W, 3) RGB frames of a video, or of a folder of pictures."""
    if os.path.isdir(path):
        names = [n for n in os.listdir(path) if re.search(r"\.(png|jpe?g|webp)$", n, re.I)]
        names.sort(key=lambda n: [int(d) for d in re.findall(r"\d+", n)] or [0])
        frames = [cv2.imread(os.path.join(path, n), cv2.IMREAD_COLOR) for n in names]
    else:
        capture, frames = cv2.VideoCapture(path), []
        while True:
            ok, frame = capture.read()
            if not ok:
                break
            frames.append(frame)
    if not frames:
        raise ValueError(f"no frames read from {path}")
    return [cv2.cvtColor(frame, cv2.COLOR_BGR2RGB) for frame in frames]


def main() -> None:
    os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--input", required=True, help="Video file, or folder of frames")
    parser.add_argument(
        "--masks",
        action="append",
        default=[],
        help="Masks of a subject, white on black, one per frame: only the pictures around "
        "them are restored. Several times for several subjects (default: everything)",
    )
    parser.add_argument("--output", required=True, help="Output folder")
    parser.add_argument(
        "--rawmoment", required=True, help="Clone of RawMoment, with its weights"
    )
    parser.add_argument("--size", type=int, choices=(512, 1024), default=1024)
    parser.add_argument("--steps", type=int, default=5, help="Of its sampler")
    parser.add_argument(
        "--everywhere",
        action="store_true",
        help="Also what does not move (default: only what the shutter blurs); needed for "
        "small things that are fast, such as a ball that was thrown",
    )
    parser.add_argument(
        "--shutter",
        type=float,
        default=0.5,
        help="Share of the time between two frames when the shutter is open (default: "
        "%(default)s)",
    )
    parser.add_argument(
        "--least",
        type=float,
        default=3.0,
        help="Pixels of blur under which nothing is changed (default: %(default)s)",
    )
    parser.add_argument("--device", default="cuda")
    args = parser.parse_args()

    frames = _read(args.input)
    boxes = [None] * len(frames)
    if args.masks:
        seen = [_read(path) for path in args.masks]
        if any(len(masks) != len(frames) for masks in seen):
            raise ValueError("one mask per frame is needed")
        seen = [np.any([m[t][..., 0] > 127 for m in seen], 0) for t in range(len(frames))]
        boxes = [box_of(mask) for mask in seen]
    lengths = None if args.everywhere else blur_lengths(frames, args.shutter)
    model = RawMoment(args.rawmoment, args.size, args.steps, args.device)
    os.makedirs(args.output, exist_ok=True)

    def save(t: int, picture: np.ndarray) -> None:
        path = os.path.join(args.output, f"frame_{t:05d}.png")
        cv2.imwrite(path, cv2.cvtColor(picture, cv2.COLOR_RGB2BGR))

    chosen = []
    for t, frame in enumerate(frames):
        still = lengths is not None and not (lengths[t] >= args.least).any()
        if still or (args.masks and boxes[t] is None):
            save(t, frame)
        else:
            chosen.append(t)
    start = time.perf_counter()
    if chosen:
        model = RawMoment(args.rawmoment, args.size, args.steps, args.device)
        start = time.perf_counter()
        restored = restore_all(
            [frames[t] for t in chosen], model, [boxes[t] for t in chosen]
        )
        for t, result in zip(chosen, restored, strict=True):
            if lengths is not None:
                result = blend(frames[t], result, lengths[t], args.least)
            save(t, result)
    taken = (time.perf_counter() - start) / max(len(chosen), 1)
    print(f"{len(chosen)} of {len(frames)} frames restored, {taken:.1f} s each")
    if torch.cuda.is_available():
        most = torch.cuda.max_memory_reserved(args.device) / 2**30
        print(f"Most GPU memory taken: {most:.1f} GiB")


if __name__ == "__main__":
    main()
