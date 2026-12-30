"""How long the shutter of a video was open, as a share of the time between its frames.

    python examples/blur/shutter.py VIDEO_OR_FOLDER... [--frames 96]

Blur takes out what changes along the motion, not across it. Where things move by 8 pixels
or more per frame, this compares both, at several finenesses, with what a shutter leaves of
them (a box as long as the motion while it is open). It is rough: 0 for the sharp video of
the rendered throw, see the README for the others.
"""

import argparse
import os

import cv2
import numpy as np

LEAST, MOST = 8.0, 80.0  # pixels per frame
SHUTTERS = np.linspace(0, 1.2, 49)


def read(path: str, count: int) -> list[np.ndarray]:
    """Gray frames, 1920 pixels long at most."""
    if os.path.isdir(path):
        names = sorted(n for n in os.listdir(path) if n.endswith((".png", ".jpg")))
        frames = [cv2.imread(os.path.join(path, n)) for n in names[:count]]
    else:
        capture, frames = cv2.VideoCapture(path), []
        while len(frames) < count and (got := capture.read())[0]:
            frames.append(got[1])
    scale = min(1, 1920 / max(frames[0].shape))
    frames = [cv2.resize(f, None, fx=scale, fy=scale, interpolation=3) for f in frames]
    return [cv2.cvtColor(f, cv2.COLOR_BGR2GRAY) for f in frames]


def measure(frames: list[np.ndarray]) -> tuple[float, float, float]:
    """The shutter, the share of the pixels that move enough to tell it, and the longest
    blur (99th percentile of what moves), in pixels."""
    flow = cv2.DISOpticalFlow_create(cv2.DISOPTICAL_FLOW_PRESET_MEDIUM)
    along, across, moves = [], [], []
    total = 0
    for a, b in zip(frames, frames[1:]):
        move = flow.calc(a, b, None)
        back = flow.calc(b, a, None)
        length = np.linalg.norm(move, axis=2)
        rows, columns = np.mgrid[: a.shape[0], : a.shape[1]].astype(np.float32)
        there = cv2.remap(
            back, columns + move[..., 0], rows + move[..., 1], cv2.INTER_LINEAR
        )
        agree = np.linalg.norm(move + there, axis=2) < 0.1 * length + 0.5
        picture = a.astype(np.float32)
        gx = cv2.Sobel(picture, cv2.CV_32F, 1, 0, ksize=3) / 8
        gy = cv2.Sobel(picture, cv2.CV_32F, 0, 1, ksize=3) / 8
        keep = (length > LEAST) & (length < MOST) & agree
        keep &= np.hypot(gx, gy) > 2
        total += keep.size
        if not keep.any():
            continue
        way = move[keep] / length[keep][:, None]
        along.append(gx[keep] * way[:, 0] + gy[keep] * way[:, 1])
        across.append(-gx[keep] * way[:, 1] + gy[keep] * way[:, 0])
        moves.append(length[keep])
    if sum(map(len, moves)) < 2000:
        return float("nan"), sum(map(len, moves)) / total, 0.0
    along, across, moves = map(np.concatenate, (along, across, moves))
    # An edge blurred over n pixels has 1/n of its slope: slopes along the motion fall with
    # the length of the motion, those across do not.
    bins = np.quantile(moves, np.linspace(0, 1, 9))
    middle, ratio = [], []
    for low, high in zip(bins, bins[1:]):
        inside = (moves >= low) & (moves <= high)
        middle.append(np.median(moves[inside]))
        ratio.append(
            np.quantile(np.abs(along[inside]), 0.95)
            / np.quantile(np.abs(across[inside]), 0.95)
        )
    middle, ratio = np.array(middle), np.array(ratio)
    errors = []
    for shutter in SHUTTERS:
        left = 2.5 / np.hypot(2.5, shutter * middle)  # an edge is 2.5 pixels wide itself
        errors.append(np.mean((np.log(ratio) - np.log(left)) ** 2))
    shutter = float(SHUTTERS[int(np.argmin(errors))])
    return shutter, len(moves) / total, shutter * float(np.quantile(moves, 0.99))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("videos", nargs="+")
    parser.add_argument("--frames", type=int, default=96)
    args = parser.parse_args()
    for path in args.videos:
        shutter, share, longest = measure(read(path, args.frames))
        print(f"{path}: shutter {shutter:.2f}, {100 * share:.2f}% of the pixels tell it, "
              f"blur up to {longest:.0f} pixels", flush=True)


if __name__ == "__main__":
    main()
