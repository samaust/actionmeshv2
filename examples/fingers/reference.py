"""The joints of the hands of a video, to compare animations with (``compare.py``).

    python examples/fingers/reference.py --video guitar.mp4 --start 36 --count 46 \
        --width 1920 --hand picking 700 740 --hand fretting 960 780 --output reference.npz

MediaPipe finds 21 joints per hand in the pictures at their full size. Each hand is looked at
several times, slightly turned, zoomed or mirrored: the median is kept, and how much the
looks differ tells how sure a joint is. ``hidden`` tells the joints that lie behind another
finger, another part of the same finger or the palm, from the depths that MediaPipe guesses:
there, the place of the joint is a guess too.

Needs ``pip install mediapipe`` and its hand_landmarker.task:
https://storage.googleapis.com/mediapipe-models/hand_landmarker/hand_landmarker/float16/latest/hand_landmarker.task
"""

import argparse

import cv2
import mediapipe as mp
import numpy as np
from mediapipe.tasks.python import BaseOptions, vision

FINGERS = [[1, 2, 3, 4], [5, 6, 7, 8], [9, 10, 11, 12], [13, 14, 15, 16], [17, 18, 19, 20]]
PALM = [[0, 1, 5], [0, 5, 9], [0, 9, 13], [0, 13, 17]]
SIDE = 640  # pixels of the pictures given to MediaPipe
# Turn in degrees, zoom, mirrored.
LOOKS = [(0, 1, 0), (12, 1, 0), (-12, 1, 0), (0, 1.2, 0), (0, 0.85, 0), (0, 1, 1), (8, 1.1, 1)]
RADIUS = 0.1  # of a finger, in lengths of the palm
FEWEST = 3  # looks that must find the hand


def look(
    detector: vision.HandLandmarker, frame: np.ndarray, center: np.ndarray, side: float
) -> np.ndarray:
    """(L, 21, 3) joints found in each look at a square of the frame, NaN if none."""
    found = np.full((len(LOOKS), 21, 3), np.nan)
    for k, (turn, zoom, mirrored) in enumerate(LOOKS):
        scale = SIDE / side * zoom
        matrix = cv2.getRotationMatrix2D(tuple(map(float, center)), turn, scale)
        matrix[:, 2] += SIDE / 2 - center
        if mirrored:
            matrix[0] = [0, 0, SIDE] - matrix[0]
        crop = cv2.warpAffine(frame, matrix, (SIDE, SIDE), flags=cv2.INTER_AREA)
        crop = cv2.cvtColor(crop, cv2.COLOR_BGR2RGB)
        result = detector.detect(mp.Image(image_format=mp.ImageFormat.SRGB, data=crop))
        back = cv2.invertAffineTransform(matrix)
        nearest = 0.25 * side
        for hand in result.hand_landmarks:
            points = np.array([[p.x * SIDE, p.y * SIDE, p.z * SIDE] for p in hand])
            points[:, :2] = points[:, :2] @ back[:, :2].T + back[:, 2]
            points[:, 2] /= scale
            gap = np.linalg.norm(points[:, :2].mean(0) - center)
            if gap < nearest:
                nearest, found[k] = gap, points
    return found


def hidden_joints(joints: np.ndarray) -> np.ndarray:
    """(21,) whether each of the (21, 3) joints lies behind another part of the hand."""
    palm = np.linalg.norm(joints[9] - joints[0])
    radius = RADIUS * palm
    bones = [(f[i], f[i + 1]) for f in FINGERS for i in range(3)]
    hidden = np.zeros(21, bool)
    for j, joint in enumerate(joints):
        for a, b in bones:
            if j in (a, b):
                continue
            start, along = joints[a], joints[b] - joints[a]
            share = (joint - start)[:2] @ along[:2] / max(along[:2] @ along[:2], 1e-9)
            near = start + np.clip(share, 0, 1) * along
            beside = np.linalg.norm((joint - near)[:2])
            hidden[j] |= beside < 0.8 * radius and near[2] < joint[2] - radius
        for corners in PALM:
            if j in corners:
                continue
            triangle = np.vstack([joints[corners, :2].T, np.ones(3)])
            if abs(np.linalg.det(triangle)) < 1e-6:
                continue
            weights = np.linalg.solve(triangle, [*joint[:2], 1])
            inside = (weights > 0).all()
            hidden[j] |= inside and weights @ joints[corners, 2] < joint[2] - radius
    return hidden


def main() -> None:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--video", required=True)
    parser.add_argument("--start", type=int, default=0)
    parser.add_argument("--count", type=int, required=True)
    parser.add_argument("--width", type=int, default=1920, help="Of the compared frames")
    parser.add_argument(
        "--hand",
        nargs=3,
        action="append",
        required=True,
        metavar=("NAME", "X", "Y"),
        help="A hand, and its middle in the first frame, in pixels at --width",
    )
    parser.add_argument("--side", type=float, default=380, help="First crop, at --width")
    parser.add_argument("--model", default="hand_landmarker.task")
    parser.add_argument("--output", required=True)
    args = parser.parse_args()

    options = vision.HandLandmarkerOptions(
        base_options=BaseOptions(model_asset_path=args.model),
        num_hands=2,
        min_hand_detection_confidence=0.2,
        min_hand_presence_confidence=0.2,
    )
    detector = vision.HandLandmarker.create_from_options(options)
    capture = cv2.VideoCapture(args.video)
    zoom = args.width / capture.get(cv2.CAP_PROP_FRAME_WIDTH)
    names = [name for name, _, _ in args.hand]
    centers = [np.array([float(x), float(y)]) / zoom for _, x, y in args.hand]
    sides = [args.side / zoom] * len(names)
    joints = np.full((args.count, len(names), 21, 3), np.nan)
    spread = np.full((args.count, len(names), 21), np.nan)
    hidden = np.zeros((args.count, len(names), 21), bool)
    for t in range(-args.start, args.count):
        ok, frame = capture.read()
        if not ok:
            raise ValueError(f"{args.video} ends too early")
        if t < 0:
            continue
        for h in range(len(names)):
            looks = look(detector, frame, centers[h], sides[h])
            looks = looks[np.isfinite(looks[:, 0, 0])]
            if len(looks) < FEWEST:
                continue
            middle = np.median(looks, axis=0)
            off = np.linalg.norm((looks - middle)[..., :2], axis=-1)
            joints[t, h], spread[t, h] = middle * zoom, np.median(off, axis=0) * zoom
            hidden[t, h] = hidden_joints(middle)
            low, high = middle[:, :2].min(0), middle[:, :2].max(0)
            centers[h] = 0.5 * centers[h] + 0.25 * (low + high)
            sides[h] = 0.7 * sides[h] + 0.3 * 2.0 * (high - low).max()
    np.savez(args.output, names=names, joints=joints, spread=spread, hidden=hidden)
    for h, name in enumerate(names):
        seen = np.isfinite(joints[:, h, 0, 0])
        palm = np.nanmedian(np.linalg.norm(joints[:, h, 9, :2] - joints[:, h, 0, :2], axis=1))
        print(
            f"{name}: found in {seen.sum()} of {args.count} frames, palm of {palm:.0f} pixels, "
            f"{hidden[seen, h].mean():.0%} of the joints hidden; looks differ by "
            f"{np.median(spread[seen, h][~hidden[seen, h]]):.1f} pixels where seen, "
            f"{np.median(spread[seen, h][hidden[seen, h]]):.1f} where hidden"
        )


if __name__ == "__main__":
    main()
