"""Frames and masks of a clip, as Lift4D and ActionMeshV2 read them.

    python examples/fingers/prepare.py frames --video guitar.mp4 --start 36 --count 46 \
        --output data/custom/guitar
    # then the masks, e.g. with segment_video.py of Lift4D, for "person" and "guitar"
    python examples/fingers/prepare.py masks --output data/custom/guitar \
        --names person_1 guitar_1 --name guitarist_1

``frames`` writes frames/frame_######.jpg. ``masks`` joins masks/<frame>_<name>.png of
several names into those of one, and writes rgba/frame_######.png, with this mask as alpha.
"""

import argparse
import glob
import os

import cv2
import numpy as np


def write_frames(args: argparse.Namespace) -> None:
    """The frames of a part of a video, resized to ``--width``."""
    folder = os.path.join(args.output, "frames")
    os.makedirs(folder, exist_ok=True)
    capture = cv2.VideoCapture(args.video)
    capture.set(cv2.CAP_PROP_POS_FRAMES, 0)
    for t in range(args.start + args.count):
        ok, frame = capture.read()
        if not ok:
            raise ValueError(f"{args.video} ends at frame {t}")
        if t < args.start:
            continue
        height = round(frame.shape[0] * args.width / frame.shape[1])
        frame = cv2.resize(frame, (args.width, height), interpolation=cv2.INTER_AREA)
        path = os.path.join(folder, f"frame_{t - args.start:06d}.jpg")
        cv2.imwrite(path, frame, [cv2.IMWRITE_JPEG_QUALITY, 97])
    print(f"{args.count} frames of {args.width} x {height} in {folder}")


def join_masks(args: argparse.Namespace) -> None:
    """One mask for several objects, as an image and as the alpha of the frames."""
    masks = os.path.join(args.output, "masks")
    rgba = os.path.join(args.output, "rgba")
    os.makedirs(rgba, exist_ok=True)
    shares = []
    for path in sorted(glob.glob(os.path.join(args.output, "frames", "*.jpg"))):
        stem = os.path.splitext(os.path.basename(path))[0]
        joined = None
        for name in args.names:
            file = os.path.join(masks, f"{stem}_{name}.png")
            mask = cv2.imread(file, cv2.IMREAD_GRAYSCALE)
            if mask is None:
                raise FileNotFoundError(file)
            joined = mask if joined is None else np.maximum(joined, mask)
        # The thin gaps between the two, e.g. around the fingers on the neck.
        kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
        joined = cv2.morphologyEx(joined, cv2.MORPH_CLOSE, kernel)
        cv2.imwrite(os.path.join(masks, f"{stem}_{args.name}.png"), joined)
        image = np.dstack([cv2.imread(path), joined])
        cv2.imwrite(os.path.join(rgba, f"{stem}.png"), image)
        shares.append((joined > 127).mean())
    print(f"{len(shares)} masks, {min(shares):.1%} to {max(shares):.1%} of the picture")


def main() -> None:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    commands = parser.add_subparsers(required=True)
    frames = commands.add_parser("frames")
    frames.add_argument("--video", required=True)
    frames.add_argument("--start", type=int, default=0)
    frames.add_argument("--count", type=int, required=True)
    frames.add_argument("--width", type=int, default=1920)
    frames.set_defaults(run=write_frames)
    masks = commands.add_parser("masks")
    masks.add_argument("--names", nargs="+", required=True)
    masks.add_argument("--name", required=True, help="Of the joined masks")
    masks.set_defaults(run=join_masks)
    for command in (frames, masks):
        command.add_argument("--output", required=True, help="Folder of the clip")
    args = parser.parse_args()
    args.run(args)


if __name__ == "__main__":
    main()
