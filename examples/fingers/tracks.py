"""Where the Gaussians of an animation are in the pictures of its video.

    python examples/fingers/tracks.py --gaussians output/guitar/gaussians \
        --frames data/custom/guitar/rgba --output output/guitar/tracks

The animation has to keep its Gaussians from frame to frame: video_to_4d.py with
``--representation gaussians --skin``. The camera is the one whose render matches the first
frame, and stays there. The match can stop at a camera that is a little off: it is tried for
several angles of view, and the best one can be given to the other animations of the same
asset, with ``--camera output/other/tracks``. Writes tracks.npz and renders, like ``--export_tracks`` of Lift4D
(samaust/Lift4D), for ``compare.py``.
"""

import argparse
import glob
import os
import sys

import numpy as np
from PIL import Image

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", ".."))

from actionmeshv2.representations.gaussians.gaussians import load_ply
from actionmeshv2.representations.gaussians.matching import Camera, match_camera, render
from actionmeshv2.video import load_frames

FOVS = [None, 20, 25, 30, 40, 50]  # degrees, None: free


def main() -> None:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--gaussians", required=True, help="Folder of frame_###.ply")
    parser.add_argument("--frames", required=True, help="Folder of the RGBA frames")
    parser.add_argument("--output", required=True)
    parser.add_argument("--camera", help="Output of another run, to take its camera")
    parser.add_argument("--device", default="cuda")
    args = parser.parse_args()

    paths = sorted(glob.glob(os.path.join(args.gaussians, "frame_*.ply")))
    first = load_ply(paths[0]).to(args.device)
    frame = load_frames(args.frames, max_frames=1)[0]
    width, height = frame.size
    if args.camera:
        other = np.load(os.path.join(args.camera, "tracks.npz"))
        camera, overlap = Camera(other["viewmat"], other["intrinsics"]), other["overlap"]
    else:
        fits = [match_camera(first, frame, fov=fov) for fov in FOVS]
        camera, overlap = max(fits, key=lambda fit: fit[1])
        print(f"Camera of the first frame: outlines overlap by {overlap:.1%}")

    os.makedirs(args.output, exist_ok=True)
    side = max(width, height)
    pixels, depths = [], []
    for t, path in enumerate(paths):
        gaussians = load_ply(path).to(args.device)
        if len(gaussians) != len(first):
            raise ValueError("The Gaussians change from frame to frame: use --skin")
        uv, depth = camera.project(gaussians.positions.cpu().double().numpy())
        pixels.append(uv.astype(np.float32))
        depths.append(depth.astype(np.float32))
        square = camera.cropped((0, 0, side), side)
        image, _ = render(gaussians, camera.viewmat, square, side)
        name = os.path.join(args.output, f"frame_{t:06d}.png")
        Image.fromarray(image[:height, :width]).save(name)
    np.savez(
        os.path.join(args.output, "tracks.npz"),
        frames=np.arange(len(paths)),
        pixels=np.stack(pixels),
        depths=np.stack(depths),
        opacities=first.opacities.cpu().numpy(),
        radii=first.scales.max(dim=1).values.cpu().numpy(),
        focal=camera.intrinsics[0, 0],
        width=width,
        height=height,
        viewmat=camera.viewmat,
        intrinsics=camera.intrinsics,
        overlap=overlap,
    )


if __name__ == "__main__":
    main()
