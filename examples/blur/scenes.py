"""inference/scene_to_4d.py on several videos of the rendered throw, with several seeds, all
models loaded once.

    python examples/blur/scenes.py THROW MASKS OUTPUT --seeds 0 1 2 --names sharp full...

THROW has person.ply and ball.ply, made from the orbits by orbit/fit_splat.py. Writes what
measure.py needs: OUTPUT/NAME_SEED.npz, with the motion of ActionMeshV2 alone, and after its
correction with the video.
"""

import argparse
import logging
import os
import time

import numpy as np
from actionmeshv2.pipeline import ActionMeshV2
from actionmeshv2.representations.gaussians.representation import GaussiansConfig
from actionmeshv2.scene import _masked, animate_scene, load_object, SceneObject
from actionmeshv2.video import load_frames, preprocess_frames


def _some(asset) -> np.ndarray:
    """Which Gaussians are measured, the same ones each time."""
    solid = (asset.opacities > 0.1).nonzero()[:, 0].cpu().numpy()
    return np.random.default_rng(0).permutation(solid)[:30000]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("throw")
    parser.add_argument("masks")
    parser.add_argument("output")
    parser.add_argument("--names", nargs="+", required=True)
    parser.add_argument("--seeds", nargs="+", type=int, default=[0])
    parser.add_argument("--low_vram", action="store_true")
    parser.add_argument(
        "--motion_only",
        action="store_true",
        help="Stop after ActionMeshV2: OUTPUT/NAME_SEED.npz has no correction, no ball",
    )
    args = parser.parse_args()
    os.makedirs(args.output, exist_ok=True)
    amv2 = ActionMeshV2.from_pretrained(
        representation="gaussians",
        low_vram=args.low_vram,
        gaussians=GaussiansConfig(skin=True),
    )
    logging.getLogger("actionmeshv2").setLevel(logging.WARNING)
    amv2.verbose = False
    amv2.load_models()
    alone, animate = [], amv2.animate

    def kept(*given, **named):
        animation = animate(*given, **named)
        alone.append(list(animation.frames))
        return animation

    amv2.animate = kept
    ball = load_object(f"{args.throw}/ball.ply")
    points = ball.positions[ball.opacities > 0.1].numpy()
    middle = (np.quantile(points, 0.002, 0) + np.quantile(points, 0.998, 0)) / 2

    def masks_of(name: str, subject: str) -> list[np.ndarray]:
        folder = f"{args.masks}/{name}/{subject}"
        return [np.asarray(m)[..., 0] > 127 for m in load_frames(folder)]

    for seed in args.seeds:
        for name in args.names:
            path = f"{args.output}/{name}_{seed}.npz"
            if os.path.exists(path) or not os.path.isdir(f"{args.masks}/{name}/ball"):
                continue
            start = time.perf_counter()
            amv2.config.seed = seed
            alone.clear()
            if args.motion_only:
                frames = load_frames(f"{args.throw}/videos/{name}")
                masks = masks_of(name, "person")
                crops = [_masked(f, m) for f, m in zip(frames, masks, strict=True)]
                crops = preprocess_frames(crops, lambda frame: frame)
                moved = amv2.animate(crops, f"{args.throw}/person.ply").frames
                first = moved[0]
                solid = _some(first)
                positions = [f.positions.cpu().numpy()[solid] for f in moved]
                np.savez(path, alone=np.array(positions))
                print(name, seed, f"{time.perf_counter() - start:.0f} s", flush=True)
                continue
            item = SceneObject("ball", ball, masks_of(name, "ball"))
            try:
                scene = animate_scene(
                    amv2,
                    load_frames(f"{args.throw}/videos/{name}"),
                    f"{args.throw}/person.ply",
                    masks_of(name, "person"),
                    [item],
                    44.0,
                )
            except (RuntimeError, ValueError) as error:
                print(name, seed, "failed:", error, flush=True)
                continue
            first = scene.main.frames[0]
            solid = _some(first)
            track = scene.tracks[0]
            np.savez(
                path,
                view=scene.cameras.viewmats[0],
                alone=np.array([f.positions.cpu().numpy()[solid] for f in alone[0]]),
                corrected=np.array(
                    [f.positions.cpu().numpy()[solid] for f in scene.main.frames]
                ),
                ball=track.matrices,
                middle=middle,
                released=track.released,
                held=track.held,
            )
            print(name, seed, f"{time.perf_counter() - start:.0f} s", flush=True)


if __name__ == "__main__":
    main()
