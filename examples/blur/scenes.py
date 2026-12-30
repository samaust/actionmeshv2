"""The thrower of inference/scene_to_4d.py on several videos of the rendered throw, with
several seeds, all models loaded once. The ball only tells what it hides.

    python examples/blur/scenes.py THROW MASKS OUTPUT --seeds 0 1 2 --names sharp full...

THROW has person.ply, made from the orbit by orbit/fit_splat.py. Writes what
measure.py needs: OUTPUT/NAME_SEED.npz, with the motion of ActionMeshV2 alone, and after its
correction with the video.
"""

import argparse
import logging
import os
import time

import numpy as np
from actionmeshv2.pipeline import ActionMeshV2
from actionmeshv2.representations.gaussians.bodies import load_body
from actionmeshv2.representations.gaussians.representation import GaussiansConfig
from actionmeshv2.scene import _animated, _Video
from actionmeshv2.video import load_frames


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("throw")
    parser.add_argument("masks")
    parser.add_argument("output")
    parser.add_argument("--names", nargs="+", required=True)
    parser.add_argument("--seeds", nargs="+", type=int, default=[0])
    parser.add_argument("--low_vram", action="store_true")
    parser.add_argument(
        "--bodies", help="Folder of what body.py wrote: the arms follow NAME.npz"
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
            frames = load_frames(f"{args.throw}/videos/{name}")
            body = None
            if args.bodies:
                body = load_body(f"{args.bodies}/{name}.npz", np.arange(len(frames)))
            video = _Video(frames, 44.0, None, follow=True, new_hands=False)
            animation, cameras, _ = _animated(
                amv2,
                video,
                f"{args.throw}/person.ply",
                masks_of(name, "person"),
                masks_of(name, "ball"),
                0,
                body,
                None,
            )
            # Which Gaussians are measured, the same ones each time.
            solid = (animation.frames[0].opacities > 0.1).nonzero()[:, 0].cpu().numpy()
            solid = np.random.default_rng(0).permutation(solid)[:30000]
            both = {"alone": alone[0], "corrected": animation.frames}
            np.savez(
                path,
                view=cameras.viewmats[0],
                nodes=animation.node_indices,
                seed=amv2.config.seed,
                **{
                    stage: np.array([f.positions.cpu().numpy()[solid] for f in moved])
                    for stage, moved in both.items()
                },
            )
            print(name, seed, f"{time.perf_counter() - start:.0f} s", flush=True)


if __name__ == "__main__":
    main()
