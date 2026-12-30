"""The splat that TripoSplat makes from one frame, when this frame is sharp, blurred, or
restored, against the sharp picture.

    python examples/blur/asset.py THROW MASKS OUTPUT --frames 26 28 30 --names sharp full full_raw

The splat is seen from the camera that shows it best in the picture it was made from, and
compared to the sharp picture of the same frame: LPIPS of the whole person, and of the head.
"""

import argparse
import json
import os

import lpips
import numpy as np
import torch
from actionmeshv2.pipeline import ActionMeshV2
from actionmeshv2.representations.gaussians.gaussians import rasterize
from actionmeshv2.representations.gaussians.matching import match_camera
from actionmeshv2.representations.gaussians.representation import GaussiansConfig
from actionmeshv2.video import on_white
from PIL import Image


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("throw")
    parser.add_argument("masks")
    parser.add_argument("output")
    parser.add_argument("--frames", nargs="+", type=int, required=True)
    parser.add_argument("--names", nargs="+", required=True)
    parser.add_argument("--seeds", nargs="+", type=int, default=[0])
    args = parser.parse_args()
    os.makedirs(args.output, exist_ok=True)
    far = lpips.LPIPS(net="alex", verbose=False).cuda()
    amv2 = ActionMeshV2.from_pretrained(
        representation="gaussians", low_vram=True, gaussians=GaussiansConfig(skin=True)
    )
    result = {}

    def picture(name: str, t: int) -> Image.Image:
        frame = Image.open(f"{args.throw}/videos/{name}/{t:03d}.png").convert("RGB")
        frame.putalpha(Image.open(f"{args.masks}/{name}/person/{t:03d}.png").convert("L"))
        return frame

    def tensor(image: np.ndarray) -> torch.Tensor:
        return torch.from_numpy(image.copy()).permute(2, 0, 1)[None].cuda().float() / 127.5 - 1

    for t in args.frames:
        truth = picture("sharp", t)
        y, x = np.nonzero(np.asarray(truth)[..., 3] > 127)
        side = int(1.1 * max(np.ptp(x), np.ptp(y)))
        left, top = int(x.min() + x.max() - side) // 2, int(y.min() + y.max() - side) // 2
        square = (left, top, left + side, top + side)
        true = np.asarray(on_white(truth.crop(square)).resize((512, 512)))
        head = slice(0, 128)
        for name in args.names:
            for seed in args.seeds:
                made = amv2.representation.generate(picture(name, t), seed)
                asset = made.gaussians.to(amv2.device)  # Y-up, its front towards +Z
                camera, overlap = match_camera(asset, picture(name, t), None, 44.0)
                size = 512
                shown = rasterize(
                    asset,
                    torch.from_numpy(camera.viewmat)[None].float().cuda(),
                    torch.from_numpy(camera.cropped((left, top, side), size))[None].float().cuda(),
                    size,
                    size,
                )
                colors, alpha = shown[0][0], shown[1][0]
                mine = ((colors + 1 - alpha).clamp(0, 1) * 255).byte().cpu().numpy()
                Image.fromarray(mine).save(f"{args.output}/{t}_{name}_{seed}.png")
                with torch.no_grad():
                    whole = float(far(tensor(mine), tensor(true)))
                    top_only = float(far(tensor(mine[head]), tensor(true[head])))
                key = f"{t}_{name}_{seed}"
                result[key] = {"lpips": whole, "lpips_top": top_only, "overlap": overlap}
                print(key, result[key], flush=True)
        Image.fromarray(true).save(f"{args.output}/{t}_true.png")
    with open(f"{args.output}/asset.json", "w") as file:
        json.dump(result, file, indent=1)


if __name__ == "__main__":
    main()
