"""Videos restored by RawMoment, or by NAFNet, a deblurrer of ordinary pictures.

    python examples/blur/restore.py VIDEOS MASKS --names half full --rawmoment FOLDER
    python examples/blur/restore.py VIDEOS MASKS --names half full --nafnet FILE.pth

For VIDEOS/NAME, writes VIDEOS/NAME_raw (everything around the subjects) and NAME_rawm (only
what moves), or NAME_naf and NAME_nafm. MASKS/NAME has a folder of masks for each subject.
"""

import argparse
import json
import os
import sys
import time

import cv2
import numpy as np
import torch
from torch import nn

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", ".."))
from actionmeshv2.deblur import blend, blur_lengths, box_of, RawMoment, restore_all


class _Norm(nn.Module):
    def __init__(self, c):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(c))
        self.bias = nn.Parameter(torch.zeros(c))

    def forward(self, x):
        mean = x.mean(1, keepdim=True)
        x = (x - mean) / ((x - mean) ** 2).mean(1, keepdim=True).add(1e-6).sqrt()
        return self.weight[:, None, None] * x + self.bias[:, None, None]


class _Gate(nn.Module):
    def forward(self, x):
        a, b = x.chunk(2, dim=1)
        return a * b


class _Block(nn.Module):
    def __init__(self, c):
        super().__init__()
        self.conv1 = nn.Conv2d(c, 2 * c, 1)
        self.conv2 = nn.Conv2d(2 * c, 2 * c, 3, padding=1, groups=2 * c)
        self.conv3 = nn.Conv2d(c, c, 1)
        self.sca = nn.Sequential(nn.AdaptiveAvgPool2d(1), nn.Conv2d(c, c, 1))
        self.sg = _Gate()
        self.conv4 = nn.Conv2d(c, 2 * c, 1)
        self.conv5 = nn.Conv2d(c, c, 1)
        self.norm1, self.norm2 = _Norm(c), _Norm(c)
        self.beta = nn.Parameter(torch.zeros(1, c, 1, 1))
        self.gamma = nn.Parameter(torch.zeros(1, c, 1, 1))

    def forward(self, x):
        y = self.sg(self.conv2(self.conv1(self.norm1(x))))
        y = x + self.conv3(y * self.sca(y)) * self.beta
        return y + self.conv5(self.sg(self.conv4(self.norm2(y)))) * self.gamma


class NAFNet(nn.Module):
    """https://github.com/megvii-research/NAFNet (MIT), width 64, as trained on REDS."""

    size = 1024

    def __init__(self, path, c=64, down=(1, 1, 1, 28), up=(1, 1, 1, 1)):
        super().__init__()
        self.intro, self.ending = nn.Conv2d(3, c, 3, padding=1), nn.Conv2d(c, 3, 3, padding=1)
        self.encoders, self.downs = nn.ModuleList(), nn.ModuleList()
        self.decoders, self.ups = nn.ModuleList(), nn.ModuleList()
        for n in down:
            self.encoders.append(nn.Sequential(*[_Block(c) for _ in range(n)]))
            self.downs.append(nn.Conv2d(c, 2 * c, 2, 2))
            c *= 2
        self.middle_blks = nn.Sequential(_Block(c))
        for n in up:
            conv = nn.Conv2d(c, 2 * c, 1, bias=False)
            self.ups.append(nn.Sequential(conv, nn.PixelShuffle(2)))
            c //= 2
            self.decoders.append(nn.Sequential(*[_Block(c) for _ in range(n)]))
        self.load_state_dict(torch.load(path, weights_only=True)["params"])
        self.cuda().eval()

    @torch.inference_mode()
    def __call__(self, picture, seed=0):
        x = torch.from_numpy(picture).permute(2, 0, 1)[None].cuda()
        y, kept = self.intro(x), []
        for encoder, down in zip(self.encoders, self.downs):
            y = encoder(y)
            kept.append(y)
            y = down(y)
        y = self.middle_blks(y)
        for decoder, up, skip in zip(self.decoders, self.ups, kept[::-1]):
            y = decoder(up(y) + skip)
        return (x + self.ending(y))[0].permute(1, 2, 0).cpu().numpy()


def pictures(folder: str) -> list[np.ndarray]:
    names = sorted(n for n in os.listdir(folder) if n.endswith(".png"))
    return [
        cv2.cvtColor(cv2.imread(f"{folder}/{n}"), cv2.COLOR_BGR2RGB) for n in names
    ]


def save(folder: str, t: int, picture: np.ndarray) -> None:
    os.makedirs(folder, exist_ok=True)
    cv2.imwrite(f"{folder}/{t:03d}.png", cv2.cvtColor(picture, cv2.COLOR_RGB2BGR))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("videos")
    parser.add_argument("masks")
    parser.add_argument("--names", nargs="+", required=True)
    parser.add_argument("--rawmoment")
    parser.add_argument("--nafnet")
    parser.add_argument("--steps", type=int, default=5)
    parser.add_argument("--size", type=int, default=1024)
    parser.add_argument("--shutter", nargs="+", type=float, required=True)
    parser.add_argument("--tag")
    args = parser.parse_args()
    if args.rawmoment:
        model, tag = RawMoment(args.rawmoment, args.size, args.steps), "raw"
    else:
        model, tag = NAFNet(args.nafnet), "naf"
    tag = args.tag or tag
    for name, shutter in zip(args.names, args.shutter, strict=True):
        frames = pictures(f"{args.videos}/{name}")
        lengths = blur_lengths(frames, shutter)
        folders = sorted(os.listdir(f"{args.masks}/{name}"))
        seen = [pictures(f"{args.masks}/{name}/{f}") for f in folders]
        boxes = [
            box_of(np.any([m[t][..., 0] > 127 for m in seen], axis=0))
            for t in range(len(frames))
        ]
        start = time.perf_counter()
        for t, new in enumerate(restore_all(frames, model, boxes)):
            save(f"{args.videos}/{name}_{tag}", t, new)
            save(f"{args.videos}/{name}_{tag}m", t, blend(frames[t], new, lengths[t]))
        taken = (time.perf_counter() - start) / len(frames)
        told = {"seconds_per_frame": taken, "steps": args.steps}
        with open(f"{args.videos}/{name}_{tag}.json", "w") as file:
            json.dump(told, file)
        print(name, tag, told, flush=True)


if __name__ == "__main__":
    main()
