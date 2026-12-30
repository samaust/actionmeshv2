"""The rendered throw as a camera sees it: sharp, and blurred by its shutter.

    python examples/throw/render.py throw --steps 16 --width 1920
    python examples/blur/frames.py throw

Writes throw/videos/sharp, half and full: the shutter closed at once, open for half of the
time between two frames (1/60 s), and all of it (1/30 s). The pictures of the moments of a
frame are added as light, in front of a wall and a floor.
"""

import os
import sys

import cv2
import numpy as np

COUNT, STEPS = 46, 16


def light(picture: np.ndarray) -> np.ndarray:
    """sRGB in [0, 1] as light."""
    dark = picture / 12.92
    return np.where(picture <= 0.04045, dark, ((picture + 0.055) / 1.055) ** 2.4)


def shown(values: np.ndarray) -> np.ndarray:
    """Light as an 8 bits sRGB picture."""
    values = values.clip(0, 1)
    bright = 1.055 * np.maximum(values, 1e-9) ** (1 / 2.4) - 0.055
    return (np.where(values <= 0.0031308, 12.92 * values, bright) * 255).round()


def scenery(height: int, width: int) -> np.ndarray:
    """(H, W, 3) light of a wall and a floor, BGR, with some texture."""
    rng = np.random.default_rng(0)
    picture = np.empty((height, width, 3), np.float32)
    line = int(0.6 * height)
    picture[:line] = np.array([0.56, 0.62, 0.64])
    picture[line:] = np.array([0.30, 0.36, 0.42])
    for size, much in ((4, 0.02), (24, 0.03), (160, 0.05)):
        spots = rng.standard_normal((height // size + 2, width // size + 2))
        spots = cv2.resize(spots, (width, height), interpolation=cv2.INTER_CUBIC)
        picture += much * spots[..., None]
    for x in range(0, width, width // 7):  # panels
        picture[:line, x : x + 3] *= 0.7
    return light(picture.clip(0, 1))


def load(path: str) -> tuple[np.ndarray, np.ndarray]:
    """Light of an RGBA picture times its alpha, and the alpha."""
    picture = cv2.imread(path, cv2.IMREAD_UNCHANGED).astype(np.float32) / 255
    return light(picture[..., :3]) * picture[..., 3:], picture[..., 3:]


def main() -> None:
    root = sys.argv[1]
    behind = None
    for t in range(COUNT):
        moments = [load(f"{root}/steps/{t * STEPS + k:03d}.png") for k in range(STEPS)]
        parts = {
            "sharp": [load(f"{root}/rgb/{t:03d}.png")],
            "half": moments[STEPS // 4 : 3 * STEPS // 4],
            "full": moments,
        }
        for name, seen in parts.items():
            color = np.mean([c for c, _ in seen], axis=0)
            alpha = np.mean([a for _, a in seen], axis=0)
            if behind is None:
                behind = scenery(*alpha.shape[:2])
            os.makedirs(f"{root}/videos/{name}", exist_ok=True)
            picture = shown(color + behind * (1 - alpha)).astype(np.uint8)
            cv2.imwrite(f"{root}/videos/{name}/{t:03d}.png", picture)


if __name__ == "__main__":
    main()
