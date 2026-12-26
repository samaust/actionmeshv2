"""3D Gaussians of the subject of a frozen orbit video, posed as its first frame.

    python orbit/fit_splat.py --orbit orbit.mp4 --photo output/orbit/photo.png \
        --output output/orbit/splat

Then animate them with the video the first frame comes from:

    python inference/video_to_4d.py --input video.mp4 --matting birefnet \
        --representation gaussians --asset output/orbit/splat/gaussians.ply --skin \
        --output output/animated

Writes gaussians.ply (Y-up, the first view from +Z), report.json (how well the orbit
holds as a frozen 3D scene; compare.py puts several side by side), sheet.jpg (the orbit
above, the Gaussians below, at frames they were not fitted to) and turntable.mp4.
Needs gsplat, pycolmap and a GPU.
"""

import argparse
import json
import logging
import math
import os
import sys

import cv2
import imageio.v2 as imageio
import numpy as np
import torch
from actionmeshv2.orbit import cameras, training
from actionmeshv2.orbit.cameras import Scene, View
from actionmeshv2.representations.gaussians.gaussians import Gaussians, save_ply
from actionmeshv2.video import BiRefNetRemover, load_frames
from PIL import Image

logger: logging.Logger = logging.getLogger("actionmeshv2")

CELL = 384  # side of a picture of the sheet, in pixels
HEAD = 0.22  # share of the subject's height shown as its head
TURNTABLE_FRAMES = 96


def find_cameras(
    frames: list[np.ndarray],
    masks: list[np.ndarray],
    photo: tuple[np.ndarray, np.ndarray] | None,
    method: str,
    config: training.TrainingConfig,
    device: str,
) -> tuple[Scene, np.ndarray, str]:
    """The normalized scene, the points filling its subject, and the method used."""
    if method != "circle":
        try:
            scene, hull = cameras.solve(frames, masks, photo).normalized()
            return scene, hull, "colmap"
        except (RuntimeError, ValueError) as error:
            if method == "colmap":
                raise
            logger.warning(f"{error}: assuming a regular circle instead")
    # Which way it turns: the one that predicts the frames kept out best.
    config.camera_lr = 1e-3
    trial = training.TrainingConfig(
        iterations=min(1_500, config.iterations),
        max_gaussians=30_000,
        initial_gaussians=20_000,
        camera_lr=config.camera_lr,
    )
    best = None
    for turn in (-360.0, 360.0):
        scene, hull = cameras.circle(frames, masks, turn, photo).normalized()
        score = training.train(scene, hull, trial, device).score
        logger.info(
            f"Circle of {turn:+.0f} degrees: {score:.1f} dB on the frames kept out"
        )
        if best is None or score > best[0]:
            best = score, scene, hull
    return best[1], best[2], "circle"


# ----------------------------------------------------------------------
# Pictures
# ----------------------------------------------------------------------


def _shot(
    gaussians: Gaussians, view: View, box: tuple[int, int, int, int]
) -> np.ndarray:
    """(CELL, CELL, 3) render on white of a square box of a view."""
    x0, y0, x1, _ = box
    scale = CELL / (x1 - x0)
    intrinsics = view.intrinsics.copy()
    intrinsics[:2, 2] -= [x0, y0]
    intrinsics[:2] *= scale
    device = gaussians.positions.device
    colors, alphas = training.render(
        gaussians,
        torch.from_numpy(view.viewmat).float().to(device),
        torch.from_numpy(intrinsics).float().to(device),
        CELL,
        CELL,
    )
    return ((colors + 1 - alphas).clamp(0, 1) * 255).round().byte().cpu().numpy()


def _picture(view: View, box: tuple[int, int, int, int]) -> np.ndarray:
    """(CELL, CELL, 3) the subject of a view on white, in a square box."""
    x0, y0, x1, y1 = box
    alpha = view.mask[..., None] / 255
    image = np.dstack([view.image * alpha + 255 * (1 - alpha)]).astype(np.uint8)
    pad = max(0, -x0, -y0, x1 - image.shape[1], y1 - image.shape[0])
    image = cv2.copyMakeBorder(
        image, pad, pad, pad, pad, cv2.BORDER_CONSTANT, value=(255, 255, 255)
    )
    image = image[y0 + pad : y1 + pad, x0 + pad : x1 + pad]
    shrinks = image.shape[0] > CELL
    how = cv2.INTER_AREA if shrinks else cv2.INTER_CUBIC
    return cv2.resize(image, (CELL, CELL), interpolation=how)


def _boxes(mask: np.ndarray) -> tuple[tuple[int, ...], tuple[int, ...]]:
    """Square (x0, y0, x1, y1) boxes of the subject and of its top."""
    x, y, width, height = cv2.boundingRect((mask > 127).astype(np.uint8))
    side = round(1.08 * max(width, height))
    left, top = x + width // 2 - side // 2, y + height // 2 - side // 2
    whole = (left, top, left + side, top + side)
    head = max(8, round(HEAD * height))
    columns = np.nonzero((mask[y : y + head] > 127).any(axis=0))[0]
    middle = int(np.median(columns)) if len(columns) else x + width // 2
    return whole, (middle - head // 2, y, middle - head // 2 + head, y + head)


def sheet(gaussians: Gaussians, scene: Scene, held_out: list[int]) -> np.ndarray:
    """Pictures (rows 1 and 3) and Gaussians (rows 2 and 4): the first view, then the
    frames kept out of the training nearest to four sides; whole, then the head."""
    turned = dict(zip((view.frame for view in scene.orbit), scene.azimuths()))
    way = np.sign(turned[max(turned)]) or 1.0
    chosen = [scene.views[0]]
    for angle in (45, 90, 180, 270):
        near = min(held_out, key=lambda f: abs(turned[f] - way * angle))
        chosen.append(next(view for view in scene.orbit if view.frame == near))
    columns = []
    for view in chosen:
        cells = []
        for box in _boxes(view.mask):
            cells += [_picture(view, box), _shot(gaussians, view, box)]
        columns.append(np.concatenate(cells, axis=0))
    return np.concatenate(columns, axis=1)


def turntable(gaussians: Gaussians, size: int = 720) -> np.ndarray:
    """(F, size, size, 3) frames of a camera going around the Gaussians."""
    device = gaussians.positions.device
    focal = size / 2 / math.tan(math.radians(20))
    intrinsics = np.array([[focal, 0, size / 2], [0, focal, size / 2], [0, 0, 1.0]])
    reach = float(gaussians.positions.norm(dim=1).quantile(0.999))
    distance = 1.08 * reach / math.sin(math.radians(20))
    frames = []
    for i in range(TURNTABLE_FRAMES):
        angle = 2 * math.pi * i / TURNTABLE_FRAMES
        back = np.array([math.sin(angle), 0.0, math.cos(angle)])
        viewmat = np.eye(4)
        viewmat[:3, :3] = np.stack([np.cross(cameras.UP, back), -cameras.UP, -back])
        viewmat[2, 3] = distance
        colors, alphas = training.render(
            gaussians,
            torch.from_numpy(viewmat).float().to(device),
            torch.from_numpy(intrinsics).float().to(device),
            size,
            size,
        )
        image = ((colors + 1 - alphas).clamp(0, 1) * 255).round().byte()
        frames.append(image.cpu().numpy())
    return np.stack(frames)


# ----------------------------------------------------------------------
# Command line
# ----------------------------------------------------------------------


def _parser() -> argparse.ArgumentParser:
    """The command-line options."""
    config = training.TrainingConfig()
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--orbit", required=True, help="Video, or folder of frames")
    parser.add_argument(
        "--photo",
        help="Picture the orbit was made from, larger and with a mask (photo.png of "
        "first_frame.py): gives the front its full detail and colors",
    )
    parser.add_argument("--output", required=True, help="Output folder")
    parser.add_argument(
        "--cameras",
        choices=("auto", "colmap", "circle"),
        default="auto",
        help="From the pictures (colmap), or a regular circle; auto: the second if the "
        "first fails (default: %(default)s)",
    )
    parser.add_argument("--iterations", type=int, default=config.iterations)
    parser.add_argument("--max_gaussians", type=int, default=config.max_gaussians)
    parser.add_argument(
        "--triposplat",
        default="VAST-AI/TripoSplat",
        help="TripoSplat weights, for the masks (HF repo or folder; default: "
        "%(default)s)",
    )
    parser.add_argument("--local_dir", help="Download folder of the weights")
    parser.add_argument("--device", default="cuda")
    return parser


def _split(frame: Image.Image) -> tuple[np.ndarray, np.ndarray]:
    """The colors and the mask of an RGBA picture."""
    rgba = np.array(frame)
    return rgba[..., :3], rgba[..., 3]


def main() -> None:
    logging.basicConfig(format="%(message)s")
    logger.setLevel(logging.INFO)
    args = _parser().parse_args()
    remover = BiRefNetRemover(args.device, args.triposplat, args.local_dir)
    cut = [_split(remover(frame)) for frame in load_frames(args.orbit)]
    frames, masks = [list(part) for part in zip(*cut)]
    empty = [i for i, mask in enumerate(masks) if not (mask > 127).any()]
    if empty:
        raise ValueError(f"no subject was found in frames {empty} of the orbit")
    photo = _split(remover(Image.open(args.photo))) if args.photo else None
    del remover  # frees its GPU memory
    height, width = frames[0].shape[:2]
    logger.info(f"Orbit: {len(frames)} frames of {width} x {height}")

    config = training.TrainingConfig(
        iterations=args.iterations, max_gaussians=args.max_gaussians
    )
    scene, hull, method = find_cameras(
        frames, masks, photo, args.cameras, config, args.device
    )
    training.match_colors(scene)
    fit = training.train(scene, hull, config, args.device)
    for view, viewmat in zip(scene.views, fit.viewmats.double().numpy()):
        view.viewmat = viewmat

    os.makedirs(args.output, exist_ok=True)
    save_ply(fit.gaussians, os.path.join(args.output, "gaussians.ply"))
    turned, tilt = scene.azimuths(), scene.elevations()
    subject = np.median([np.ptp(np.nonzero(m > 127)[0]) + 1 for m in masks])
    report = {
        "orbit": os.path.basename(os.path.normpath(args.orbit)),
        "frames": len(frames),
        "size": [width, height],
        "subject_height": int(subject),
        "cameras": method,
        "frames_placed": len(scene.orbit),
        "photo_placed": scene.views[0].frame < 0,
        "reprojection_error": scene.error and round(scene.error, 3),
        "turn": round(float(turned[-1]), 1),
        "elevation": [round(float(tilt.min()), 1), round(float(tilt.max()), 1)],
        "held_out_psnr": round(fit.score, 2),
        "worst_frame": min(fit.scores, key=fit.scores.get),
        "psnr_by_frame": {f: round(s, 2) for f, s in fit.scores.items()},
        "gaussians": len(fit.gaussians.positions),
    }
    with open(os.path.join(args.output, "report.json"), "w") as file:
        json.dump(report, file, indent=2)

    gaussians = fit.gaussians.to(args.device)
    with torch.no_grad():
        picture = sheet(gaussians, scene, list(fit.scores))
        Image.fromarray(picture).save(
            os.path.join(args.output, "sheet.jpg"), quality=92
        )
        imageio.mimwrite(
            os.path.join(args.output, "turntable.mp4"),
            turntable(gaussians),
            fps=24,
            quality=8,
        )
    logger.info(
        f"{report['frames_placed']}/{len(frames)} frames placed ({method}), turn "
        f"{report['turn']:+.0f} degrees, {fit.score:.1f} dB on the frames kept out, "
        f"{report['gaussians']:,} Gaussians\nSaved to {os.path.abspath(args.output)}"
    )


if __name__ == "__main__":
    main()
    # Everything is saved. Python's own exit can crash in pycolmap (segmentation fault),
    # which would stop a script that checks for errors.
    sys.stdout.flush()
    sys.stderr.flush()
    os._exit(0)
