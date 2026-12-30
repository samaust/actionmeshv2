# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

"""Animate a character and the rigid objects that it holds or throws, or two people who may
touch each other, from one video.

    python inference/scene_to_4d.py --input video.mp4 \\
        --asset character.ply --masks masks/character \\
        --object football.ply masks/football --fov 60 --output output/throw

    python inference/scene_to_4d.py --input video.mp4 \\
        --asset one.ply --masks masks/one --body one.npz \\
        --partner other.ply masks/other other.npz --fov 60 --output output/handshake

The character is posed as the first frame, or as --asset_frame, Y-up; an object can have
any orientation, place and size; a second person, any size. Masks are images, one per frame
(white: seen), or a video, e.g. from SAM 2. If the camera moves, give its motion, found by
ViPE, with --camera.

Writes output/scene/frame_###.ply (everything), a folder per asset with its nodes.npz,
and output/scene.json (camera, and place of the objects, at every frame; when hands touch).
"""

import argparse
import logging
import os

import numpy as np
from actionmeshv2.pipeline import ActionMeshV2, ActionMeshV2Config
from actionmeshv2.representations.gaussians.bodies import load_body
from actionmeshv2.representations.gaussians.cameras import load_vipe
from actionmeshv2.representations.gaussians.representation import (
    check_gaussians_file,
    GaussiansConfig,
)
from actionmeshv2.scene import animate_scene, load_object, Partner, SceneObject
from actionmeshv2.video import load_frames

logger: logging.Logger = logging.getLogger("actionmeshv2")


def _parser() -> argparse.ArgumentParser:
    """The command-line options, in groups."""
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    files = parser.add_argument_group("files")
    files.add_argument("--input", required=True, help="Video file, or folder of frames")
    files.add_argument(
        "--asset", required=True, help="3D Gaussians (PLY) of the character"
    )
    files.add_argument(
        "--asset_frame",
        type=int,
        help="Frame of the video that shows the pose of the character, counted as "
        "--start_frame, e.g. one where the hands are empty: what an object hides is "
        "missing from the asset (experimental; default: the first frame used)",
    )
    files.add_argument("--masks", required=True, help="Its masks: folder, or video")
    files.add_argument(
        "--object",
        action="append",
        default=[],
        nargs="+",
        metavar=("ASSET MASKS", "SIZE"),
        help="3D Gaussians (PLY) of a rigid object, and its masks; then its longest "
        "dimension, in units of --asset, if it touches nothing in the first frame. "
        "Once for each object",
    )
    files.add_argument(
        "--partner",
        nargs="+",
        metavar=("ASSET MASKS", "BODY"),
        help="3D Gaussians (PLY) of a second person, Y-up, and the masks; then the file "
        "for this person like that of --body: with both, the hands of the two join where "
        "they touch (experimental; not with --object)",
    )
    files.add_argument(
        "--partner_frame",
        type=int,
        help="Frame of the video that shows the pose of --partner (default: as "
        "--asset_frame)",
    )
    files.add_argument("--output", required=True, help="Output folder")

    video = parser.add_argument_group("video")
    video.add_argument(
        "--fov",
        type=float,
        help="Degrees the video spans horizontally: about 65 for a phone held "
        "sideways, 40 upright (default: 60, or what --camera tells)",
    )
    video.add_argument(
        "--camera",
        help="Output folder of ViPE (`vipe infer`) for the same video, if the camera "
        "moves (default: it does not)",
    )
    video.add_argument(
        "--camera_tilt",
        type=float,
        help="Degrees the camera looks above the horizon in --asset_frame (below: "
        "negative), e.g. from GeoCalib, for a splat made from a picture taken from below: "
        "the scene is turned to be level, and the splat straightened as far as --body "
        "tells that it is wrong (experimental; default: as the splat tells)",
    )
    video.add_argument(
        "--body",
        help="NPZ file of a model of the human body for the same video, for the arms of a "
        "person that an object hides, and their fingers (see README)",
    )
    video.add_argument("--start_frame", type=int, default=0, help="First frame")
    video.add_argument("--stride", type=int, default=1, help="Keep every n-th frame")
    video.add_argument("--max_frames", type=int, help="At most this many frames")
    video.add_argument(
        "--video_size",
        type=int,
        default=ActionMeshV2Config.video_size,
        help="Side in pixels of the frames that the motion model sees, a multiple of 14; "
        "it is trained with %(default)s, more is experimental (default: %(default)s)",
    )

    video.add_argument(
        "--no_follow",
        action="store_true",
        help="Keep the motion of the character as ActionMeshV2 generates it, instead of "
        "moving it to match its outline and colors in the video",
    )

    video.add_argument(
        "--no_touch",
        action="store_true",
        help="The hands of --partner only pass in front of those of the character, or "
        "behind, where they meet in the video",
    )

    video.add_argument(
        "--keep_hands",
        action="store_true",
        help="Keep the hands of the splats, instead of new ones made from --body and "
        "painted from the video",
    )

    models = parser.add_argument_group("models")
    models.add_argument(
        "--weights",
        default="facebook/ActionMeshV2",
        help="ActionMeshV2 weights (HF repo or folder; default: %(default)s)",
    )
    models.add_argument(
        "--dinov2",
        default="facebook/dinov2-large",
        help="DINOv2 weights (HF repo or folder; default: %(default)s)",
    )
    models.add_argument(
        "--triposplat",
        default="VAST-AI/TripoSplat",
        help="TripoSplat weights (HF repo or folder; default: %(default)s)",
    )
    models.add_argument(
        "--local_dir",
        help="Download folder of the weights (default: the Hugging Face cache)",
    )

    run = parser.add_argument_group("run")
    run.add_argument("--seed", type=int, default=42, help="Random seed")
    run.add_argument("--device", default="cuda", help="e.g. cuda:1")
    run.add_argument("--low_vram", action="store_true", help="Less GPU memory, slower")
    return parser


def _load_masks(path: str, args: argparse.Namespace, size: tuple) -> list[np.ndarray]:
    """(T,) (H, W) booleans of the masks of the frames used."""
    masks = []
    for image in load_frames(path, args.start_frame, args.stride, args.max_frames):
        if image.size != size:
            raise ValueError(f"{path}: masks of {image.size}, for frames of {size}")
        pixels = np.asarray(image)
        # In the alpha if there is one, else white on black.
        alpha = pixels[..., 3]
        masks.append((alpha if alpha.min() < 255 else pixels[..., :3].max(2)) > 127)
    return masks


def _frame_used(
    args: argparse.Namespace, count: int, frame: int | None, option: str
) -> int:
    """The frame of an asset among the ``count`` frames used."""
    if frame is None:
        return 0
    index, rest = divmod(frame - args.start_frame, args.stride)
    if rest or not 0 <= index < count:
        last = args.start_frame + (count - 1) * args.stride
        raise ValueError(
            f"{option} {frame} is not used: frames {args.start_frame} "
            f"to {last}, every {args.stride}"
        )
    return index


def main() -> None:
    os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")
    parser = _parser()
    args = parser.parse_args()
    if bool(args.object) == bool(args.partner):
        parser.error("give either --object or --partner")
    if args.partner and len(args.partner) not in (2, 3):
        parser.error("--partner takes an asset, its masks, and a body")
    check_gaussians_file(args.asset)
    objects = []
    for path, *_ in args.object:
        check_gaussians_file(path)
    frames = load_frames(args.input, args.start_frame, args.stride, args.max_frames)
    window_size = ActionMeshV2Config.window_size
    if len(frames) < window_size:
        raise ValueError(
            f"at least {window_size} frames are needed: {len(frames)} read"
        )
    asset_frame = _frame_used(args, len(frames), args.asset_frame, "--asset_frame")
    size = frames[0].size
    masks = _load_masks(args.masks, args, size)
    for path, folder, *rest in args.object:
        name = os.path.splitext(os.path.basename(path))[0]
        seen = _load_masks(folder, args, size)
        length = float(rest[0]) if rest else None
        objects.append(SceneObject(name, load_object(path), seen, length))
    used = args.start_frame + args.stride * np.arange(len(frames))
    motion = None
    if args.camera is not None:
        video = os.path.splitext(os.path.basename(os.path.normpath(args.input)))[0]
        motion = load_vipe(args.camera, used, video)
    body = None
    if args.body is not None:
        body = load_body(args.body, used)
    partner = None
    if args.partner:
        path, folder, *rest = args.partner
        check_gaussians_file(path)
        there = asset_frame
        if args.partner_frame is not None:
            there = _frame_used(
                args, len(frames), args.partner_frame, "--partner_frame"
            )
        partner = Partner(
            path,
            _load_masks(folder, args, size),
            load_body(rest[0], used) if rest else None,
            there,
            not args.no_touch,
        )
    fov = args.fov or (60.0 if motion is None else motion.fov)
    names = [os.path.splitext(os.path.basename(args.asset))[0]]
    names += [item.name for item in objects]
    counts = [len(masks), *(len(item.masks) for item in objects)]
    if partner is not None:
        names.append(os.path.splitext(os.path.basename(partner.asset))[0])
        counts.append(len(partner.masks))
    if len({*names, "scene"}) <= len(names):
        raise ValueError(f"the files of the assets need different names: {names}")
    for name, count in zip(names, counts):
        if count != len(frames):
            raise ValueError(f"{name}: {count} masks for {len(frames)} frames")

    amv2 = ActionMeshV2.from_pretrained(
        args.weights,
        representation="gaussians",
        dinov2=args.dinov2,
        triposplat=args.triposplat,
        local_dir=args.local_dir,
        device=args.device,
        verbose=True,
        seed=args.seed,
        video_size=args.video_size,
        low_vram=args.low_vram,
        gaussians=GaussiansConfig(skin=True),
    )
    amv2.load_models()
    scene = animate_scene(
        amv2,
        frames,
        args.asset,
        masks,
        objects,
        fov,
        asset_frame,
        not args.no_follow,
        motion,
        body,
        args.camera_tilt,
        partner,
        not args.keep_hands,
    )
    scene.save(args.output)
    logger.info(f"Saved to {os.path.abspath(args.output)}")


if __name__ == "__main__":
    main()
