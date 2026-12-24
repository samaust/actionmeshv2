"""Picture to make a frozen orbit from, out of the first frame of a video.

    python orbit/first_frame.py --input video.mp4 --output output/orbit

Writes the picture (orbit.png), a text file with the settings and prompt of each orbit
LoRA of MiniMax H3, and photo.png: the same subject at full size, for fit_splat.py. The
orbit itself is made elsewhere (e.g. in ComfyUI).

Both LoRAs get the same picture, size, frames and steps, so that the orbits compare.
--settings author writes those each author recommends instead, with a picture each.
"""

import argparse
import os

import cv2
import numpy as np
from actionmeshv2.video import BiRefNetRemover, load_frames
from huggingface_hub import hf_hub_download
from PIL import Image

PABLODAWSON = "pablodawson/MiniMax-H3-360-Orbit-LoRA"
MATLOWAI = "MATLOWAI/MiniMax-H3-ORB360-CardSpin"
# What to set for each LoRA; its picture, size, frames and steps are filled in
LORAS = {
    "pablodawson": f"""LoRA: https://huggingface.co/{PABLODAWSON}
      minimax_h3_flf2v_lora_v1.safetensors, strength 1.0
Model: MiniMax H3 FL2VA, pruned
Pictures: {{picture}} as the first AND the last frame
Size: {{size}}, {{frames}} frames, 24 fps
Steps: {{steps}}, no guidance (CFG 1), no negative prompt, audio off
""",
    "matlowai": f"""LoRA: https://huggingface.co/{MATLOWAI}
      minimax_h3_orb360_step1500.safetensors, strength 1.0 (not the cardspin files)
Model: MiniMax H3 Ref2VA, pruned
Pictures: {{picture}} as the only reference, <Picture 1>
Size: {{size}}, {{frames}} frames, 24 fps
Steps: {{steps}}, no guidance (CFG 1), no negative prompt, audio off
""",
}
# Sizes (width, height) to choose from, frames, steps. "same": what pablodawson was
# trained at; matlowai was trained at 73 frames too, and at sizes on both sides of 768.
SAME = [(768, 768)], 73, 28
AUTHOR = {
    "pablodawson": SAME,
    "matlowai": (
        [(800, 800), (832, 1024), (672, 832), (1024, 768), (1152, 768)],
        124,
        20,
    ),
}
# The prompt of matlowai times its orbit for 124 frames: a third of the turn at each of
# these. The same thirds for 73 frames.
TIMES_124 = (
    "1.708333 seconds (zero-based frame 41)",
    "3.416667 seconds (zero-based frame 82)",
    "5.125000 seconds (zero-based frame 123)",
)
TIMES_73 = (
    "1.000000 seconds (zero-based frame 24)",
    "2.000000 seconds (zero-based frame 48)",
    "3.000000 seconds (zero-based frame 72)",
)
MARGIN = 0.08  # around the subject, as a share of its size


def crop_box(
    subject: tuple[int, int, int, int], size: tuple[int, int]
) -> tuple[int, int, int, int]:
    """The (x0, y0, x1, y1) box with the shape of ``size`` around the subject's box; it
    can go past the edges of the frame."""
    x0, y0, x1, y1 = subject
    scale = max((x1 - x0) / size[0], (y1 - y0) / size[1]) * (1 + 2 * MARGIN)
    width, height = scale * size[0], scale * size[1]
    left, top = (x0 + x1 - width) / 2, (y0 + y1 - height) / 2
    return round(left), round(top), round(left + width), round(top + height)


def crop(frame: np.ndarray, box: tuple[int, int, int, int]) -> np.ndarray:
    """The frame in a box, its edges stretched and blurred where the box goes past."""
    x0, y0, x1, y1 = box
    height, width = frame.shape[:2]
    left, top = max(0, -x0), max(0, -y0)
    right, bottom = max(0, x1 - width), max(0, y1 - height)
    if left + top + right + bottom == 0:
        return frame[y0:y1, x0:x1]
    padded = cv2.copyMakeBorder(frame, top, bottom, left, right, cv2.BORDER_REPLICATE)
    soft = cv2.GaussianBlur(padded, (0, 0), 0.02 * max(padded.shape))
    soft[top : top + height, left : left + width] = frame
    return soft[y0 + top : y1 + top, x0 + left : x1 + left]


def prompt(name: str, frames: int) -> str:
    """The prompt the LoRA was trained with, from its Hugging Face page, with its times
    set for the number of frames."""
    if name == "pablodawson":
        with open(hf_hub_download(PABLODAWSON, "README.md"), encoding="utf-8") as file:
            section = file.read().split("## Prompt", 1)[1]
        return section.split("```text", 1)[1].split("```", 1)[0].strip()
    path = hf_hub_download(MATLOWAI, "prompts/orbit_realscene_caption.txt")
    with open(path, encoding="utf-8") as file:
        text = file.read().strip()
    if frames == 73:
        for old, new in zip(TIMES_124, TIMES_73):
            if old not in text:
                raise ValueError(f"the prompt of {MATLOWAI} changed: no {old!r} in it")
            text = text.replace(old, new)
    return text


def main() -> None:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--input", required=True, help="Video, or folder of frames")
    parser.add_argument("--output", required=True, help="Output folder")
    parser.add_argument(
        "--start_frame",
        type=int,
        default=0,
        help="Frame to freeze (default: the first)",
    )
    parser.add_argument(
        "--lora", choices=[*LORAS, "all"], default="all", help="default: %(default)s"
    )
    parser.add_argument(
        "--settings",
        choices=("same", "author"),
        default="same",
        help="Size, frames and steps: the same for all, to compare them, or those of "
        "each author (default: %(default)s)",
    )
    parser.add_argument(
        "--triposplat",
        default="VAST-AI/TripoSplat",
        help="TripoSplat weights, for the mask (HF repo or folder; default: %(default)s)",
    )
    parser.add_argument("--local_dir", help="Download folder of the weights")
    parser.add_argument("--device", default="cuda")
    args = parser.parse_args()

    frame = load_frames(args.input, args.start_frame, 1, 1)[0]
    cut = BiRefNetRemover(args.device, args.triposplat, args.local_dir)(frame)
    subject = cut.getchannel("A").getbbox()
    if subject is None:
        raise ValueError("no subject was found in the frame")
    rgb = np.array(frame.convert("RGB"))
    os.makedirs(args.output, exist_ok=True)

    # The photo: background included, for the cameras, and the subject in the alpha.
    height, width = rgb.shape[:2]
    shape = (subject[2] - subject[0], subject[3] - subject[1])
    x0, y0, x1, y1 = crop_box(subject, shape)
    window = slice(max(0, y0), min(height, y1)), slice(max(0, x0), min(width, x1))
    Image.fromarray(np.array(cut)[window]).save(os.path.join(args.output, "photo.png"))

    for name in LORAS if args.lora == "all" else [args.lora]:
        same = args.settings == "same"
        sizes, frames, steps = SAME if same else AUTHOR[name]
        # The size that shows the subject largest.
        size = min(sizes, key=lambda s: max(shape[0] / s[0], shape[1] / s[1]))
        picture = crop(rgb, crop_box(subject, size))
        shrinks = picture.shape[1] > size[0]
        picture = cv2.resize(
            picture, size, interpolation=cv2.INTER_AREA if shrinks else cv2.INTER_CUBIC
        )
        picture_name = "orbit.png" if same else f"{name}.png"
        Image.fromarray(picture).save(os.path.join(args.output, picture_name))
        text = LORAS[name].format(
            picture=picture_name,
            size=f"{size[0]} x {size[1]}",
            frames=frames,
            steps=steps,
        )
        with open(
            os.path.join(args.output, f"{name}.txt"), "w", encoding="utf-8"
        ) as file:
            file.write(f"{text}\nPrompt:\n\n{prompt(name, frames)}\n")
        print(
            f"{name}: {picture_name}, {size[0]} x {size[1]}, {frames} frames, {steps} "
            f"steps; prompt in {name}.txt"
        )
    print(f"photo.png: the subject is {shape[1]} pixels high in the video")


if __name__ == "__main__":
    main()
