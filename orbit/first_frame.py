"""Pictures to make a frozen orbit from, out of the first frame of a video.

    python orbit/first_frame.py --input video.mp4 --output output/orbit

Writes, for each orbit LoRA of MiniMax H3, the picture at a size it works at and a text
file with its settings and prompt, and photo.png: the same subject at full size, for
fit_splat.py. The orbit itself is made elsewhere (e.g. in ComfyUI).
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
# Name, sizes the LoRA works at (width, height), settings
LORAS = {
    "pablodawson": (
        [(768, 768)],
        f"""LoRA: https://huggingface.co/{PABLODAWSON}
      minimax_h3_flf2v_lora_v1.safetensors, strength 1.0
Model: MiniMax H3 FL2VA, pruned
Pictures: pablodawson.png as the first AND the last frame
Size: {{size}}, 73 frames, 24 fps
Steps: 28, no guidance (CFG 1), no negative prompt, audio off
""",
    ),
    "matlowai": (
        [(800, 800), (832, 1024), (672, 832), (1024, 768), (1152, 768)],
        f"""LoRA: https://huggingface.co/{MATLOWAI}
      minimax_h3_orb360_step1500.safetensors, strength 1.0 (not the cardspin files)
Model: MiniMax H3 Ref2VA
Pictures: matlowai.png as the only reference, <Picture 1>
Size: {{size}}, 124 frames, 24 fps
Steps: 20
""",
    ),
}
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


def prompt(name: str) -> str:
    """The prompt the LoRA was trained with, from its Hugging Face page."""
    if name == "matlowai":
        path = hf_hub_download(MATLOWAI, "prompts/orbit_realscene_caption.txt")
        with open(path, encoding="utf-8") as file:
            return file.read()
    with open(hf_hub_download(PABLODAWSON, "README.md"), encoding="utf-8") as file:
        section = file.read().split("## Prompt", 1)[1]
    return section.split("```text", 1)[1].split("```", 1)[0].strip()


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
        sizes, settings = LORAS[name]
        # The size that shows the subject largest.
        size = min(sizes, key=lambda s: max(shape[0] / s[0], shape[1] / s[1]))
        picture = crop(rgb, crop_box(subject, size))
        shrinks = picture.shape[1] > size[0]
        picture = cv2.resize(
            picture, size, interpolation=cv2.INTER_AREA if shrinks else cv2.INTER_CUBIC
        )
        Image.fromarray(picture).save(os.path.join(args.output, f"{name}.png"))
        text = settings.format(size=f"{size[0]} x {size[1]}")
        with open(
            os.path.join(args.output, f"{name}.txt"), "w", encoding="utf-8"
        ) as file:
            file.write(f"{text}\nPrompt:\n\n{prompt(name)}\n")
        print(f"{name}.png: {size[0]} x {size[1]}, settings and prompt in {name}.txt")
    print(f"photo.png: the subject is {shape[1]} pixels high in the video")


if __name__ == "__main__":
    main()
