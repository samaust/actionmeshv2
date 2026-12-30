"""Masks of the subjects in each video, by SAM 2, from their masks in the first frame, or
boxes around them there.

    python examples/blur/masks.py VIDEOS MASKS NAME... --first person=FILE.png ball=X0,Y0,X1,Y1
"""

import argparse
import os

import cv2
import numpy as np
import torch
from PIL import Image
from transformers import Sam2VideoModel, Sam2VideoProcessor


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("videos")
    parser.add_argument("masks")
    parser.add_argument("names", nargs="+")
    parser.add_argument("--first", nargs="+", required=True)
    args = parser.parse_args()
    first = dict(part.split("=") for part in args.first)
    where = "facebook/sam2.1-hiera-large"
    model = Sam2VideoModel.from_pretrained(where).to("cuda", torch.bfloat16)
    processor = Sam2VideoProcessor.from_pretrained(where)
    given = []
    boxes = not next(iter(first.values())).endswith(".png")
    for path in first.values():
        if boxes:
            given.append([float(x) for x in path.split(",")])
            continue
        mask = cv2.imread(path, cv2.IMREAD_UNCHANGED)
        given.append((mask[..., -1] if mask.ndim == 3 else mask) > 127)
    for name in args.names:
        files = sorted(f for f in os.listdir(f"{args.videos}/{name}") if f.endswith(".png"))
        frames = [Image.open(f"{args.videos}/{name}/{f}").convert("RGB") for f in files]
        session = processor.init_video_session(
            video=frames, inference_device="cuda", dtype=torch.bfloat16
        )
        processor.add_inputs_to_inference_session(
            inference_session=session,
            frame_idx=0,
            obj_ids=list(range(len(given))),
            **({"input_boxes": [given]} if boxes else {"input_masks": given}),
        )
        with torch.inference_mode():
            model(inference_session=session, frame_idx=0)
            for out in model.propagate_in_video_iterator(session):
                size = [[session.video_height, session.video_width]]
                found = processor.post_process_masks(
                    [out.pred_masks], original_sizes=size, binarize=True
                )[0]
                for k, subject in enumerate(first):
                    folder = f"{args.masks}/{name}/{subject}"
                    os.makedirs(folder, exist_ok=True)
                    mask = found[k].cpu().numpy().squeeze().astype(np.uint8) * 255
                    cv2.imwrite(f"{folder}/{out.frame_idx:03d}.png", mask)
        print(name, len(frames), flush=True)


if __name__ == "__main__":
    main()
