"""Orbits side by side, from the folders fit_splat.py wrote.

    python orbit/compare.py output/orbit/pablodawson output/orbit/matlowai \
        --output output/orbit/compare.jpg

Prints a table and stacks the sheets. The most frozen orbit has the highest PSNR on the
frames kept out of the fitting; for the likeness, look at the heads. The PSNR only compares
orbits of the same size and number of frames: with more frames, each one kept out is closer
to those that were fitted, and easier to predict.
"""

import argparse
import json
import os

import numpy as np
from PIL import Image, ImageDraw, ImageFont

ROWS = (
    ("Orbit", lambda r: f"{r['size'][0]} x {r['size'][1]}, {r['frames']} frames"),
    ("Frames placed", lambda r: f"{r['frames_placed']}/{r['frames']} ({r['cameras']})"),
    ("Subject height (px)", lambda r: str(r["subject_height"])),
    ("Turn (degrees)", lambda r: f"{r['turn']:+.0f}"),
    ("Reprojection error (px)", lambda r: str(r["reprojection_error"] or "-")),
    ("PSNR, frames kept out (dB)", lambda r: f"{r['held_out_psnr']:.2f}"),
    (
        "Worst frame (dB)",
        lambda r: f"{min(r['psnr_by_frame'].values()):.2f} (#{r['worst_frame']})",
    ),
    ("Gaussians", lambda r: f"{r['gaussians']:,}"),
)
BANNER = 48


def main() -> None:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("folders", nargs="+", help="Output folders of fit_splat.py")
    parser.add_argument("--output", required=True, help="Picture to write (JPEG)")
    args = parser.parse_args()

    names, reports, sheets = [], [], []
    for folder in args.folders:
        names.append(os.path.basename(os.path.normpath(folder)))
        with open(os.path.join(folder, "report.json")) as file:
            reports.append(json.load(file))
        picture = Image.open(os.path.join(folder, "sheet.jpg")).convert("RGB")
        banner = Image.new("RGB", (picture.width, BANNER), "white")
        text = f"{names[-1]}: {reports[-1]['held_out_psnr']:.1f} dB"
        font = ImageFont.load_default(size=28)
        ImageDraw.Draw(banner).text((12, 8), text, fill="black", font=font)
        sheets += [np.asarray(banner), np.asarray(picture)]

    width = max(26, *(len(name) + 2 for name in names))
    print(" " * 28 + "".join(name.ljust(width) for name in names))
    for title, value in ROWS:
        print(title.ljust(28) + "".join(value(r).ljust(width) for r in reports))
    if len({(*report["size"], report["frames"]) for report in reports}) > 1:
        print("Different sizes or numbers of frames: do not compare the PSNR")
    os.makedirs(os.path.dirname(os.path.abspath(args.output)), exist_ok=True)
    Image.fromarray(np.concatenate(sheets)).save(args.output, quality=90)
    print(f"Saved to {os.path.abspath(args.output)}")


if __name__ == "__main__":
    main()
