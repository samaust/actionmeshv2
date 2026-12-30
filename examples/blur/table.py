"""The average and spread over the seeds of what measure.py found in the scenes, and how
much each video changes it from another one, seed by seed.

    python examples/blur/table.py SCENES/scenes.json NAME... [--than full]
"""

import argparse
import json

import numpy as np

KEYS = [
    f"{stage}_{what}"
    for stage in ("alone", "corrected")
    for what in ("body_cm", "arms_cm", "hand_R_middle_cm", "hand_L_middle_cm", "hand_R_shake_cm")
]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("scenes")
    parser.add_argument("names", nargs="+")
    parser.add_argument("--than")
    args = parser.parse_args()
    with open(args.scenes) as file:
        found = json.load(file)
    for name in args.names:
        rows = {k.rsplit("_", 1)[1]: v for k, v in found.items() if k.rsplit("_", 1)[0] == name}
        print(f"{name}, {len(rows)} seeds")
        for key in KEYS:
            values = np.array([row[key] for row in rows.values()])
            text = f"  {key:28s} {values.mean():6.2f} +- {values.std(ddof=1):.2f}"
            if args.than:
                pairs = [
                    row[key] - found[f"{args.than}_{seed}"][key]
                    for seed, row in rows.items()
                    if f"{args.than}_{seed}" in found
                ]
                better = sum(p < 0 for p in pairs)
                text += f"   {np.mean(pairs):+.2f} than {args.than}, better {better}/{len(pairs)}"
            print(text)


if __name__ == "__main__":
    main()
