"""What SAM 3D Body sees in the videos of the rendered throw, against the truth, or in a real
video.

    python examples/blur/body.py throw THROW OUTPUT --names sharp full... --sam FOLDER WEIGHTS
    python examples/blur/body.py real FOLDER OUTPUT --names clip clip_raw... --sam FOLDER WEIGHTS

Writes OUTPUT/NAME.npz, the file that --body of inference/scene_to_4d.py takes, and
OUTPUT/body.json: how often it is sure of a hand (it looked at it closely, and its checks
agree), and how far its joints are from the true ones. All videos have the same boxes, of the
truth or of the masks of the first one, and are enlarged to 3840 pixels, as the README of this
repository tells. FOLDER is a clone of SAM 3D Body, WEIGHTS a folder of its weights.
"""

import argparse
import contextlib
import io
import json
import os
import sys

import cv2
import numpy as np
import torch

LARGE = 3840
SIDES = "LR"
BODY = {5: "L UpperArm", 6: "R UpperArm", 7: "L Forearm", 8: "R Forearm", 9: "L Thigh"}
BODY |= {10: "R Thigh", 11: "L Calf", 12: "R Calf", 13: "L Foot", 14: "R Foot"}
WRISTS = {"L": 62, "R": 41}
FIRST = {"L": 42, "R": 21}  # points of the thumb, from its tip; then the other fingers


def load(folder: str, weights: str):
    """The estimator, which keeps what it checked of the hands in ``model.sure``."""
    sys.path.insert(0, folder)
    import sam_3d_body.models.meta_arch.sam3d_body as code

    # Its checks are not returned: this has the function put them aside.
    with open(code.__file__) as file:
        text = file.read()
    marker = "        # Keypoint prompting with the body decoder.\n"
    if text.count(marker) != 1:
        raise RuntimeError("another version of SAM 3D Body: where are its checks?")
    text = text.replace(marker, "        self.sure = hand_valid_mask.clone()\n" + marker)
    exec(compile(text, code.__file__, "exec"), code.__dict__)
    from sam_3d_body import build_models, SAM3DBodyEstimator

    build_models.SAM3DBody = code.SAM3DBody
    model, config = build_models.load_sam_3d_body(
        f"{weights}/model.ckpt", mhr_path=f"{weights}/assets/mhr_model.pt"
    )
    return SAM3DBodyEstimator(model, config)


def rig(weights: str) -> dict[str, np.ndarray]:
    """The bone of each point of the skin, the bones they hang on, and what is an arm."""
    model = torch.jit.load(f"{weights}/assets/mhr_model.pt", map_location="cpu")
    skin = model.character_torch.linear_blend_skinning
    names = list(model.character_torch.skeleton.joint_names)
    points = skin.vert_indices_flattened.numpy()
    full = np.zeros((points.max() + 1, len(names)), np.float32)
    np.add.at(full, (points, skin.skin_indices_flattened.numpy()), skin.skin_weights_flattened.numpy())
    parts = ("uparm", "lowarm", "wrist", "pinky", "ring", "middle", "index", "thumb")
    arm = np.array([any(p in n for p in parts) for n in names])
    left = np.array([n.startswith("l_") for n in names])
    hand = arm & np.array(["arm" not in n for n in names])
    return {
        "bones": full.argmax(1),
        "parents": model.character_torch.skeleton.joint_parents.numpy(),
        "arms": full[:, arm].sum(1),
        "left_hand": hand & left,
        "right_hand": hand & ~left,
    }


def aligned(a: np.ndarray, b: np.ndarray) -> float:
    """Mean distance of points once a is laid on b by a similarity."""
    a, b = a - a.mean(0), b - b.mean(0)
    u, s, vt = np.linalg.svd(b.T @ a)
    d = np.diag([1, 1, np.sign(np.linalg.det(u @ vt))])
    size = np.trace(np.diag(s) @ d) / (a**2).sum()
    return float(np.linalg.norm(size * a @ (u @ d @ vt).T - b, axis=1).mean())


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("kind", choices=("throw", "real"))
    parser.add_argument("folder")
    parser.add_argument("output")
    parser.add_argument("--names", nargs="+", required=True)
    parser.add_argument("--sam", nargs=2, required=True)
    args = parser.parse_args()
    os.makedirs(args.output, exist_ok=True)
    estimator, bones = load(*args.sam), rig(args.sam[1])
    root, result = args.folder, {}
    files = sorted(os.listdir(f"{root}/videos/{args.names[0]}"))
    size = cv2.imread(f"{root}/videos/{args.names[0]}/{files[0]}").shape[1]
    zoom = LARGE / size
    camera = None
    if args.kind == "throw":
        truth = np.load(f"{root}/truth.npz")
        turn, move = truth["view"][:3, :3], truth["view"][:3, 3]
        joints = truth["joints"] @ turn.T + move
        where = [str(n).replace("Bip01 ", "") for n in truth["joint_names"]]
        skin = truth["verts"] @ turn.T + move
        pixels = (skin @ truth["K"].T)[..., :2] / skin[..., 2:]
        boxes = [np.concatenate([pixels.min(1) - 15, pixels.max(1) + 15], 1)]
        camera = torch.tensor(np.diag([zoom, zoom, 1]) @ truth["K"])[None].float()
    else:
        boxes = []
        for person in sorted(os.listdir(f"{root}/masks/{args.names[0]}")):
            found = []
            for file in files:
                mask = cv2.imread(f"{root}/masks/{args.names[0]}/{person}/{file}", 0)
                y, x = np.nonzero(mask > 127)
                found.append([x.min() - 15, y.min() - 15, x.max() + 15, y.max() + 15])
            boxes.append(np.array(found, float))
    boxes = np.stack(boxes, 1)  # (T, people, 4)
    for name in args.names:
        rows, kept = [], []
        for t, file in enumerate(files):
            frame = cv2.cvtColor(cv2.imread(f"{root}/videos/{name}/{file}"), cv2.COLOR_BGR2RGB)
            frame = cv2.resize(frame, None, fx=zoom, fy=zoom, interpolation=cv2.INTER_CUBIC)
            with contextlib.redirect_stdout(io.StringIO()):
                people = estimator.process_one_image(
                    frame, bboxes=boxes[t] * zoom, cam_int=camera
                )
            sure = estimator.model.sure.cpu().numpy()  # (people, left then right)
            for p, person in enumerate(people):
                points = person["pred_keypoints_3d"]
                shown = person["pred_keypoints_2d"] / zoom
                row = {"sure": sure[p], "wrists": [shown[WRISTS[s]] for s in SIDES]}
                if args.kind == "throw":
                    row |= errors(points, shown, joints[t], where, truth["K"])
                rows.append(row)
            kept.append((people[0], sure[0]))
        side = np.array([row["sure"] for row in rows])
        told = {"sure": side.mean(0).round(3).tolist()}
        wrists = np.array([row["wrists"] for row in rows])
        wrists = wrists.reshape(len(files), -1, 2)
        shake = np.linalg.norm(np.diff(wrists, 2, axis=0), axis=-1)
        told["shake_pixels"] = round(float(np.median(shake)), 2)
        for key in [k for k in rows[0] if k not in ("sure", "wrists")]:
            told[key] = np.array([row[key] for row in rows]).mean(0).round(2).tolist()
            told[f"{key}_fast"] = (
                np.array([row[key] for row in rows])[24:40].mean(0).round(2).tolist()
            )
        result[name] = told
        print(name, told, flush=True)
        hands = np.ones((len(files), len(bones["parents"])), bool)
        both = np.array([s for _, s in kept])
        hands[:, bones["left_hand"]] = both[:, :1]
        hands[:, bones["right_hand"]] = both[:, 1:]
        height = frame.shape[0] / zoom
        np.savez(
            f"{args.output}/{name}.npz",
            vertices=np.array([p["pred_vertices"] + p["pred_cam_t"] for p, _ in kept]),
            faces=estimator.faces,
            arms=bones["arms"],
            focals=np.array([float(p["focal_length"]) / zoom for p, _ in kept]),
            center=np.array([size / 2, height / 2]),
            bones=bones["bones"],
            parents=bones["parents"],
            sure=hands,
            rows=np.array(rows, dtype=object) if args.kind == "throw" else 0,
        )
    with open(f"{args.output}/body.json", "w") as file:
        json.dump(result, file, indent=1)


def errors(
    points: np.ndarray, shown: np.ndarray, joints: np.ndarray, where: list[str], lens
) -> dict:
    """How far the joints are from the true ones, in centimeters, left then right.

    ``picture``: those of the hand, in the picture. ``pose``: from the wrist, how the hand
    turns included. ``shape``: the fingers alone. ``arm``: the wrist from the shoulder.
    """
    out = {"picture": [], "pose": [], "shape": [], "arm": []}
    for s in SIDES:
        fingers = [f"{s} Finger{k}{end}" for k in range(5) for end in ("", "1", "2")]
        true = joints[[where.index(n) for n in [f"{s} Hand", *fingers]]]
        index = [WRISTS[s]] + [FIRST[s] + 4 * k + j for k in range(5) for j in (3, 2, 1)]
        mine = points[index]
        pixels = (true @ lens.T)[:, :2] / true[:, 2:]
        scale = lens[0, 0] / true[:, 2].mean() / 100
        out["picture"].append(np.linalg.norm(shown[index] - pixels, axis=1).mean() / scale)
        apart = (mine[1:] - mine[0]) - (true[1:] - true[0])
        out["pose"].append(100 * np.linalg.norm(apart, axis=1).mean())
        out["shape"].append(100 * aligned(mine, true))
        shoulder = {"L": 5, "R": 6}[s]
        reach = points[WRISTS[s]] - points[shoulder]
        true_reach = true[0] - joints[where.index(f"{s} UpperArm")]
        out["arm"].append(100 * np.linalg.norm(reach - true_reach))
    mine = points[list(BODY)]
    true = joints[[where.index(n) for n in BODY.values()]]
    out["body"] = 100 * np.linalg.norm(
        (mine - mine.mean(0)) - (true - true.mean(0)), axis=1
    ).mean()
    return out


if __name__ == "__main__":
    main()
