"""What the videos of the rendered throw, and the scenes made from them, are worth against
the truth.

    python examples/blur/measure.py pictures THROW MASKS NAME...
    python examples/blur/measure.py scenes THROW SCENES NAME...

SCENES/NAME_SEED.npz are those of scenes.py. Prints and writes JSON
(THROW/pictures.json, SCENES/scenes.json).
"""

import json
import os
import re
import sys

import cv2
import numpy as np
import torch
from scipy.spatial import cKDTree
from scipy.spatial.transform import Rotation


def _read(path: str) -> np.ndarray:
    return cv2.cvtColor(cv2.imread(path), cv2.COLOR_BGR2RGB)


def pictures(root: str, masks: str, names: list[str]) -> None:
    import lpips

    far = lpips.LPIPS(net="alex", verbose=False).cuda()
    truth = [_read(f"{root}/videos/sharp/{t:03d}.png") for t in range(46)]
    full = [_read(f"{root}/videos/full/{t:03d}.png") for t in range(46)]
    alpha = {
        k: [cv2.imread(f"{root}/{k}/{t:03d}.png", -1)[..., 3] > 127 for t in range(46)]
        for k in ("person", "ball")
    }
    blurred, boxes = [], []
    for t in range(46):
        off = np.abs(truth[t].astype(int) - full[t]).max(2) > 10
        off = cv2.morphologyEx(off.astype(np.uint8), cv2.MORPH_OPEN, np.ones((3, 3)))
        blurred.append(cv2.dilate(off, np.ones((9, 9))) > 0)
        y, x = np.nonzero(alpha["person"][t] | alpha["ball"][t] | blurred[t])
        boxes.append((y.min(), y.max() + 1, x.min(), x.max() + 1))
    result = {}
    for name in names:
        rows, before = [], None
        for t in range(46):
            y0, y1, x0, x1 = boxes[t]
            mine = _read(f"{root}/videos/{name}/{t:03d}.png")
            off = (mine.astype(np.float32) - truth[t])[..., :]
            still = alpha["person"][t] & ~blurred[t]
            row = {
                "psnr_blurred": 10 * np.log10(255**2 / max((off[blurred[t]] ** 2).mean(), 1e-3)),
                "psnr_still": 10 * np.log10(255**2 / max((off[still] ** 2).mean(), 1e-3)),
            }
            pair = [
                torch.from_numpy(p[y0:y1, x0:x1].copy()).permute(2, 0, 1)[None].cuda() / 127.5 - 1
                for p in (mine, truth[t])
            ]
            with torch.no_grad():
                row["lpips"] = float(far(*pair))
            if before is not None:  # what changes in the error, where nothing moves
                row["flicker"] = float(np.abs(off - before)[still].mean())
            before = off
            for k, seen in alpha.items():
                path = f"{masks}/{name}/{k}/{t:03d}.png"
                if os.path.exists(path) and seen[t].any():
                    told = cv2.imread(path, 0) > 127
                    row[f"iou_{k}"] = float((told & seen[t]).sum() / (told | seen[t]).sum())
            rows.append(row)
        keys = sorted({k for row in rows for k in row})
        result[name] = {
            k: round(float(np.mean([row[k] for row in rows if k in row])), 4) for k in keys
        }
        print(name, result[name], flush=True)
    with open(f"{root}/pictures.json", "w") as file:
        json.dump(result, file, indent=1)


def _similarity(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """The (4, 4) similarity that takes the points a to b."""
    ma, mb = a.mean(0), b.mean(0)
    u, s, vt = np.linalg.svd((b - mb).T @ (a - ma) / len(a))
    d = np.diag([1, 1, np.sign(np.linalg.det(u @ vt))])
    turn = u @ d @ vt
    size = np.trace(np.diag(s) @ d) / ((a - ma) ** 2).sum(1).mean()
    out = np.eye(4)
    out[:3, :3], out[:3, 3] = size * turn, mb - size * turn @ ma
    return out


def _to_world(view: np.ndarray, truth, solid: np.ndarray) -> np.ndarray:
    """From the scene to the world: by the cameras, then by the shapes at the first frame."""
    verts = truth["verts"][0].astype(float)
    seen = solid @ view[:3, :3].T + view[:3, 3]
    there = verts @ truth["view"][:3, :3].T + truth["view"][:3, 3]
    size = np.median(there[:, 2]) / np.median(seen[:, 2])
    matrix = np.linalg.inv(truth["view"]) @ np.diag([size, size, size, 1]) @ view
    tree = cKDTree(verts)
    for step in range(60):
        now = solid @ matrix[:3, :3].T + matrix[:3, 3]
        gap, near = tree.query(now)
        kept = gap < np.quantile(gap, 0.9)
        matrix = _similarity(solid[kept], verts[near[kept]])
    return matrix


def scenes(root: str, folder: str, names: list[str]) -> None:
    truth = np.load(f"{root}/truth.npz")
    bones = [str(n) for n in truth["joint_names"]]
    verts, joints = truth["verts"].astype(float), truth["joints"]
    bone = np.array(cKDTree(joints[0]).query(verts[0])[1])
    label = np.array(["body"] * len(bones), dtype=object)
    for i, n in enumerate(bones):
        side = "R" if " R " in n else "L"
        if re.search(r" [LR] (Hand|Finger)", n):
            label[i] = f"hand_{side}"
        elif re.search(r" [LR] (Forearm|UpperArm|UpArm|Clavicle)", n):
            label[i] = "arms"
    parts = label[bone]
    release = int(truth["release"])
    rows = {}
    matrix = None
    for name in names:
        for file in sorted(os.listdir(folder)):
            if not re.fullmatch(name + r"_\d+\.npz", file):
                continue
            run, data = file[:-4], np.load(f"{folder}/{file}")
            rest = data["alone"][0].astype(float)
            if matrix is None and "view" not in data:
                raise ValueError("start with a scene that has a camera")
            if matrix is None:  # the same asset in all: placed once
                matrix = _to_world(data["view"], truth, rest)
                here = rest @ matrix[:3, :3].T + matrix[:3, 3]
                gap, near = cKDTree(verts[0]).query(here)
                kept = gap < 0.03
                print(f"asset {100 * gap[kept].mean():.2f} cm from the truth", kept.mean())
                true = verts[:, near[kept]]
            row = {}
            for stage in ("alone", "corrected"):
                if stage not in data:
                    continue
                moves = data[stage][:, kept] @ matrix[:3, :3].T + matrix[:3, 3]
                errors = 100 * np.linalg.norm(moves - true, axis=2)
                row[f"{stage}_all_cm"] = errors.mean()
                for part in ("body", "arms", "hand_R", "hand_L"):
                    mine = parts[near[kept]] == part
                    row[f"{stage}_{part}_cm"] = errors[:, mine].mean()
                    fast = errors[release - 8 : release + 6, mine]
                    row[f"{stage}_{part}_fast_cm"] = fast.mean()
                    off = moves[:, mine].mean(1) - true[:, mine].mean(1)
                    shake = np.linalg.norm(np.diff(off, 2, axis=0), axis=1)
                    row[f"{stage}_{part}_shake_cm"] = 100 * shake.mean()
            if "ball" not in data:
                rows[run] = {k: round(float(v), 3) for k, v in row.items()}
                print(run, rows[run], flush=True)
                continue
            place = data["ball"]
            at = place[:, :3, :3] @ data["middle"] + place[:, :3, 3]
            at = at @ matrix[:3, :3].T + matrix[:3, 3]
            off = 100 * np.linalg.norm(at - truth["ball_center"], axis=1)
            row["ball_held_cm"] = off[: release + 1].mean()
            row["ball_free_cm"] = off[release + 1 :].mean()
            turns = place[:, :3, :3] / np.linalg.norm(place[:, :3, :1], axis=1)[..., None]
            turns = matrix[:3, :3] / np.linalg.norm(matrix[:3, 0]) @ turns
            told = Rotation.from_matrix(truth["ball_rotation"])
            mine = Rotation.from_matrix(turns)
            # Turns since the first frame, as the axes of the asset are its own.
            offs = (mine * mine[0].inv()) * (told * told[0].inv()).inv()
            degrees = np.degrees(offs.magnitude())
            row["ball_held_deg"] = degrees[: release + 1].mean()
            row["ball_free_deg"] = degrees[release + 1 :].mean()
            row["released"] = int(data["released"]) if data["released"].ndim == 0 else -1
            rows[run] = {k: round(float(v), 3) for k, v in row.items()}
            print(run, rows[run], flush=True)
    with open(f"{folder}/scenes.json", "w") as file:
        json.dump(rows, file, indent=1)


if __name__ == "__main__":
    {"pictures": pictures, "scenes": scenes}[sys.argv[1]](*sys.argv[2:4], sys.argv[4:])
