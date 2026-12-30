"""What the videos of the rendered throw, and the scenes made from them, are worth against
the truth.

    python examples/blur/measure.py pictures THROW MASKS NAME...
    python examples/blur/measure.py scenes THROW SCENES NAME...

SCENES/NAME_SEED is the output of inference/scene_to_4d.py. Prints and writes JSON
(THROW/pictures.json, SCENES/scenes.json).
"""

import json
import os
import re
import sys

import cv2
import numpy as np
import torch
from actionmeshv2.representations.gaussians.gaussians import load_ply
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
    for name in names:
        for run in sorted(r for r in os.listdir(folder) if re.fullmatch(name + r"_\d+", r)):
            path = f"{folder}/{run}"
            if not os.path.exists(f"{path}/scene.json"):
                continue
            with open(f"{path}/scene.json") as file:
                scene = json.load(file)
            who = f"{path}/{scene['main']}/gaussians"
            count = len(os.listdir(who))
            first = load_ply(f"{who}/frame_000.ply")
            solid = (first.opacities[:, 0] > 0.5).numpy().nonzero()[0]
            solid = np.random.default_rng(0).permutation(solid)[:30000]
            rest = first.positions.numpy()[solid].astype(float)
            matrix = _to_world(np.array(scene["world_to_camera"]), truth, rest)
            here = rest @ matrix[:3, :3].T + matrix[:3, 3]
            gap, near = cKDTree(verts[0]).query(here)
            kept = gap < 0.03
            row = {"fit_cm": 100 * gap[kept].mean(), "asset_kept": kept.mean()}
            errors, moves = [], []
            for t in range(count):
                now = load_ply(f"{who}/frame_{t:03d}.ply").positions.numpy()[solid[kept]]
                now = now @ matrix[:3, :3].T + matrix[:3, 3]
                errors.append(np.linalg.norm(now - verts[t][near[kept]], axis=1))
                moves.append(now)
            errors, moves = np.array(errors) * 100, np.array(moves)
            true = verts[:, near[kept]]
            for part in ("body", "arms", "hand_R", "hand_L"):
                mine = parts[near[kept]] == part
                row[f"{part}_cm"] = errors[:, mine].mean()
                row[f"{part}_throw_cm"] = errors[release - 8 : release + 6, mine].mean()
                shake = np.diff(moves[:, mine].mean(1) - true[:, mine].mean(1), 2, axis=0)
                row[f"{part}_shake_cm"] = 100 * np.linalg.norm(shake, axis=1).mean()
            row["all_cm"] = errors.mean()
            ball = next(iter(scene["objects"].values()))
            place = np.array(ball["asset_to_scene"])
            asset = load_ply(f"{path}/{next(iter(scene['objects']))}/asset.ply")
            points = asset.positions[asset.opacities[:, 0] > 0.5].numpy()
            middle = (np.quantile(points, 0.002, 0) + np.quantile(points, 0.998, 0)) / 2
            at = (place[:, :3, :3] @ middle + place[:, :3, 3]) @ matrix[:3, :3].T
            off = 100 * np.linalg.norm(at + matrix[:3, 3] - truth["ball_center"], axis=1)
            row["ball_held_cm"] = off[: release + 1].mean()
            row["ball_free_cm"] = off[release + 1 :].mean()
            turns = place[:, :3, :3] / np.linalg.norm(place[:, :3, :1], axis=1)[..., None]
            turns = matrix[:3, :3] / np.linalg.norm(matrix[:3, 0]) @ turns
            told = Rotation.from_matrix(truth["ball_rotation"])
            offs = (Rotation.from_matrix(turns) * told[0].inv() * told[0]).as_matrix()
            fixed = offs[0].T @ told[0].as_matrix()  # the ball of the asset, to the true one
            offs = Rotation.from_matrix(offs @ fixed) * told.inv()
            degrees = np.degrees(offs.magnitude())
            row["ball_held_deg"] = degrees[: release + 1].mean()
            row["ball_free_deg"] = degrees[release + 1 :].mean()
            row["released"] = ball["last_frame_held"]
            rows[run] = {k: round(float(v), 3) for k, v in row.items()}
            print(run, rows[run], flush=True)
    with open(f"{folder}/scenes.json", "w") as file:
        json.dump(rows, file, indent=1)


if __name__ == "__main__":
    {"pictures": pictures, "scenes": scenes}[sys.argv[1]](*sys.argv[2:4], sys.argv[4:])
