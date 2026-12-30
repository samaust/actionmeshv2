"""How well animations follow the fingers of a video.

    python examples/fingers/compare.py --reference reference.npz \
        --frames data/custom/guitar/frames --model hand_landmarker.task \
        --run "ActionMeshV2 224" output/guitar_224/tracks \
        --run "ActionMeshV2 448" output/guitar_448/tracks \
        --run Lift4D output/guitar_node_delta/tracks --output output/fingers

Each run is a folder of ``tracks.py``, or of ``--export_tracks`` of Lift4D. Two tests, against
the joints of ``reference.py``:

- tracks: the Gaussians in front at a joint, in the first frame that shows it, are followed.
  How far are they from the joint in the other frames?
- renders: does the hand detector find the joints at the same place in the render?

Distances are in percent of the palm (wrist to middle knuckle), once the palm is laid on the
one of the video (shift and turn), so that they tell about the fingers alone and not about
the camera or the arm; ``whole`` is without it. Joints that the video shows and joints hidden
behind another finger are apart, and so are those that move by more than a sixth of the palm.
``still fingers`` is a hand that follows the palm of the video with its fingers frozen: an
animation has to be better than that to follow the fingers at all.
"""

import argparse
import json
import os

import cv2
import imageio.v2 as imageio
import numpy as np

KNUCKLES = [0, 5, 9, 13, 17]
FINGER_JOINTS = [j for j in range(1, 21) if j not in KNUCKLES]
CHAINS = [[1, 2, 3, 4], [5, 6, 7, 8], [9, 10, 11, 12], [13, 14, 15, 16], [17, 18, 19, 20]]
COLORS = [(255, 60, 60), (255, 170, 0), (60, 220, 60), (0, 160, 255), (220, 60, 255)]
MOVES = 1 / 6  # of the palm
SURE = 0.06  # of the palm: how much the looks may differ in the frame where a joint starts
CELL = 400  # pixels of a picture of the film


def palm_length(joints: np.ndarray) -> float:
    """Median length of the palm over (T, 21, 2 or 3) joints, in pixels."""
    return float(np.nanmedian(np.linalg.norm(joints[:, 9, :2] - joints[:, 0, :2], axis=1)))


def laid_on(points: np.ndarray, target: np.ndarray, which: list[int]) -> np.ndarray:
    """(21, 2) points shifted and turned to lay those of ``which`` on the target."""
    use = [j for j in which if np.isfinite(points[j]).all() and np.isfinite(target[j]).all()]
    if len(use) < 2:
        return np.full_like(points, np.nan)
    a = points[use] @ [1, 1j]
    b = target[use] @ [1, 1j]
    turn = np.vdot(a - a.mean(), b - b.mean())
    turn /= max(abs(turn), 1e-9)
    moved = (points @ [1, 1j] - a.mean()) * turn + b.mean()
    return np.stack([moved.real, moved.imag], axis=-1)


def first_seen(reference: np.ndarray, spread: np.ndarray, hidden: np.ndarray) -> np.ndarray:
    """(21,) first frame that shows each joint surely, -1 if none does."""
    sure = np.isfinite(reference[..., 0]) & ~hidden & (spread < SURE * palm_length(reference))
    return np.where(sure.any(0), sure.argmax(0), -1)


def follow(run: dict, reference: np.ndarray, starts: np.ndarray) -> np.ndarray:
    """(T, 21, 2) joints carried by the Gaussians in front of them in their first frame."""
    pixels, depths = run["pixels"], run["depths"]
    palm = palm_length(reference)
    solid = run["opacities"] > 0.3
    carried = np.full((len(pixels), 21, 2), np.nan)
    for j, start in enumerate(starts):
        if start < 0:
            continue
        joint = reference[start, j, :2]
        gap = np.linalg.norm(pixels[start] - joint, axis=1)
        for radius in palm * np.array([0.05, 0.1, 0.2]):
            near = np.flatnonzero(solid & (gap < radius) & (depths[start] > 0))
            if len(near) >= 5:
                break
        else:
            continue  # the asset has nothing there
        depth = depths[start, near]
        front = np.sort(depth)[: max(3, len(near) // 20)].mean()
        # What lies on the surface: no deeper than a third of a finger.
        near = near[depth < front + 0.06 * palm * front / run["focal"]]
        carried[:, j] = joint + np.median(pixels[:, near] - pixels[start, near], axis=1)
    return carried


def still_fingers(reference: np.ndarray, starts: np.ndarray) -> np.ndarray:
    """(T, 21, 2) the joints of the first frames, carried by the palm of the video."""
    still = np.full((len(reference), 21, 2), np.nan)
    for t in range(len(reference)):
        for j, start in enumerate(starts):
            if start >= 0:
                moved = laid_on(reference[start, :, :2], reference[t, :, :2], KNUCKLES)
                still[t, j] = moved[j]
    return still


def detected(run: dict, detector: object, reference: np.ndarray) -> np.ndarray:
    """(T, 21, 2) joints that the hand detector finds in the renders."""
    from reference import FEWEST, look

    found = np.full((len(reference), 21, 2), np.nan)
    for t, joints in enumerate(reference[..., :2]):
        if not np.isfinite(joints).all():
            continue
        low, high = joints.min(0), joints.max(0)
        side = 2.0 * (high - low).max()
        image = cv2.cvtColor(run["renders"][t], cv2.COLOR_RGB2BGR)
        looks = look(detector, image, (low + high) / 2, side)
        looks = looks[np.isfinite(looks[:, 0, 0])]
        if len(looks) >= FEWEST:
            found[t] = np.median(looks, axis=0)[:, :2]
    return found


def errors(
    joints: np.ndarray, reference: np.ndarray, still: np.ndarray, hidden: np.ndarray, starts: np.ndarray
) -> dict[str, float | int | None]:
    """The distances of (T, 21, 2) joints, in percent of the palm: medians."""
    palm = palm_length(reference)
    laid = np.stack([laid_on(p, r[:, :2], KNUCKLES) for p, r in zip(joints, reference)])
    off = np.linalg.norm(laid - reference[..., :2], axis=-1) / palm * 100
    whole = np.linalg.norm(joints - reference[..., :2], axis=-1) / palm * 100
    times = np.arange(len(reference))[:, None]
    judged = np.zeros(off.shape, bool)
    judged[:, FINGER_JOINTS] = True
    judged &= (starts >= 0) & (times != starts) & np.isfinite(reference[..., 0])
    moves = np.linalg.norm(still - reference[..., :2], axis=-1) > MOVES * palm

    def middle(values: np.ndarray, which: np.ndarray) -> float | None:
        values = values[which & judged & np.isfinite(values)]
        return round(float(np.median(values)), 1) if len(values) else None

    got = judged & np.isfinite(off)
    close = off[got & moves] < 100 * MOVES
    return {
        "seen": middle(off, ~hidden),
        "hidden": middle(off, hidden),
        "moving_seen": middle(off, moves & ~hidden),
        "moving_hidden": middle(off, moves & hidden),
        "moving_followed": round(100 * float(close.mean()), 1) if len(close) else None,
        "whole": middle(whole, judged),
        "found": round(100 * float(got.sum() / max(judged.sum(), 1)), 1),
        "count_seen": int((judged & ~hidden).sum()),
        "count_hidden": int((judged & hidden).sum()),
        "count_moving": int((judged & moves).sum()),
    }


def draw(image: np.ndarray, joints: np.ndarray, box: np.ndarray, hidden: np.ndarray) -> np.ndarray:
    """A square (x, y, side) of a picture, with the fingers drawn on it."""
    zoom = CELL / box[2]
    matrix = np.array([[zoom, 0, -zoom * box[0]], [0, zoom, -zoom * box[1]]])
    cell = cv2.warpAffine(image, matrix, (CELL, CELL), flags=cv2.INTER_AREA, borderValue=(255,) * 3)
    spots = (joints - box[:2]) * zoom
    for chain, color in zip(CHAINS, COLORS):
        for a, b in zip(chain, chain[1:]):
            if np.isfinite(spots[[a, b]]).all():
                ends = [tuple(int(v) for v in spots[k]) for k in (a, b)]
                cv2.line(cell, *ends, color, 2, cv2.LINE_AA)
        for j in chain:
            if np.isfinite(spots[j]).all():
                spot = tuple(int(v) for v in spots[j])
                cv2.circle(cell, spot, 5, color, 1 if hidden[j] else -1, cv2.LINE_AA)
    return cell


def titled(cell: np.ndarray, title: str) -> np.ndarray:
    band = np.full((34, cell.shape[1], 3), 255, np.uint8)
    cv2.putText(band, title, (8, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.62, (20, 20, 20), 1, cv2.LINE_AA)
    return np.vstack([band, cell])


def film(path: str, frames: list, runs: dict, tracks: dict, data: dict, fps: float) -> None:
    """Per hand: the video and the renders, and under them the joints on the video."""
    nothing = np.full((21, 2), np.nan)
    with imageio.get_writer(path, fps=fps, quality=9, macro_block_size=2) as writer:
        for t, frame in enumerate(frames):
            rows = []
            for h, name in enumerate(data["names"]):
                joints, hidden = data["joints"][:, h, :, :2], data["hidden"][:, h]
                if not np.isfinite(joints[t]).all():
                    continue
                near = joints[max(0, t - 3) : t + 4]
                middle = np.nanmean((near.min(1) + near.max(1)) / 2, axis=0)
                side = 1.35 * np.nanmax(joints.max(1) - joints.min(1))
                box = np.array([*(middle - side / 2), side])
                shown = [titled(draw(frame, nothing, box, hidden[t]), f"Video, {name} hand")]
                drawn = [titled(draw(frame, joints[t], box, hidden[t]), "Reference")]
                for run, content in runs.items():
                    cell = draw(content["renders"][t], nothing, box, hidden[t])
                    shown.append(titled(cell, run))
                    cell = draw(frame, tracks[run][h][t], box, hidden[t])
                    drawn.append(titled(cell, f"{run}: tracks"))
                rows += [np.hstack(shown), np.hstack(drawn)]
            if rows:
                writer.append_data(np.vstack(rows))


def main() -> None:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--reference", required=True, help="Of reference.py")
    parser.add_argument("--frames", required=True, help="Folder of the frames of the video")
    parser.add_argument("--run", nargs=2, action="append", required=True, metavar=("NAME", "FOLDER"))
    parser.add_argument("--model", help="hand_landmarker.task, for the test on the renders")
    parser.add_argument("--output", required=True)
    parser.add_argument("--fps", type=float, default=8, help="Of the film (default: slow motion)")
    args = parser.parse_args()

    data = dict(np.load(args.reference))
    names = sorted(os.listdir(args.frames))[: len(data["joints"])]
    frames = [imageio.imread(os.path.join(args.frames, name))[..., :3] for name in names]
    runs = {}
    for name, folder in args.run:
        run = dict(np.load(os.path.join(folder, "tracks.npz")))
        if len(run["pixels"]) != len(frames) or (run["height"], run["width"]) != frames[0].shape[:2]:
            raise ValueError(f"{folder} is not about the same frames")
        run["renders"] = [
            imageio.imread(os.path.join(folder, f"frame_{t:06d}.png"))[..., :3] for t in run["frames"]
        ]
        runs[name] = run
    detector = None
    if args.model:
        from mediapipe.tasks.python import BaseOptions, vision

        options = vision.HandLandmarkerOptions(
            base_options=BaseOptions(model_asset_path=args.model),
            num_hands=2,
            min_hand_detection_confidence=0.2,
            min_hand_presence_confidence=0.2,
        )
        detector = vision.HandLandmarker.create_from_options(options)

    results: dict[str, dict] = {}
    tracks: dict[str, list] = {name: [] for name in runs}
    for h, hand in enumerate(data["names"]):
        reference, hidden = data["joints"][:, h], data["hidden"][:, h]
        starts = first_seen(reference, data["spread"][:, h], hidden)
        still = still_fingers(reference, starts)
        table = {"still fingers": errors(still, reference, still, hidden, starts)}
        for name, run in runs.items():
            tracks[name].append(follow(run, reference, starts))
            table[name] = errors(tracks[name][-1], reference, still, hidden, starts)
            if detector:
                found = detected(run, detector, reference)
                table[f"{name}, renders"] = errors(found, reference, still, hidden, starts)
        results[str(hand)] = table
        print(f"\n{hand} hand, palm of {palm_length(reference):.0f} pixels; % of the palm")
        columns = ["seen", "hidden", "moving_seen", "moving_hidden", "moving_followed", "whole", "found"]
        print(f"{'':34}" + "".join(f"{c:>16}" for c in columns))
        for name, row in table.items():
            values = ["-" if row[c] is None else row[c] for c in columns]
            print(f"{name:34}" + "".join(f"{v:>16}" for v in values))
    os.makedirs(args.output, exist_ok=True)
    with open(os.path.join(args.output, "results.json"), "w") as file:
        json.dump(results, file, indent=2)
    if detector:
        detector.close()
    film(os.path.join(args.output, "fingers.mp4"), frames, runs, tracks, data, args.fps)


if __name__ == "__main__":
    main()
