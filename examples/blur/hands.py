"""Where hand trackers see the joints of the hands, in the videos of the rendered throw.

    python examples/blur/hands.py THROW OUTPUT.npz NAME...

RTMW looks at the whole person; MediaPipe at a square around each hand, placed by the truth
for all videos alike, so that only the picture makes a difference. Needs rtmlib,
onnxruntime and mediapipe.
"""

import sys

import cv2
import mediapipe
import numpy as np
from rtmlib import RTMPose

RTMW = (
    "https://download.openmmlab.com/mmpose/v1/projects/rtmw/onnx_sdk/"
    "rtmw-x_simcc-cocktail13_pt-ucoco_270e-384x288-0949e3a9_20230925.zip"
)
SIDE = 0.55  # of the squares around the hands, in meters
FINGERS = [f"Finger{k}{end}" for k in range(5) for end in ("", "1", "2")]
PLACES = [0] + [4 * k + j for k in range(5) for j in (1, 2, 3)]  # among 21 points


def main() -> None:
    root, output, *names = sys.argv[1:]
    truth = np.load(f"{root}/truth.npz")
    where = [str(n).replace("Bip01 ", "") for n in truth["joint_names"]]
    index = [[where.index(f"{s} {p}") for p in ("Hand", *FINGERS)] for s in "LR"]
    points = truth["joints"][:, np.array(index)]  # (T, 2, 16, 3)
    seen = points @ truth["view"][:3, :3].T + truth["view"][:3, 3]
    pixels = (seen @ truth["K"].T)[..., :2] / seen[..., 2:]
    scale = truth["K"][0, 0] / seen[..., 2].mean(-1)  # pixels in a meter
    body = truth["verts"] @ truth["view"][:3, :3].T + truth["view"][:3, 3]
    body = (body @ truth["K"].T)[..., :2] / body[..., 2:]
    boxes = np.concatenate([body.min(1) - 20, body.max(1) + 20], 1)
    whole = RTMPose(RTMW, model_input_size=(288, 384), device="cpu")
    close = mediapipe.solutions.hands.Hands(
        static_image_mode=True, max_num_hands=1, min_detection_confidence=0.3
    )
    found = {"truth": pixels, "scale": scale}
    for name in names:
        rtmw, sure = np.full((*pixels.shape,), np.nan), np.zeros(pixels.shape[:3])
        mp = np.full((*pixels.shape,), np.nan)
        for t in range(len(pixels)):
            frame = cv2.imread(f"{root}/videos/{name}/{t:03d}.png")
            keypoints, scores = whole(frame, bboxes=[boxes[t]])
            for s in range(2):
                at = 91 + 21 * s + np.array(PLACES)
                rtmw[t, s], sure[t, s] = keypoints[0, at], scores[0, at]
                side = SIDE * scale[t, s]
                x, y = pixels[t, s].mean(0) - side / 2
                zoom = 640 / side
                matrix = np.array([[zoom, 0, -x * zoom], [0, zoom, -y * zoom]])
                crop = cv2.warpAffine(
                    frame, matrix, (640, 640), flags=cv2.INTER_CUBIC, borderMode=1
                )
                hands = close.process(cv2.cvtColor(crop, cv2.COLOR_BGR2RGB))
                if hands.multi_hand_landmarks:
                    marks = hands.multi_hand_landmarks[0].landmark
                    marks = np.array([[m.x, m.y] for m in marks])[PLACES]
                    mp[t, s] = marks * side + [x, y]
        found |= {f"{name}/rtmw": rtmw, f"{name}/sure": sure, f"{name}/mediapipe": mp}
        off = np.linalg.norm(rtmw - pixels, axis=-1) / scale[..., None] * 100
        print(name, "rtmw cm L R", off.mean((0, 2)).round(2), flush=True)
    np.savez(output, **found)


if __name__ == "__main__":
    main()
