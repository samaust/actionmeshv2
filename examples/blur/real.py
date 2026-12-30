"""How well hand trackers see the hands of a real video, and of its restored copies.

    python examples/blur/real.py FOLDER OUTPUT.json FIRST OTHER...

There is no truth here. RTMW tells how sure it is of the points of each hand, and MediaPipe
whether it finds a hand, in squares placed around those that RTMW sees in FIRST, the same
for all. Hands that shake more than in FIRST were redrawn from frame to frame.
FOLDER/masks/FIRST has a folder of masks for each person.
"""

import json
import os
import sys

import cv2
import mediapipe
import numpy as np
from hands import RTMW
from rtmlib import RTMPose


def main() -> None:
    root, output, *names = sys.argv[1:]
    whole = RTMPose(RTMW, model_input_size=(288, 384), device="cpu")
    close = mediapipe.solutions.hands.Hands(
        static_image_mode=True, max_num_hands=2, min_detection_confidence=0.3
    )
    people = sorted(os.listdir(f"{root}/masks/{names[0]}"))
    files = sorted(os.listdir(f"{root}/videos/{names[0]}"))
    squares, result = {}, {}
    for name in names:
        points = np.zeros((len(files), len(people), 2, 21, 2))
        scores = np.zeros(points.shape[:4])
        found = np.zeros((len(files), len(people), 2, 2))
        for t, file in enumerate(files):
            frame = cv2.imread(f"{root}/videos/{name}/{file}")
            for p, person in enumerate(people):
                mask = cv2.imread(f"{root}/masks/{names[0]}/{person}/{file}", 0) > 127
                y, x = np.nonzero(mask)
                box = [x.min() - 20, y.min() - 20, x.max() + 20, y.max() + 20]
                keypoints, sure = whole(frame, bboxes=[box])
                for s in range(2):
                    at = slice(91 + 21 * s, 112 + 21 * s)
                    points[t, p, s], scores[t, p, s] = keypoints[0, at], sure[0, at]
                    if name == names[0]:
                        side = 0.4 * (y.max() - y.min())
                        middle = keypoints[0, at].mean(0)
                        squares[t, p, s] = (*(middle - side / 2), side)
                    x0, y0, side = squares[t, p, s]
                    zoom = 640 / side
                    matrix = np.array([[zoom, 0, -x0 * zoom], [0, zoom, -y0 * zoom]])
                    crop = cv2.warpAffine(
                        frame, matrix, (640, 640), flags=cv2.INTER_CUBIC, borderMode=1
                    )
                    hands = close.process(cv2.cvtColor(crop, cv2.COLOR_BGR2RGB))
                    if hands.multi_handedness:
                        best = max(h.classification[0].score for h in hands.multi_handedness)
                        found[t, p, s] = 1, best
        shake = np.linalg.norm(np.diff(points.mean(3), 2, axis=0), axis=-1)
        result[name] = {
            "rtmw_score": round(float(scores.mean()), 4),
            "rtmw_sure": round(float((scores.mean(-1) > 0.5).mean()), 4),
            "mediapipe_found": round(float(found[..., 0].mean()), 4),
            "shake_pixels": round(float(np.median(shake)), 3),
            "score_by_hand": scores.mean((0, 3)).round(3).tolist(),
            "found_by_hand": found[..., 0].mean(0).round(3).tolist(),
        }
        print(name, result[name], flush=True)
    with open(output, "w") as file:
        json.dump(result, file, indent=1)


if __name__ == "__main__":
    main()
