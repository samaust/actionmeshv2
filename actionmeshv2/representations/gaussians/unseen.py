"""The hands that an asset does not have, as something hid them in its picture.

When two people hold hands, one hand is often inside the other all along: no picture shows it,
and the arm of the asset ends at the wrist. The model of the body still tells where the hand
is. It is not drawn, but leads the end of the arm to the hand that it holds.
"""

from dataclasses import dataclass, replace

import numpy as np
from actionmeshv2.representations.gaussians.bodies import (
    Arm,
    BodyMotion,
    _in_scene,
    _neighbors,
    limbs_of,
)
from actionmeshv2.representations.gaussians.cameras import Cameras
from actionmeshv2.representations.gaussians.gaussians import Gaussians
from actionmeshv2.representations.gaussians.hands import _joints, all_over, find_hands

STUMP = 0.05  # how near the wrist the end of an arm is, in heights of a person
FEWEST = 20  # Gaussians there
SKINNED = 1500  # points of the skin of the hand


@dataclass
class UnseenHand:
    """A hand that only the model of the body tells.

    Attributes:
        points, normals: (T, N, 3) all over its skin, seen from the camera of each picture but
            for its size, and the way out of it.
        wrists: (T, 3) the same for the wrist.
        stump: (M,) the Gaussians at the end of the arm.
    """

    points: np.ndarray
    normals: np.ndarray
    wrists: np.ndarray
    stump: np.ndarray

    def at(
        self, t: int, points: np.ndarray, cameras: Cameras
    ) -> tuple[np.ndarray, np.ndarray]:
        """(N, 3) and (N, 3) its skin and the way out at a frame, as far from the camera as
        the end of the arm, from the (G, 3) Gaussians of the person."""
        eye, axes = cameras.eyes[t], cameras.axes[t]
        far = np.linalg.norm(points[self.stump].mean(axis=0) - eye)
        size = far / np.linalg.norm(self.wrists[t])
        return size * self.points[t] @ axes + eye, self.normals[t] @ axes


def find_unseen(
    frames: list[Gaussians],
    arms: list[Arm],
    body: BodyMotion,
    cameras: Cameras,
    asset_frame: int,
) -> tuple[list[Arm], dict[int, UnseenHand]]:
    """The arms, those without a hand ending at the wrist, and the hands of these."""
    if body.bones is None or body.parents is None:
        return arms, {}
    lacking = [k for k, arm in enumerate(arms) if not arm.hand.any()]
    links = _neighbors(body.faces, body.vertices.shape[1])
    limbs = limbs_of(body, links)
    if not lacking or len(limbs) != len(arms):
        return arms, {}
    hands = find_hands(body.bones, body.parents, body.arms, links)
    skin = np.einsum(
        "tvi,tji->tvj", _in_scene(body, cameras) - cameras.eyes[:, None], cameras.axes
    )

    # What is next to the wrist, in the picture that shows the asset.
    places = frames[asset_frame].positions.double().cpu().numpy()
    solid = (frames[asset_frame].opacities > 0.5).cpu().numpy()
    height = np.ptp(np.quantile(places[solid, 1], [0.002, 0.998]))
    at = np.full(len(places), asset_frame)
    pixels, depths = cameras.project(places, at)
    size = cameras.intrinsics[0, 0] * height / np.median(depths)
    out, found = list(arms), {}
    for k in lacking:
        own = [h for h in hands if h.weights[limbs[k]].sum() > h.weights.sum() / 2]
        if not own:
            continue
        wrists = np.stack([_joints(x, own[0])[0] for x in skin])
        spot = wrists[[asset_frame]] @ cameras.axes[asset_frame]
        spot, _ = cameras.project(spot + cameras.eyes[asset_frame], at[:1])
        index = arms[k].index
        end = np.linalg.norm(pixels[index] - spot, axis=1) < STUMP * size
        end &= solid[index]
        if end.sum() < FEWEST:
            continue
        out[k] = replace(arms[k], hand=end)
        points, normals = [], []
        for x in skin:
            place, _, way = all_over(x, body.faces, own[0], SKINNED, skin[0])
            points.append(place)
            normals.append(way)
        found[k] = UnseenHand(np.array(points), np.array(normals), wrists, index[end])
    return out, found
