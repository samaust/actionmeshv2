"""Animates several assets from one video: a main one, and rigid objects that it holds,
throws, or that move beside it.

ActionMeshV2 moves one asset. Here it moves the main one alone, the others masked out of
its frames. If a model of the body tells where its arms are, they go there (``bodies``),
then this motion is corrected with the video (``following``). Each object is then put into
the scene by its picture in the first frame (``matching``), and followed through the video
(``tracking``); last, these arms reach a ball that they hold. Everything is in the frame of
the main asset: Y-up, seen from the front (+Z) in the frame of the video that shows its
pose. The camera may move, if another tool tells how (``cameras``).

A second person, who moves too, is animated alone the same way, then put beside the first,
and their hands taken to each other where they touch (``partners``).
"""

import json
import logging
import os
from dataclasses import dataclass, field, replace

import numpy as np
import torch
from actionmeshv2.nodes import select_nodes
from actionmeshv2.pipeline import ActionMeshV2
from actionmeshv2.representations.gaussians.bodies import (
    Arm,
    BodyMotion,
    follow_arms,
    grasp,
    hand_places,
    in_one_piece,
    posed_surely,
    reach,
    welded,
)
from actionmeshv2.representations.gaussians.cameras import (
    CameraMotion,
    Cameras,
    moving,
)
from actionmeshv2.representations.gaussians.following import follow_video
from actionmeshv2.representations.gaussians.gaussians import (
    Gaussians,
    load_ply,
    save_ply,
)
from actionmeshv2.representations.gaussians.matching import match_camera, match_object
from actionmeshv2.representations.gaussians.painted import paint_hands
from actionmeshv2.representations.gaussians.partners import (
    Contact,
    join_hands,
    meet,
    Person,
    place_partner,
    without_drift,
)
from actionmeshv2.representations.gaussians.representation import GaussiansAnimation
from actionmeshv2.representations.gaussians.tilt import set_level, tilt_of
from actionmeshv2.representations.gaussians.tracking import (
    hit_by,
    is_ball,
    stick_of,
    Track,
    track_object,
    track_stick,
)
from actionmeshv2.video import on_white, preprocess_frames
from PIL import Image
from scipy.spatial.transform import Rotation

logger: logging.Logger = logging.getLogger("actionmeshv2")

MIN_MATCH = 0.8  # overlap of the outlines below which a match is doubtful


@dataclass
class SceneObject:
    """A rigid object of a scene.

    Attributes:
        name: Of its files.
        gaussians: The object, in a frame of its own: any orientation, place and size.
        masks: (T,) (H, W) booleans, where the video shows it.
        size: Its longest dimension, in units of the main asset, when known: needed if
            it touches nothing in the first frame.
    """

    name: str
    gaussians: Gaussians
    masks: list[np.ndarray]
    size: float | None = None


@dataclass
class Partner:
    """A second person of a scene.

    Attributes:
        asset: PLY file, posed as frame ``asset_frame``, Y-up, of any size.
        masks: (T,) (H, W) booleans, where the video shows this person.
        body: What a model of the human body sees of this person. Hands only join if both
            people have one.
        asset_frame: See ``animate_scene``; it may be another one than for the first.
        touch: Whether hands that meet in the pictures touch. If not, they only pass in
            front of each other.
    """

    asset: str
    masks: list[np.ndarray]
    body: BodyMotion | None = None
    asset_frame: int = 0
    touch: bool = True


@dataclass
class Scene:
    """Result of ``animate_scene``.

    Attributes:
        name: Of the main asset.
        main: Its animation.
        objects: The rigid objects.
        tracks: The motion of each.
        cameras: The camera of the video, at every frame.
        size: Width and height of its pictures.
        asset_frame: The frame that shows the main asset in its own pose.
        partner: The animation of a second person, if any.
        partner_name: Of the files.
        contacts: When hands of the two touch.
    """

    name: str
    main: GaussiansAnimation
    objects: list[SceneObject]
    tracks: list[Track]
    cameras: Cameras
    size: tuple[int, int]
    asset_frame: int = 0
    partner: GaussiansAnimation | None = None
    partner_name: str = ""
    contacts: list[Contact] = field(default_factory=list)

    def frame(self, t: int) -> Gaussians:
        """All the Gaussians of a frame, the main asset first, then the second person."""
        parts = [self.main.frames[t]]
        if self.partner is not None:
            parts.append(self.partner.frames[t])
        for item, track in zip(self.objects, self.tracks, strict=True):
            parts.append(_moved(item.gaussians, track.matrices[t]))
        return _joined(parts)

    def save(self, output_dir: str) -> None:
        """Write ``scene/frame_###.ply`` (everything), a folder for the main asset, and for a
        second person (see ``GaussiansAnimation.save``), one for each object (``asset.ply`` and
        ``nodes.npz``, as those of an animation), and ``scene.json``: the camera (that
        of the frame of the asset, and that of every frame), the place of each object at
        every frame, and when hands touch. The nodes of a second person turn from its pose
        in the scene at the frame of its asset."""
        os.makedirs(os.path.join(output_dir, "scene"), exist_ok=True)
        for t in range(len(self.main.frames)):
            path = os.path.join(output_dir, "scene", f"frame_{t:03d}.ply")
            save_ply(self.frame(t), path)
        self.main.save(os.path.join(output_dir, self.name))
        report = {
            "width": self.size[0],
            "height": self.size[1],
            "world_to_camera": self.cameras.viewmats[self.asset_frame].tolist(),
            "world_to_cameras": self.cameras.viewmats.tolist(),
            "intrinsics": self.cameras.intrinsics.tolist(),
            "main": self.name,
            "asset_frame": self.asset_frame,
            "objects": {},
        }
        if self.partner is not None:
            self.partner.save(os.path.join(output_dir, self.partner_name))
            report["partner"] = self.partner_name
            report["contacts"] = [
                {"arms": contact.arms, "frames": contact.frames}
                for contact in self.contacts
            ]
        for item, track in zip(self.objects, self.tracks, strict=True):
            folder = os.path.join(output_dir, item.name)
            os.makedirs(folder, exist_ok=True)
            save_ply(item.gaussians, os.path.join(folder, "asset.ply"))
            indices, positions, rotations = nodes_of(item.gaussians, track.matrices)
            np.savez(
                os.path.join(folder, "nodes.npz"),
                positions=positions,
                rotations=rotations,
                indices=indices,
            )
            report["objects"][item.name] = {
                "last_frame_held": track.released,
                "held": track.held.tolist(),
                "bounces": track.bounces,
                "ground_normal": track.up.tolist(),
                "seen": track.seen.tolist(),
                "asset_to_scene": track.matrices.tolist(),
            }
        with open(os.path.join(output_dir, "scene.json"), "w") as file:
            json.dump(report, file)


def nodes_of(
    gaussians: Gaussians, matrices: np.ndarray, count: int = 128
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """The motion of a rigid object as nodes, like those of ActionMeshV2: (K,) Gaussians
    that carry them, their (T, K, 3) positions in the scene, and their (T, K, 3, 3)
    rotations from the first frame."""
    solid = (gaussians.opacities >= 0.1).nonzero()[:, 0]
    points = gaussians.positions[solid].float()
    chosen = solid[select_nodes(points, min(count, len(points)), 20_480, 0)]
    rest = gaussians.positions[chosen].double().cpu().numpy()
    positions = np.einsum("tij,kj->tki", matrices[:, :3, :3], rest)
    positions += matrices[:, None, :3, 3]
    turns = matrices[:, :3, :3] / np.linalg.norm(matrices[0, :3, 0])
    turns = turns @ turns[0].T
    rotations = np.repeat(turns[:, None], len(rest), axis=1)
    return (
        chosen.cpu().numpy(),
        positions.astype(np.float32),
        rotations.astype(np.float32),
    )


def animate_scene(
    amv2: ActionMeshV2,
    frames: list[Image.Image],
    asset: str,
    masks: list[np.ndarray],
    objects: list[SceneObject],
    fov: float,
    asset_frame: int = 0,
    follow: bool = True,
    motion: CameraMotion | None = None,
    body: BodyMotion | None = None,
    tilt: float | None = None,
    partner: Partner | None = None,
    new_hands: bool = True,
) -> Scene:
    """Animate an asset, and rigid objects or another person beside it, to follow a video
    of all of them.

    Args:
        amv2: The pipeline, for 3D Gaussians that are skinned (``GaussiansConfig.skin``).
        frames: (T,) the whole pictures of the video.
        asset: PLY file of the main asset, posed as frame ``asset_frame``, Y-up.
        masks: (T,) (H, W) booleans, where the video shows it.
        objects: The others.
        fov: Degrees that the pictures span horizontally.
        asset_frame: One where nothing hides the main asset has all of the hand that
            holds an object, which tells how far the object is. But the motion drifts
            with the distance from this frame.
        follow: Correct the motion of the main asset with the pictures.
        motion: That of the camera, over the same frames. None: it does not move.
        body: What a model of the human body sees of the main asset, a person, over the
            same frames: its arms follow it, also where the objects hide them.
        tilt: Degrees that the camera of frame ``asset_frame`` looks above the horizon
            (below: negative): the scene is turned for it, and the main asset straightened
            as far as the body tells that its shape is wrong. None: the camera is where
            the asset looks right.
        partner: Someone who moves beside the main asset, a person too.
        new_hands: Give people the hands of the model of the body, painted from the video
            (``painted``), if this tells the bones of the fingers. Those of an asset that
            hold something stay.
    """
    if partner is not None and objects:
        raise ValueError("a scene has rigid objects or a second person, not both yet")
    for item in objects:
        if not item.masks[0].any():
            raise ValueError(f"{item.name} is not seen in the first frame")
    device = amv2.device
    video = _Video(frames, fov, motion, follow, new_hands)
    others = [_any([item.masks[t] for item in objects]) for t in range(len(frames))]
    if partner is not None:
        others = partner.masks
    animation, cameras, arms = _animated(
        amv2, video, asset, masks, others, asset_frame, body, tilt
    )
    name = os.path.splitext(os.path.basename(asset))[0]
    size = frames[0].size
    if partner is not None:
        there = partner.asset_frame
        if tilt is not None:
            tilt = tilt_of(cameras[there])
        second, second_cameras, second_arms = _animated(
            amv2, video, partner.asset, partner.masks, masks, there, partner.body, tilt
        )
        people = [
            Person(
                [], animation.node_positions, cameras, masks, arms, body, asset_frame
            ),
            Person(
                [],
                second.node_positions,
                second_cameras,
                partner.masks,
                second_arms,
                partner.body,
                there,
            ),
        ]
        contacts = _together([animation, second], people, partner.touch)
        return Scene(
            name,
            animation,
            [],
            [],
            cameras,
            size,
            asset_frame,
            second,
            os.path.splitext(os.path.basename(partner.asset))[0],
            contacts,
        )
    main = animation.frames[0].to(device)
    # A stick goes with the hands, and what a ball tells of the video helps to follow it.
    palms = hand_places(animation.frames, arms) if arms else ([], np.zeros((0, 0, 3)))
    sticks = [
        bool(palms[0]) and stick_of(item.gaussians) is not None for item in objects
    ]
    found: dict[int, Track] = {}
    for k in sorted(range(len(objects)), key=lambda k: sticks[k]):
        item = objects[k]
        gaussians = item.gaussians.to(device)
        pictures = [_masked(f, m) for f, m in zip(frames, item.masks, strict=True)]
        # All the others may hide it.
        rest = [other.masks for other in objects if other is not item]
        hidden = [_any([masks[t], *(m[t] for m in rest)]) for t in range(len(frames))]
        placed = match_object(
            gaussians, pictures[0], cameras[0], main, hidden[0], item.size
        )
        _check(item.name, placed.overlap, 0)
        if placed.rivals:
            logger.warning(
                f"{item.name}: {len(placed.rivals) + 1} rotations match the first frame "
                "about as well, the one kept may be wrong"
            )
        known = placed.matrix, pictures, cameras, animation.frames, hidden
        if sticks[k]:
            free = [x for x in found.values() if not x.held.all() and x.grips is None]
            found[k] = track_stick(gaussians, *known, palms[1], next(iter(free), None))
            continue
        found[k] = track_object(gaussians, *known)
        if tilt is None and found[k].up[1] < 1:
            angle = tilt_of(cameras[asset_frame], found[k].up)
            logger.info(
                f"{item.name}: its bounces tell that the camera looks {angle:.0f} degrees "
                f"above the horizon at frame {asset_frame} (tilt, --camera_tilt)"
            )
        if arms:
            _reach(animation, arms, gaussians, found[k], cameras, masks)
    tracks = [found[k] for k in range(len(objects))]
    held = [(item.gaussians, x) for item, x in zip(objects, tracks, strict=True)]
    with_grips = [one for one in held if one[1].grips is not None]
    for gaussians, track in held:
        if track.grips is None and with_grips and not track.held.all():
            hit_by(gaussians, track, with_grips, cameras)
    for _, track in with_grips:
        before = animation.frames
        animation.frames = grasp(before, *palms, track.grips)
        _nodes_with(animation, before)
    return Scene(name, animation, objects, tracks, cameras, size, asset_frame)


@dataclass
class _Video:
    """What is known of the whole video: see ``animate_scene``."""

    frames: list[Image.Image]
    fov: float
    motion: CameraMotion | None
    follow: bool
    new_hands: bool


def _animated(
    amv2: ActionMeshV2,
    video: _Video,
    asset: str,
    masks: list[np.ndarray],
    others: list[np.ndarray],
    asset_frame: int,
    body: BodyMotion | None,
    tilt: float | None,
) -> tuple[GaussiansAnimation, Cameras, list[Arm]]:
    """An asset that deforms, animated alone, the cameras that see it as in the video, and
    its arms if a body tells where they are. See ``animate_scene``.

    Args:
        others: (T,) (H, W) booleans, where something else may hide it.
    """
    frames, device = video.frames, amv2.device
    alone = [_masked(frame, mask) for frame, mask in zip(frames, masks, strict=True)]
    crops = preprocess_frames(alone, lambda frame: frame)
    animation = amv2.animate(crops, asset, asset_frame)
    assert isinstance(animation, GaussiansAnimation)

    posed = animation.frames[asset_frame].to(device)
    camera, overlap = match_camera(
        posed, alone[asset_frame], others[asset_frame], video.fov
    )
    _check(os.path.splitext(os.path.basename(asset))[0], overlap, asset_frame)
    cameras = Cameras.still(camera, len(frames))
    if video.motion is not None:
        cameras = moving(video.motion, camera, asset_frame, posed, masks[asset_frame])
        _carry(animation, cameras.as_if_still(asset_frame), asset_frame)
    arms: list[Arm] = []
    if body is not None:
        painted = []
        if video.new_hands and not (body.bones is None or body.parents is None):
            pictures = [np.asarray(frame.convert("RGB")) for frame in frames]
            body = posed_surely(body, asset_frame)
            found = paint_hands(body, pictures, masks, others)
            painted = [hand for hand in found if hand is not None and hand.known]
            if len(painted) < len(found):
                logger.info(
                    f"No new hand for {len(found) - len(painted)}: too few pictures show "
                    "it, and nothing that would hide it is in front of it, or it holds "
                    "something"
                )
        animation.frames, animation.node_positions, animation.node_rotations, arms = (
            follow_arms(
                animation.frames,
                animation.node_positions,
                animation.node_rotations,
                body,
                cameras,
                asset_frame,
                painted,
                np.asarray(masks[asset_frame]) if video.new_hands else None,
            )
        )
    if video.follow:
        before = animation.frames
        animation.frames, animation.node_positions, animation.node_rotations = (
            follow_video(
                animation.frames,
                animation.node_positions,
                animation.node_rotations,
                alone,
                others,
                cameras,
                asset_frame,
                device,
            )
        )
        animation.frames = in_one_piece(animation.frames, before, arms)
    if arms:
        animation.frames = welded(animation.frames, arms)
    if tilt is not None:
        # Last: to follow the pictures sets some of the depths right.
        (
            animation.frames,
            animation.node_positions,
            animation.node_rotations,
            cameras,
        ) = set_level(
            animation.frames,
            animation.node_positions,
            animation.node_rotations,
            cameras,
            asset_frame,
            tilt,
            body,
        )
    return animation, cameras, arms


def _together(
    animations: list[GaussiansAnimation], people: list[Person], touch: bool
) -> list[Contact]:
    """Put a second person into the scene of the first, in place, their hands where they
    touch, and tell when they do."""

    def now(k: int) -> Person:
        animation = animations[k]
        return replace(
            people[k], frames=animation.frames, nodes=animation.node_positions
        )

    for k, person in enumerate(people):
        _carry(animations[k], without_drift(now(k)), person.asset_frame)
    if touch:
        people = [now(k).with_all_hands() for k in range(2)]
    else:
        people = [replace(person, arms=[]) for person in people]
    first, second = people
    _carry(animations[1], place_partner(now(0), now(1)), second.asset_frame)
    if not touch:
        return []
    if not (first.arms and second.arms):
        logger.warning("Hands do not join without a body for both people (--body)")
        return []
    people[1] = replace(second, cameras=first.cameras)
    for animation, matrices, person in zip(
        animations, meet(now(0), now(1)), people, strict=True
    ):
        _carry(animation, matrices, person.asset_frame)
    before = [animation.frames for animation in animations]
    animations[0].frames, animations[1].frames, contacts = join_hands(now(0), now(1))
    for animation, old in zip(animations, before, strict=True):
        _nodes_with(animation, old)
    return contacts


def _reach(
    animation: GaussiansAnimation,
    arms: list[Arm],
    gaussians: Gaussians,
    track: Track,
    cameras: Cameras,
    masks: list[np.ndarray],
) -> None:
    """Take the hands of the main asset to a ball that they hold, and its nodes with
    them (``bodies.reach``)."""
    solid = gaussians.positions[gaussians.opacities > 0.5].double().cpu().numpy()
    if not is_ball(solid):
        return
    low, high = np.quantile(solid, [0.002, 0.998], axis=0)
    places = track.matrices[:, :3, :3] @ ((low + high) / 2) + track.matrices[:, :3, 3]
    length = float((high - low).mean() * np.linalg.norm(track.matrices[0, :3, 0]))
    before = animation.frames
    animation.frames = reach(
        before, arms, places, length, track.held, track.covered, cameras, masks
    )
    _nodes_with(animation, before)


def _nodes_with(animation: GaussiansAnimation, before: list[Gaussians]) -> None:
    """Move the nodes, in place, as the Gaussians that carry them moved since ``before``."""
    index = torch.from_numpy(np.asarray(animation.node_indices)).long()
    positions, rotations = animation.node_positions, animation.node_rotations
    for t, (old, new) in enumerate(zip(before, animation.frames, strict=True)):
        if new is old:
            continue
        moved = (new.positions.cpu()[index] - old.positions.cpu()[index]).numpy()
        a, b = (
            Rotation.from_quat(x.rotations.cpu()[index].numpy()[:, [1, 2, 3, 0]])
            for x in (old, new)
        )
        positions[t] += moved.astype(positions.dtype)
        turned = (b * a.inv()).as_matrix() @ rotations[t]
        rotations[t] = turned.astype(rotations.dtype)


def _carry(
    animation: GaussiansAnimation, matrices: np.ndarray, asset_frame: int
) -> None:
    """Take an animation elsewhere, in place.

    Args:
        matrices: (T, 4, 4) similarities, to apply to the frames: what takes the motion of
            the camera out (``Cameras.as_if_still``), as ActionMeshV2 does not know of it,
            and gives it to the asset; or to the scene of someone else.
        asset_frame: The frame that the rotations of the nodes start from.
    """
    sizes = np.linalg.norm(matrices[:, :3, 0], axis=1)
    turns, moves = matrices[:, :3, :3], matrices[:, None, :3, 3]
    animation.frames = [
        frame.transformed(torch.from_numpy(matrix))
        for frame, matrix in zip(animation.frames, matrices, strict=True)
    ]
    positions, rotations = animation.node_positions, animation.node_rotations
    animation.node_positions = (
        np.einsum("tij,tkj->tki", turns, positions) + moves
    ).astype(positions.dtype)
    turns = (turns / sizes[:, None, None])[:, None]
    turned = turns @ rotations @ turns[asset_frame].swapaxes(1, 2)
    animation.node_rotations = turned.astype(rotations.dtype)


def load_object(path: str) -> Gaussians:
    """The Gaussians of an object, without colors that depend on the view: they would
    have to turn with it."""
    gaussians = load_ply(path)
    if gaussians.colors.shape[1] > 1:
        logger.warning(f"{path}: colors that depend on the view are not kept")
        gaussians.colors = gaussians.colors[:, :1]
    return gaussians


def _check(name: str, overlap: float, frame: int) -> None:
    message = f"{name}: {100 * overlap:.0f}% of overlap with frame {frame}"
    if overlap < MIN_MATCH:
        logger.warning(f"{message}: does the asset look like it?")
    else:
        logger.info(message)


def _any(masks: list[np.ndarray]) -> np.ndarray:
    return np.any(masks, axis=0)


def _masked(frame: Image.Image, mask: np.ndarray) -> Image.Image:
    """RGBA picture with a mask as its alpha."""
    out = on_white(frame)
    out.putalpha(Image.fromarray(mask.astype(np.uint8) * 255))
    return out


def _moved(gaussians: Gaussians, matrix: np.ndarray) -> Gaussians:
    return gaussians.to("cpu").transformed(torch.from_numpy(matrix))


def _joined(parts: list[Gaussians]) -> Gaussians:
    """The Gaussians of all parts together, on the CPU."""
    parts = [part.to("cpu") for part in parts]
    degrees = max(part.colors.shape[1] for part in parts)
    colors = [
        torch.nn.functional.pad(p.colors, (0, 0, 0, degrees - p.colors.shape[1]))
        for p in parts
    ]
    return Gaussians(
        torch.cat([p.positions for p in parts]),
        torch.cat([p.rotations for p in parts]),
        torch.cat([p.scales for p in parts]),
        torch.cat([p.opacities for p in parts]),
        torch.cat(colors),
    )
