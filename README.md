<div align="center">

<p>
<img src="https://github.com/user-attachments/assets/2fe5738a-d34c-4420-9364-17fec987bbad#gh-light-mode-only" alt="ActionMeshV2: Self-Supervised 3D Shape Factorization for Long 4D Generation">
<img src="https://github.com/user-attachments/assets/b18c4309-efbd-43f7-a28c-4ebd32185749#gh-dark-mode-only" alt="ActionMeshV2: Self-Supervised 3D Shape Factorization for Long 4D Generation">
</p>

<a href="https://rsabathier.com/">Remy Sabathier</a><sup>1,3</sup>,&nbsp;
<a href="https://d-novotny.github.io/">David Novotny</a><sup>2</sup>,&nbsp;
<a href="https://geometry.cs.ucl.ac.uk/">Niloy J. Mitra</a><sup>3</sup>,&nbsp;
<a href="https://tmonnier.com/">Tom Monnier</a><sup>1</sup>
<br>
<sup>1</sup>Meta Reality Labs&emsp;<sup>2</sup>SpAItial&emsp;<sup>3</sup>University College London

<a href="https://arxiv.org/abs/2612.29558"><img src="https://github.com/user-attachments/assets/70ec13d8-c054-4f5b-8b00-3df21f5aef7c" alt="arXiv"></a>
<a href="https://actionmeshv2.rsabathier.com/"><img src="https://github.com/user-attachments/assets/89823905-77a6-43aa-982d-3d38e1793d51" alt="Project Page"></a>
<a href="https://huggingface.co/spaces/facebook/ActionMeshV2"><img src="https://github.com/user-attachments/assets/1ba4c794-5120-4062-bb2c-f63617524380" alt="Demo"></a>

</div>

> **This is an extended fork** of [facebookresearch/actionmeshv2](https://github.com/facebookresearch/actionmeshv2),
> not affiliated with its authors. It adds splats made from an orbit video, facial animation, and scenes
> where a character and an object separate (throws, dribbles, a moving camera, arms and fingers on a ball).
> It starts from the original code at [`faa3d3c`](https://github.com/samaust/actionmeshv2/tree/faa3d3c092b989f65af71afe911b18751c54abd8).

https://github.com/user-attachments/assets/80dd00be-aa39-430b-8687-d7d6345293f9

## Overview

**ActionMeshV2** animates 3D assets, as meshes or 3D Gaussians, from videos of any length:

- **Video → 4D**: generate an animated 3D asset from a video
- **{Video + 3D} → 4D**: animate your own 3D asset to follow a video

## Installation

You need an NVIDIA GPU and [PyTorch](https://pytorch.org/get-started) >= 2.4 with
torchvision, for your CUDA version.

```bash
git clone https://github.com/samaust/actionmeshv2.git ActionMeshV2
cd ActionMeshV2
git submodule update --init --recursive
pip install -r requirements.txt
pip install -e .
pip install diso --no-build-isolation
pip install gsplat --no-binary gsplat --no-build-isolation
```

The weights are downloaded from Hugging Face on first use (into its cache, or `--local_dir <folder>`):

| Model | Source |
|-------|--------|
| ActionMeshV2 (motion diffusion model; decoupler and coupler of the chosen representation) | [facebook/ActionMeshV2](https://huggingface.co/facebook/ActionMeshV2) |
| DINOv2 (video encoder) | [facebook/dinov2-large](https://huggingface.co/facebook/dinov2-large) |
| TripoSG (meshes: VAE, image-to-3D) | [VAST-AI/TripoSG](https://huggingface.co/VAST-AI/TripoSG) |
| TripoSplat (3D Gaussians only: VAE, image-to-3D, DINOv3, FLUX.2 VAE encoder) | [VAST-AI/TripoSplat](https://huggingface.co/VAST-AI/TripoSplat) |
| Face Landmarker (3D Gaussians with `--face` only) | [litert-community/MediaPipe-FaceLandmarker](https://huggingface.co/litert-community/MediaPipe-FaceLandmarker) |
| RMBG-1.4 (the mask of frames without alpha) | [briaai/RMBG-1.4](https://huggingface.co/briaai/RMBG-1.4) |

## Quick start

### Video → 4D

```bash
# Mesh
python inference/video_to_4d.py --input assets/alien --output output/alien
# 3D Gaussians
python inference/video_to_4d.py --input assets/robot_dance --representation gaussians --output output/robot_dance
```

### {Video + 3D} → 4D

The asset should be posed as the first frame of the video (see [Input](#input)).

```bash
# Mesh
python inference/video_to_4d.py --input assets/kangaroo --asset assets/kangaroo.glb --output output/kangaroo
# 3D Gaussians
python inference/video_to_4d.py --input assets/camel --asset assets/camel.ply --representation gaussians --output output/camel
```

By default, 3D Gaussians are decoded anew at every frame from a compressed identity, which
loses fine detail such as a face. With `--skin`, the Gaussians of the asset itself are moved
with the motion: every frame keeps their detail, but nothing new can appear (e.g. a mouth
that opens, or a change of light):

```bash
python inference/video_to_4d.py --input assets/camel --asset assets/camel.ply --representation gaussians --skin --output output/camel_skin
```

With `--face` too, the head turns and the mouth moves with facial landmarks of the video
([MediaPipe](https://ai.google.dev/edge/mediapipe/solutions/vision/face_landmarker)), which the
motion model follows poorly on a person seen in full length. See
[what it needs, and its limits](orbit/README.md#the-face). It takes one more package:

```bash
pip install mediapipe
```

On a server without a display, MediaPipe may also miss two libraries of the system
(`apt-get install libegl1 libgles2`).

To animate a splat with a better likeness than one made from a single picture, see
[Animate a splat fitted to a frozen orbit](orbit/README.md).

> **Tip:** on a GPU with less memory, add `--low_vram` (`low_vram=True` in Python): same
> results, slower.

### A character and what it throws

ActionMeshV2 moves one asset. For objects that separate, such as a ball that leaves the hand,
give one splat for the character and one for each rigid object, with their masks in the video
(one image per frame, white where it is seen, e.g. from
[SAM 2](https://github.com/facebookresearch/sam2)):

```bash
python inference/scene_to_4d.py --input video.mp4 \
  --asset character.ply --masks masks/character \
  --object football.ply masks/football --fov 60 --output output/throw
```

The character is posed as the first frame, or as `--asset_frame`; the object can have any
orientation, place and size.

- **First frame.** The camera is found from the character, then the object by matching renders of
  it to its picture. How far it is comes from what it touches, both hands if they hold it (3 to
  5 cm off on average over 12 rendered holds): it must be held, or lie on something of the
  character. If not, add its longest dimension after its masks, in units of the
  character's splat; the depth is then less precise.
- **`--asset_frame N`** (experimental). The splat of the character can show another frame than the
  first, e.g. one after the throw. A splat made from the first frame lacks the fingers that the object
  hides, and they tell how far it is: without them, a ball started 19 cm off in a rendered hold, 2 cm
  with a later frame. What comes before frame N is generated backwards, as ActionMeshV2 starts from a
  known first frame.
- **Then.** ActionMeshV2 moves the character. Its motion drifts from the video, so the nodes are moved
  to match its outline and colors in every frame (`--no_follow`: not). The object goes with what holds
  it, its depth corrected steadily by its size in the video, up to the frame
  where a parabola and a free spin (with its wobble) explain the video better.
- **Bounces and catches.** It may then bounce on the ground, be caught, by any hand, and be free again,
  as often as needed (a dribble). It is held in the frames where it goes with what is close to it. The
  ground is as low as the feet of the character: it tells how far the ball is at each bounce. It may slope
  in the scene: an asset stands upright, even if its picture is taken from below. The bounces and the size
  of the ball tell by how much (`ground_normal` in `scene.json`). Other
  bounces (on a wall, a table) are not looked for.
- **`--camera_tilt DEGREES`** (experimental): how much the camera looks above the horizon in
  `--asset_frame` (below: negative). A splat made from a picture taken from below looks right from a camera
  that is too high, so the ground slopes in its frame. With this option, the scene is turned once the
  motion is known: +Y is up, and the ground level. With `--body` too, the character is first
  straightened as far as its depths, from the feet to the head, are not those of the body: each point
  slides along its line of sight, so the picture stays the same. Without it, a splat that is wrong in depth
  stays so, and leans in the level scene. [GeoCalib](https://github.com/cvg/GeoCalib) tells the angle from a
  picture; if a ball bounces, a first run without the option tells it in its log. Nothing changes under 3
  degrees.
- **`--fov`** is the angle that the video spans horizontally. It cannot be told well from the
  video; an error of 10 degrees changes little around the character, more far from it.
- **`--camera FOLDER`**, if the camera moves: the results of [ViPE](https://github.com/nv-tlabs/vipe)
  for the same video (`vipe infer video.mp4 -o FOLDER`). They also give the angle of `--fov`, and the
  size of the scene, from the depths on the character (`pip install OpenImageIO` to read them).
- **`--body FILE`** (experimental), for a person whose hands hold the object. ActionMeshV2 sees the
  character without the object: what is behind it, a forearm and a hand, is made up. A model of the human
  body sees the whole picture, fingers around the ball included. The arms of the splat are tied to the
  skin of this body in `--asset_frame`, and go with it. The file is an NPZ, for all frames of the video:
  `vertices` (T, V, 3) in the frame of the camera (x right, y down, z away), `faces` (F, 3), `arms` (V,)
  the share of each vertex that is an arm (from the skinning weights), `focals` (T,) and `center` (2,) in
  pixels. Any model with a fixed mesh does, e.g.
  [SAM 3D Body](https://github.com/facebookresearch/sam-3d-body). Such a model does not know how far the
  object is, so the arm is then turned at the shoulder, and bent at the elbow if this is not enough, until
  the hand touches the object it holds. The
  trunk, the head and the legs keep the motion of ActionMeshV2.
- **Fingers.** Two more fields in this file pose them one by one: `bones` (V,), the bone that each vertex
  goes with the most (the largest of its skinning weights), and `parents` (J,), the bone that each bone
  hangs on. The hand of the body is laid on that of the splat bone by bone, so that no finger is tied to
  the next one, and where a ball is held, each finger bends a bit more or less to lie on it. Without
  them, the fingers go with the skin that is next to them, maybe that of another finger.
- **New hands.** In a splat made from one picture, hands are small, maybe closed, blurred or half hidden: fingers stick
  together, with some of the background between them. With `bones` and `parents`, people get new hands instead: the shape
  is that of the model of the body, the colors are those of the pictures that show each part of them best. What no picture
  shows is painted as what is next to it on the same side, the palm or the back, on this hand, the forearm or the other
  hand. They start at the wrist, or where the arm of the splat ends, up to 16 cm before it, also if this arm is open at the
  back. A hand of the splat stays if it holds something, or if no picture shows the hand and nothing is in front of it (it
  may be in a pocket). Rings and nails get blurred. `--keep_hands` keeps all those of the splat.
- **New arms.** Where another person hides an arm in the picture that the splat is made from, the splat has a stump, or an
  arm that goes elsewhere. If the end of the forearm is 6.5 cm or more from that of the body, and the picture does not show
  it, the other arm takes its place, as in a mirror, with its colors. Nothing tells whether both sleeves are the same, and
  some of the old arm may stay deep in the armpit.
- **Arm and hand are one.** The arm of a new hand goes with that of the body as the hand does, up to the shoulder, and is
  brought to where the hand starts if the rest of the motion takes it elsewhere. If the splat has no hand there, its forearm
  often ends as a blade, a wedge or a stump. The new hand then comes with some of the forearm, up to 10 cm or so, and starts
  where the old one is thick enough and whole on all sides. A hand that the video does not show turns with its forearm, and
  does not bend much more than usual at the wrist.
  From the elbow to the wrist, the forearm is one straight piece in every frame, whatever part of it is from the splat and
  whatever came with the hand: the hand stays where it is, the elbow bends for the forearm to end at its wrist, the forearm
  only twists, and only the wrist bends.
- **A hand is one piece.** The correction of the motion with the video may move parts of a hand on their own, most of all
  where the pictures do not show it: the knuckles then crack open. So each hand goes where the correction takes it, but in
  the pose that the model of the body gives it.
- **Closed hands.** SAM 3D Body looks closely at a hand only if it takes 64 pixels in the picture or more, and a few checks
  agree. Otherwise it only guesses: half open, whatever the video shows. So give it large pictures (enlarge them, the numbers
  below are with 3840 pixels wide ones), and tell in the file which hands it looked at: `sure` (T, J) booleans, by bone
  (`hand_valid_mask` in its code, for all the bones of the left hand, then of the right one). The other hands are posed as in
  the sure frames around, without jumps. Without `sure`, all frames are as good.
- **Hands that hold each other.** Where a hand hides the other one and is closed around it for a second or more, both keep
  the same hold in all these frames, as dancers do: palm to palm, the fingers opened, then closed around the other hand. It
  is the hold that fits all the pictures best: the skin that they show, the hand in front, and the end of both arms. Only
  the angle of the hidden palm on the other one stays a guess, a plausible one.
- **A hand out of a sleeve** is found by its color in the pictures, as the outline of the person does not tell where it is in
  front of the clothes: to paint it, and to place it when it touches another one.
- **A hand that lies on the other person** is put on their skin, its palm to it, and not through it. How far a hand is cannot
  be told well from the picture, but whether it is seen can: a hand that the video shows is in front of the other person, one
  that it does not show is behind. Where a hand is hidden, this is a guess, a plausible one at best.
- **No trembling.** A model of the body sees one picture at a time, and is a bit wrong in another way in each; so is the
  correction of the motion with the video. The arms are replaced by the motion with the least jerk that stays close to
  what was told, more where they are slow, less where they are really fast, as when two hands clap. The corrections,
  and what makes hands touch, change within 7 frames at the least; the place of the camera, within 10.
- The object must be seen in the first frame.
- **Light.** Capture the object in an even light: the light in its colors turns with it. The motion
  is found either way, but a ball lit from one side flashes as it spins.
- **Spin.** The outline of a ball does not show its spin, and the highlight of a shiny one stays on
  top of it. What is drawn on it tells: on a round ball, its lines and letters (the seams of a
  basketball), so its splat must show them where they are, on all sides; on another object, marks of
  another hue than the rest (white laces on brown leather). Without any, the spin comes from the shades
  of the object, and can be wrong if it is shiny.
- **Missing frames.** A video that was sped up, or converted to fewer frames per second, by leaving
  frames out jumps at regular steps, and no parabola goes through it. This is found from the pace of the
  object, and the missing frames are put back while it is followed. The result has the frames of the
  video.

On a rendered throw (`examples/throw/render.py`, 46 frames, a ball of 28 cm at 7 to 8 m), with splats
fitted by `orbit/fit_splat.py`, mean errors of the ball while held / in flight:

| | Position | Rotation |
|---|---|---|
| `scene_to_4d.py` | 10 / 10 cm | 7 / 5 degrees |
| Both in one splat, `video_to_4d.py --skin` | 62 / 276 cm | 55 / 105 degrees |

On a real throw (the `football` sequence of the
[CMU Panoptic Studio](https://github.com/CMU-Perceptual-Computing-Lab/panoptic-toolbox), prepared by
[Dynamic 3D Gaussians](https://github.com/JonathonLuiten/Dynamic3DGaussians); non-commercial
research only, not included), from one of its cameras at 640 x 360, masks from SAM 2, against the
place of the ball measured with the others:

| | Position | Long axis of the ball | Rotation, spin included |
|---|---|---|---|
| `scene_to_4d.py` | 7 / 2 cm | 11 / 5 degrees | 14 / 13 degrees |
| Both in one splat, `video_to_4d.py --skin` | 12 / 119 cm | | |

It spins by 42 degrees per frame, as in the video. The other cameras give the place and the axis; the
spin is measured on the laces, in the same view. The error of the position is mostly in the depth while
it is held: the ball starts 16 cm too far, as the fingers it hides are missing from the splat of the
thrower. The next frames do not correct this: the depth of the animated hands drifts by as much. The
release is found 2 frames early, the spin starts at the right one. While a hand hides most of the ball,
it turns with the hand.

These are with the motion of ActionMeshV2 as it is. It drifts away from the video, forwards and
backwards, the more so the further from the frame of the splat. With the splat of the thrower from
another frame (`--asset_frame`; the ball leaves his hand at frame 27), and the corrections:

| Splat from frame | Corrected | Outline of the thrower in the video | Ball: first frame | Held / in flight |
|---|---|---|---|---|
| 0 | no | 67% | 16 cm | 7 / 2 cm |
| 0 | yes | 95% | 16 cm | 7 / 2 cm |
| 30 | no | 87% | 4 cm | 21 / 16 cm |
| 30 | yes | 96% | 7 cm | 7 / 2 cm |

The thrower is closer in 3D as well: from 6.9 to 4.6 cm to a splat of his true pose at frame 30 (splat
from frame 0), from 3.9 to 2.9 cm at frame 0 (splat from frame 30). These corrections were measured on a
CPU, on the saved motion of a run, with a third of the Gaussians.

On a rendered dribble (72 frames at 25 per second, 4 bounces, 5 holds from hand to hand) by a camera
that turns by 16 degrees around the player and moves by 1 m, on a CPU. ActionMeshV2 is replaced by the
true motion with a drift of 10 cm in depth, and ViPE by the true camera with errors of 1 to 3 cm:

| | Ball: held / free | Rotation | Player |
|---|---|---|---|
| With `--camera` | 5 / 4 cm | 4 / 7 degrees | 6 cm |
| Without | 14 / 19 cm | 10 / 14 degrees | 19 cm |

With `--body`: if ActionMeshV2 folds the forearm by 75 degrees whenever it holds the ball, the hand is 28
cm off during the holds, still 13 cm after the correction with the video, which does not see it. With a
stand-in for the model of the body (the true one, its arms turned by 5 to 10 degrees, of another size and
distance), 5 cm. Turning the arm to touch the ball helps if the body is misplaced in depth (arms 15 cm too
near: from 17 to 9 cm), but costs 2 cm where the arms were right already (from 4 to 6 cm).

Fingers, on the same dribble, where they are relaxed when free and lie on the ball during the holds. The
stand-in for the model of the body has fingers 8 degrees off or so, and hands off by some centimeters.
Average of 6 such bodies during the holds, the hands put right sideways as the video does:

| | Fingers off by | Their shape alone | Inside the ball | Fingertips from the ball |
|---|---|---|---|---|
| `--body` without `bones` | 5.0 cm | 2.3 cm | 10% | 2.1 cm |
| With `bones` and `parents` | 2.6 cm | 1.4 cm | 2% | 0.4 cm |

With the correction by the video itself (one of these bodies, small pictures), the shape is as good (from
1.9 to 1.1 cm, from 19% to 3% inside the ball), but not the place: 4.9 cm off, 5.1 before, as the hand
stays 4 cm too far from the camera. If the fingers of the body are right, bending them costs 0.7 cm. Of 24
hands laid on the splat, 23 have 94% or more of their points tied to the right finger (48% on average
before), one 73%.

The bounces are found within 0.1 frame, and 68 of 72 frames are rightly held or free. The rotations of
this table are from the colors of the ball, and in one of the 8 flights the spin was 35 degrees off. With
its lines instead, as now, tried on the tracking alone (with the true camera and motion), they are 2 / 1
degrees off, but for the last frame, just caught, which is 160 degrees off.

Filmed from 12 degrees below by a still camera, with a splat whose own camera is 17 degrees too high (a
stand-in for one made from the picture; the motion is the true one, seen through the same error,
`--no_follow`, and the spin is not measured):

| | Ball: held / free | Player | Ground |
|---|---|---|---|
| Without `--camera_tilt` | 32 / 30 cm | 26 cm | slopes by 18 degrees |
| `--camera_tilt 12` | 32 / 30 cm | 26 cm | level |
| `--camera_tilt 12 --body` | 3 / 4 cm | 2 cm | slopes by 2.5 degrees |

There the whole gap is an error of the splat, and the body is the true one. In 5 mixes, where the
character really leans by -6 to 16 degrees and the splat is wrong by 0 to 20, he is 0 to 2.4 cm from the
truth after `--camera_tilt --body`; up to 4 cm if the splat has errors of shape of its own, of some
centimeters, or if the body leans by 3 degrees too much or too little.

On a real dribble ([a stock clip](https://www.pexels.com/video/5586698/), not included: the first 96
frames, 720 x 1280, camera on the move, 1 frame out of 4.4 missing), with ActionMeshV2, ViPE,
SAM 3D Body for `--body`, and masks from SAM 2, on an A40. No 3D truth is known, so against the video itself:

| | |
|---|---|
| Middle of the ball | 1 pixel off on average, 5 at most, for a radius of 57 |
| Size of the ball | right on average, 3% off at most |
| Rotation of the ball, where it can be measured | 3 degrees off on average, 8 at most |
| Bounces | at frames 14.4, 46.3 and 75.2; seen on the ground around 14-15, 45-46 and 75-76 |
| Outline of the player | 89% of overlap, 87% at least |

It spins by about 15 degrees per frame after each bounce, as in the video. The splat of the player comes
from one picture (frame 51, both hands visible, with TripoSplat). That of the ball could not: its back
side was wrong, and nothing was found to match. It was made from all the frames instead, on a sphere, so
its rotations are not measured independently of it.

This clip is filmed from below: the ground slopes by 16 degrees in the scene. Another tool,
[GeoCalib](https://github.com/cvg/GeoCalib), finds 18 from the pictures alone. With a level ground the
ball was 10% too small on average, 18% at most, so too far away, and the hands had to follow it. The other
side of it: seen from the side on a level ground, the player leans forward by as much.

`--camera_tilt 12 --body` is for this. On the same inputs, against the body that SAM 3D Body sees (its
depth from the knees to the head, in centimeters for a person of 1.7 m):

| | Without | `--camera_tilt 12 --body` |
|---|---|---|
| Off the body of SAM 3D Body | 7 cm | 2 cm |
| Slope of the ground in the scene | 17 degrees | 0 |
| Outline of the player | 90% of overlap | 90% |

3.5 of the 16 degrees are an error of the splat (1.5 to 6 at each frame), the rest is a turn of the scene:
the player does bend forward over the ball. To straighten him by all of them was tried, and is wrong: he
leans back, 19 cm from this body, his head too large, and the ground still slopes by 5 degrees. The motion
has to be corrected with the video first, which sets some of the depths right: measured before, he is
straightened by 7 degrees, and 5 cm off. In some frames the feet, which turn with the scene, point down.
SAM 3D Body is an estimate too, but its body is balanced on its feet.

Without `--body`, the hands were on the inner side of the ball, towards the player, instead of behind it
and around its outer side, as ActionMeshV2 does not see the forearm that the ball hides. The hands of the
model of the body were 16 and 27 mm from those of the splat, which is the width of a finger or more, and
4 mm once laid on them. While a hand holds the ball:

| | Without `bones`, level ground | Now |
|---|---|---|
| Points of the fingers inside the ball | 20% | 4% |
| Fingertips from the ball | 3.3 cm | 1.0 cm |
| Hand moved to touch the ball, in sizes of it | 0.79 | 0.18 |

The fingertips that show past the outer edge of the ball in the video tell where the fingers go. They show
in the scene too in 11 of the 18 frames where they do: the right hand closes into a fist in some others.

The whole command takes 13 to 18 minutes there, half of them to follow the ball and place the hands, after ViPE (9 minutes for
the 365 frames of the clip) and SAM 3D Body (1 minute for the 96 frames).

The output has `scene/frame_###.ply` (everything), a folder per asset with its `nodes.npz` (128
nodes each), and `scene.json`: the camera and the place of each object at every frame, when it is held,
and when it bounces.

### Two people who touch each other

For two people who meet, shake hands or dance, give one splat for each, with their masks, and what a
model of the human body sees of each (the file of `--body` above, with `bones` and `parents`):

```bash
python inference/scene_to_4d.py --input video.mp4 \
  --asset one.ply --masks masks/one --body one.npz --asset_frame 14 \
  --partner other.ply masks/other other.npz --partner_frame 4 \
  --fov 60 --output output/handshake
```

Experimental: tested on four renders and on three real clips.

- **Each alone.** Both are animated and corrected with the video as a character alone is, the other
  masked out. `--camera` and `--camera_tilt` are for both.
- **How far.** The camera then sees both as in the video, whatever the distance of the second one: this
  single number comes from the ground that both stand on, if their feet are in the pictures, from the size
  of the two bodies, and from the hands that meet. Each of them also drifts in depth, by some centimeters:
  this is reduced the same way.
- **Hands are solid.** In contact, both hands move and turn a little about the wrist until each has the outline that
  the masks show, the one that hides the other is in front, their skins touch, and none goes into the other.
- **A hand inside the other one** does not show in any picture, and the splat has none. It gets a new one, with the pose
  that the model of the body guesses, which stays behind the hand that holds it, and in its middle if its fingers are bent. With
  `--keep_hands`, the arm goes on to this hand instead, from where the model of the body sees the wrist.
- **Contact and release.** Two hands touch from when the pictures show no gap between the two people next to
  them until they show one, or until one hand suddenly moves away from the other, if they are about as far
  for 3 frames at least. During a long contact, the two people move in depth too, not only their arms.
  Both arms turn at the shoulder, half of the way each, for the hands to meet, and come back over 5 frames.
  A hand may also lie on the other person (a back, a shoulder): it does if it stays next to the same spot for
  8 frames, and only this arm moves. `contacts` in `scene.json` has the frames of each contact, and the arms:
  numbers, or `null` for the body.
- **`--asset_frame` and `--partner_frame`**: take frames where the arms are away from the body and nothing
  hides them, with open hands if they open in the video: a splat of a closed fist gives ragged fingers when they
  open. If a hand hangs against the trousers in this frame, ActionMeshV2 ties some of the cloth to it:
  6% of the clothes went with the arms in a rendered dance, 0.3% with better frames.
- **The splats.** TripoSplat paints the back of someone with what is left of the background around the outline:
  a man in front of an orange wall gets an orange back. Shrink the mask by 4 pixels (at 1080p) and blur it a little
  before the splat is made; this is much better, but some of it may stay.
- **The model of the body** may take the hand of the other person for that of the one it looks at. If they put their
  hands flat on each other, or one holds the other, let it look a second time with the other person painted
  gray, and if it is then more often sure (see `sure` above), take the hands from there: from 20-40% of the frames to
  50-80% in the tango below, the same in the handshake. Only the hands: put them on the wrists of the first time, as it
  guesses the arms worse without the other person, and a hand that is not where it should be gets lost.
  Hands that turn away and back within a few frames are left out by themselves.
- **`--no_touch`**: hands that only pass in front of each other, 35 cm apart in depth, look the same as hands that
  touch to a single camera, and are joined. This option keeps them apart.
- **Fingers close** on the other hand until they touch it, if they are bent already, by 40 degrees or more: flat hands stay
  flat. Around a hand that no picture shows, they close by a usual amount if they do not reach it. The
  thumb stays as the model of the body tells.
- Not both `--partner` and `--object` yet. Fingers may go into the forearm of the other person a bit, and nothing keeps
  bodies from entering each other.

On four rendered scenes (two avatars moved by paired recordings of the
[CMU motion capture database](http://mocap.cs.cmu.edu/), their hands then brought into contact, 46 to 72 frames
at 25 per second, a still camera at 5 to 6 m), on a CPU. ActionMeshV2 and the model of the body are replaced by
the true motion with errors: drifts of 5 cm or so in depth, arms 5 to 7 degrees off, forearms folded where the
other person hides the hand, bodies 3 to 5% too large or too small. The whole command:

| | Hands from each other in contact | One person from the other | Contact found (true) |
|---|---|---|---|
| Handshake | 0.3 cm | 8 cm off | 18-41 (18-41) |
| High-five | 0.7 cm | 8 cm off | 24-28 (24-27) |
| Dance, both hands held | 0.3 / 0.4 cm | 5 cm off | 10-52, 12-46 (11-53, 12-47) |
| Dance, a hand on the side and one on the arm | 0.3 / 0.2 / 0.2 cm | 4 cm off | 11-52, 15-38, 15-43 (11-53, 14-44, 14-45) |

On 12 pairs of hands of these avatars, seen from four directions, with errors as those of a model of the body, joining them
leaves 0.6% of their skin inside the other hand (8.7% when they were only brought together), 0.5 cm deep at most
(1.6), and one hand 2.3 cm from its true place on the other (9.6).

With three sets of errors for each scene (and the true cameras), all 21 contacts are found, and no other: hand to
hand, they start within 1 frame and end within 2; on the body, they start 1 frame late and end up to 4 early. The two
people are 2 to 19 cm from where they should be from each other, almost all in depth, where it does not show in the
pictures. The hands meet, but both may be 3 to 16 cm from their true place, as the arms of the body are.

These numbers are with the hands of the splats, which are perfect here. New hands (`--keep_hands` is off) are painted 12 of
255 off their true colors where a picture shows them, and 15 where none does. They lie as far from their true place as the
others before the correction with the video (10 cm, most of it in depth), but are then 8 and 6 cm from it in the handshake
and the high-five, where those of the splats are 5 and 4 cm from it. The gap in contact is 0.3 and 0.7 cm. On the ball of the dribble above, with three sets of
errors, 1 to 2% of the fingers are in it (2 to 3%), and the fingertips 0.4 cm from it.

On three real clips of [Pexels](https://www.pexels.com/), with SAM 2, ViPE and SAM 3D Body, on an A40. There is no truth
for them: contacts are compared with what the video shows, and the outline of both people with the masks. The distance
is from the closest part of a hand to the other person, as drawn (median over the frames of each contact), first with
the new hands, then with those of the splats (`--keep_hands`), for a person of 1.7 m:

| | Hand from the other person in contact | Outline shared with the video | Contact found (seen by eye) |
|---|---|---|---|
| Two men on a beach, a handshake then a fist bump, the camera moves by 1.2 m ([12169440](https://www.pexels.com/video/12169440/)) | 0.2, 0.2 cm (1.1, 0.4) | 90% (90%) | 32-51, 69-78 (33-51, 70-78) |
| Two women, three high-fives, seen from the thighs up ([5535726](https://www.pexels.com/video/5535726/)) | 0.3, 0.2, 0.2 cm (0.4, 0.3, 0.1) | 91% (91%) | 10-58, 69-82, 91-95 (12-57, 70-86, 91-95) |
| Tango, one pair of hands held all along ([8281172](https://www.pexels.com/video/8281172/)) | 0.04 cm, 0.5 at most (0.2, 0.9) | 86% (87%) | 0-79 (0-79) |

- On frames that are left out when they are painted, the new hands share 71% of the outline of the hands of the video (62%
  for those of the splats), and their colors are 20 of 255 off (26).
- How much a hand shakes, as the second difference of its middle over the frames in a picture 1280 pixels wide: 0.9 and 1.0
  pixels for the hands that meet on the beach (2.6 and 2.9 without the smoothing), 0.3 and 0.5 for the free ones (1.9 and
  1.4), 1.0 for the hand that holds hers in the tango (4.8). In the high-five, mostly 1 to 4 between the claps, where the camera
  alone shook by 6; the claps themselves stay sudden.
- Where a contact is found a few frames too early or too late, the hands are still up to 6 cm apart there.
- The fingers close as in the video: flat hands in the handshake, fists in the fist bump, his hand around hers in the
  tango, with the thumb up. Before the model of the body looked closely at the hands, they stayed half open. Her fingers
  stay straight behind his hand, and in the high-five a fingertip still goes through the other hand in some frames.
- In the splat of the second woman, the raised arm has no back: her new hand is fixed to what there is of it, and the seam
  shows at the wrist.
- The beach was run with `--camera_tilt 7`, which the horizon tells. The second man walks nearer before the handshake, which
  is not all found.
- The upper arm of the second woman frays where she stretches it, away from its pose in the frame of the splat.
- The tango was run again since hands are one piece and the forearm is straight, with the camera of an earlier run, which
  hardly moves. The beach, the high-five and the numbers with `--keep_hands` are from before.
- In the tango, the part of the forearm that came with her held hand was put on her arm at an angle of 35 degrees, in every
  frame. It was missed as only the change from this pose was measured. It is now laid in line with the rest: 4
  degrees (median, 6 at most) between the middle lines of both, about what such a measure can tell. Those of her other
  arm are within 4 degrees. His two hands come with hardly any forearm.
- The held hands of the tango were on the edge of each other before they had one hold for the whole clip: the closest
  points touched, but the palms were 8.4 cm apart (median, 10.8 at most), with 8% of the skin of her hand within 1 cm of
  his, and the hold changed by 30 degrees. With one hold, the palms are 1.6 cm apart (1.7 at most), with 42% of her skin
  on his hand (38% at least), it changes by 0.7 degrees at most, and her wrist bends by up to 33 degrees (74). The outline
  shared with the video stays the same (86%). These
  numbers come from joining the saved motion of the last run again, without a GPU; the table is from that run, before it.
- In the tango, his hand hides most of hers all along: only the tips of her fingers show, in about half of the frames. The
  splat has no hand there, she gets a new one. Each splat has one arm that
  the other person hides, 19 and 25 cm off at its end: both are replaced. His hand then lies on her back, as in the
  video, and hers, which the video never shows, on the back of his arm (0.02 to 0.03 cm from the other person, but 0.5
  to 1.7 cm for 14 of 160 frames, 80 for each hand). At the start his hand is beside her, where the video shows its
  fingertips on her back, and at the end his forefinger stands off it. The sleeve of his new arm frays where it turns
  the most, and her hidden hand moves too fast when its place changes. The knuckles of his hidden hand stay closed;
  before hands were one piece, they cracked open in frames 14 to 26, by up to 3.4 cm.

A clip of 80 to 96 frames takes 15 to 20 minutes for the two people, after the masks, ViPE and SAM 3D Body.

### Python

```python
from actionmeshv2.pipeline import ActionMeshV2
from actionmeshv2.video import BackgroundRemover, load_frames, preprocess_frames, video_fps

amv2 = ActionMeshV2.from_pretrained(representation="mesh")  # representation="gaussians" for 3D Gaussians
frames = preprocess_frames(load_frames("video.mp4"), BackgroundRemover("cuda"))
animation = amv2.animate(frames, asset="mesh.glb")  # or "gaussians.ply" for 3D Gaussians; asset=None: Video → 4D
animation.save("output/", fps=video_fps("video.mp4"))  # 3D Gaussians: animation.save("output/")
```

### Decouple / couple

The factorization on its own: decouple an asset (mesh or 3D Gaussians) into its pose and its
identity, animate the pose in any way, then couple the identity with the new poses to decode
the asset in them:

```python
from actionmeshv2.pipeline import ActionMeshV2

amv2 = ActionMeshV2.from_pretrained(representation="mesh")  # representation="gaussians" for 3D Gaussians

# asset -> pose (its 128 reference nodes) + identity
factorization = amv2.decouple("mesh.glb")  # or "gaussians.ply"
pose, identity = factorization.node_positions, factorization.identity  # (128, 3), (L, 64)

# Animate the pose: node positions (T, 128, 3) and rotations from the reference pose
# (T, 128, 3, 3), in the frame of the asset
new_positions, new_rotations = ...

# new poses + identity -> the asset in each new pose
assets = amv2.couple(factorization, new_positions, new_rotations)  # T meshes or Gaussians
```

## Examples

We provide example inputs in `assets/`, with the output you should get, to test
your installation (commands in [Quick start](#quick-start)):

| Example | Type | Expected output |
|---------|------|-----------------|
| `alien/` | ![Video → 4D](https://img.shields.io/badge/Video_%E2%86%92_4D-3b5bdb) ![Mesh](https://img.shields.io/badge/Mesh-4c9c80)<br>![Synthetic](https://img.shields.io/badge/Synthetic-a855f7)<br>![91 frames](https://img.shields.io/badge/91_frames-6b7280) | <img src="https://github.com/user-attachments/assets/733fa480-1117-42b4-8359-5baa94d29e82" width="120"><br><sub>`render_mesh_blender.py --azimuth -90 --fps 12`</sub> |
| `kangaroo/` + `kangaroo.glb` | ![{Video + 3D} → 4D](https://img.shields.io/badge/%7BVideo_%2B_3D%7D_%E2%86%92_4D-6c5ce7) ![Mesh](https://img.shields.io/badge/Mesh-4c9c80)<br>![Real](https://img.shields.io/badge/Real-2ea44f)<br>![46 frames](https://img.shields.io/badge/46_frames-6b7280) | <img src="https://github.com/user-attachments/assets/74d53073-c47c-415c-9f40-4aa288344795" width="120"><br><sub>`render_mesh_blender.py --azimuth 90`</sub> |
| `robot_dance/` | ![Video → 4D](https://img.shields.io/badge/Video_%E2%86%92_4D-3b5bdb) ![3D Gaussians](https://img.shields.io/badge/3D_Gaussians-e07b39)<br>![Synthetic](https://img.shields.io/badge/Synthetic-a855f7)<br>![91 frames](https://img.shields.io/badge/91_frames-6b7280) | <img src="https://github.com/user-attachments/assets/b3abc763-fdd3-40da-8ab1-c5e424af5488" width="120"><br><sub>`render_gaussians.py --fps 12`</sub> |
| `camel/` + `camel.ply` | ![{Video + 3D} → 4D](https://img.shields.io/badge/%7BVideo_%2B_3D%7D_%E2%86%92_4D-6c5ce7) ![3D Gaussians](https://img.shields.io/badge/3D_Gaussians-e07b39)<br>![Real](https://img.shields.io/badge/Real-2ea44f)<br>![90 frames](https://img.shields.io/badge/90_frames-6b7280) | <img src="https://github.com/user-attachments/assets/f6b6d1a3-c314-4822-ab1a-47e1bebed1c6" width="120"><br><sub>`render_gaussians.py --azimuth -90`</sub> |

## Input

- `--input`: a video file, or a folder of frames (sorted by file name), of at least 16 frames.
- `--asset` ({Video + 3D} → 4D): a mesh (GLB or OBJ) or 3D Gaussians (PLY), posed as the first
  frame of the video (pick it with `--start_frame`), with Y as up axis (the glTF convention).
  A mesh keeps its topology, UVs and textures.

> **Note:** the subject is cropped by its mask: the frames' own alpha, or else one from
> RMBG-1.4, which only handles simple, flat backgrounds (e.g. white). For real videos, add
> `--matting birefnet` (the BiRefNet weights that TripoSplat uses), or
> extract the subject first, e.g. with the [SAM 2 demo](https://sam2.metademolab.com/demo).

## Output

| | Mesh | 3D Gaussians |
|---|---|---|
| Animated asset | `animated.glb` (Blender, any glTF viewer): a glTF skin with up to 4 joints per vertex, or one morph target per frame with `--glb_format morph` (exact but larger)<br>`frames/mesh_###.glb`: one mesh per frame, with `--save_frames` | `gaussians/frame_###.ply`: the 3D Gaussians of every frame |
| Deformation nodes | `nodes.npz` | `nodes.npz` |

`nodes.npz` holds the deformation node positions `(T, K, 3)` and rotations `(T, K, 3, 3)` relative to the
reference pose, and the deformation node indices `(K,)` among the vertices or Gaussians of the reference asset.

## Rendering

The scripts in `rendering/` turn the outputs into videos, from a camera that frames the
whole animation. They are optional.

| | `render_mesh_blender.py` | `render_gaussians.py` | `render_mesh_pytorch3d.py` |
|---|---|---|---|
| Input | `animated.glb` | `gaussians/` | `animated.glb` |
| Result | The mesh with its textures (mint clay if it has none) | The 3D Gaussians, on white | A quick clay preview of the mesh |
| Needs | [Blender](https://www.blender.org/download/) >= 3.5 (nothing to install in Python) | gsplat (see [Installation](#installation)) | [PyTorch3D](https://github.com/facebookresearch/pytorch3d/blob/main/INSTALL.md) |
| Command | `blender -b -P rendering/render_mesh_blender.py -- --input output/kangaroo/animated.glb` | `python rendering/render_gaussians.py --input output/camel/gaussians` | `python rendering/render_mesh_pytorch3d.py --input output/kangaroo/animated.glb` |

All three take `--azimuth`, `--elevation` and `--size`. Blender renders with Cycles, on
the GPU when there is one (the first GPU render compiles its kernels, for a few minutes).

## License

See [LICENSE](LICENSE.txt).

## Acknowledgements

ActionMeshV2 builds upon the following open-source projects. We thank the authors for making
their work available:

| Project | Description |
|---------|-------------|
| [TripoSG](https://github.com/VAST-AI-Research/TripoSG) | Image-to-3D mesh generation and mesh VAE |
| [TripoSplat](https://github.com/VAST-AI-Research/TripoSplat) | Image-to-3D Gaussian generation and 3D Gaussian VAE ([TripoSplat-Training](https://github.com/runjie-yan/TripoSplat-Training) for its encoder) |
| [DINOv2](https://github.com/facebookresearch/dinov2) | Self-supervised vision features |
| [Diffusers](https://github.com/huggingface/diffusers) | Diffusion model framework |
| [RMBG-1.4](https://huggingface.co/briaai/RMBG-1.4) | Background removal model |

## Citation

```bibtex
@article{sabathier2026actionmeshv2,
  author = {Remy Sabathier and David Novotny and Niloy J. Mitra and Tom Monnier},
  title = {{ActionMeshV2}: Self-Supervised 3D Shape Factorization for Long {4D} Generation},
  journal = {arXiv},
  volume = {2612.29558},
  year = {2026}
}
```
