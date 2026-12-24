# Animate a splat fitted to a frozen orbit

ActionMeshV2 makes the 3D Gaussians of a video's subject from one picture, which loses the
likeness of a face. Here they are fitted to a whole orbit instead: a video of the first frame
frozen in time, seen from all around, made with MiniMax H3 and an orbit LoRA. ActionMeshV2
then only gives the motion.

```
video ─ first_frame.py ─> picture ─ MiniMax H3 + LoRA ─> orbit ─ fit_splat.py ─> splat ┐
  └──────────────────────────────────── motion ────────────── video_to_4d.py --skin ───┴─> 4D
```

On top of the [installation](../README.md#installation) for 3D Gaussians (gsplat included):

```bash
pip install pycolmap
```

## 1. Pictures of the first frame

```bash
python orbit/first_frame.py --input video.mp4 --output output/orbit
```

The video can have any size and length: only its first frame is read (or the one of
`--start_frame`), cropped around the subject and resized. Where the crop goes past the frame, the
edges are extended.

Both LoRAs get the same picture (`orbit.png`) and settings, so that only the LoRA and its
version of H3 differ, with the prompt each was trained with:

| | [pablodawson](https://huggingface.co/pablodawson/MiniMax-H3-360-Orbit-LoRA) | [MATLOWAI](https://huggingface.co/MATLOWAI/MiniMax-H3-ORB360-CardSpin) |
|---|---|---|
| LoRA file | `minimax_h3_flf2v_lora_v1` | `minimax_h3_orb360_step1500` (not the `cardspin` ones) |
| Model | H3 **FL2VA**, pruned | H3 **Ref2VA**, pruned |
| Picture | as first and last frame | as the reference |
| Size, frames, steps | 768 x 768, 73, 28 | 768 x 768, 73, 28 |
| Its author's settings | the same | 832 x 1024 for a standing person, 124, 20 |
| Trained on | people, 768 x 768, 73 frames | objects, 800 x 800 to 1600 x 1600, 22 to 124 frames |

The common settings are those of pablodawson: its author tested no others, while MATLOWAI was
also trained on 73 frames. The times in the prompt of MATLOWAI are for 124 frames; the tools
here set them for 73.

The folder also gets a text file per LoRA, with its settings and prompt, and `photo.png`, for
step 3. If MATLOWAI wins, `--settings author` prepares a larger orbit of 124 frames, for the
final splat.

## 2. The orbits

In ComfyUI, with [orbit_pablodawson.json](comfyui/orbit_pablodawson.json) and
[orbit_matlowai.json](comfyui/orbit_matlowai.json): the official workflows of H3, with the LoRA,
size, frames and steps set. ([orbit_matlowai_author.json](comfyui/orbit_matlowai_author.json)
has the settings of its author.) On a rented GPU (24 GB or more),
[setup.sh](comfyui/setup.sh) downloads the models and puts the prompts in the workflows:

```bash
curl -sL https://raw.githubusercontent.com/samaust/actionmeshv2/orbit-splats/orbit/comfyui/setup.sh | bash
```

## 3. Splats, and which orbit is better

```bash
for lora in pablodawson matlowai; do
  python orbit/fit_splat.py --orbit $lora.mp4 --photo output/orbit/photo.png --output output/orbit/$lora
done
python orbit/compare.py output/orbit/pablodawson output/orbit/matlowai --output output/orbit/compare.jpg
```

- **PSNR, frames kept out**: one frame in 8 is not fitted, and the Gaussians have to predict it.
  If the subject moves or changes shape during the orbit, they cannot: higher is more frozen.
  Only for orbits of the same size and number of frames: more frames are easier to predict.
- **`compare.jpg`**: for each orbit, its pictures above the Gaussians, whole then head. The PSNR
  does not measure the likeness: an orbit can be perfectly frozen with another person's face.
- `turntable.mp4`, in each folder, goes around the splat.

In a test on one computer-generated person (a Rocketbox character, whose true orbit could be
rendered), with 3 seeds each, pablodawson was better. All 6 orbits went all the way around.

| | pablodawson | MATLOWAI | True orbit |
|---|---|---|---|
| PSNR, frames kept out (dB) | 26.2, 25.6, 27.5 | 26.0, 23.5, 21.8 | 35.5 |
| Head, distance to the true one: front | 0.110 to 0.117 | 0.126 to 0.142 | |
| Side | 0.142 to 0.155 | 0.170 to 0.228 | |
| Back | 0.150 to 0.158 | 0.196 to 0.230 | |

(LPIPS on the head, at the best matching angle: lower is closer. pablodawson turns
counterclockwise seen from above, MATLOWAI clockwise.)

H3 Ref2VA takes several references. In a second test of MATLOWAI (same person, 3 seeds each), a
close-up of the face, cut from the first frame, was added as `<Picture 2>`, described in the prompt
as "not a frame of [Shot 1]". The orbits stay correct, and the nose and eyes are closer in 2 seeds
of 3, but the gain is small: head distance 0.147 instead of 0.153 on average, and the same PSNR
(25.6 dB). The close-up shows no new side of the head.

`photo.png` is the subject at the full size of the video. It is one more view, with more detail
than the orbit has, and gives the orbit its colors.

The cameras come from COLMAP, background included. If it fails (plain backdrop), the orbit is
taken as a regular circle; `--cameras circle` does so directly.

## 4. Animation

```bash
python inference/video_to_4d.py --input video.mp4 --matting birefnet --representation gaussians \
  --asset output/orbit/pablodawson/gaussians.ply --skin --max_frames 46 --output output/animated
python rendering/render_gaussians.py --input output/animated/gaussians
```

The frames can have any size too, and are cropped to the subject. All of them are used without
`--max_frames`, which takes time and memory with a long video; `--stride 2` keeps one in two. At
least 16 are needed.

If the first frame was picked with `--start_frame`, give the same one here. The Gaussians keep
their colors and nothing new appears: wrinkles, light and expressions stay those of the first
frame.

### The face

ActionMeshV2 moves the asset with 128 nodes, of which a head seen in full length gets fewer than
ten: it turns by the wrong angle, the jaw lags behind the forehead, and the mouth does not move.
`--face` gives the head to facial landmarks of the video instead, the body staying with the
nodes and the neck bending between the two (a collar stays with the body):

```bash
pip install mediapipe
python inference/video_to_4d.py --input video.mp4 --matting birefnet --representation gaussians \
  --asset output/orbit/pablodawson/gaussians.ply --skin --face --max_frames 46 --output output/animated
```

- The landmarks are placed on the splat from renders around its head. In the video, those that
  expressions leave in place (forehead, eyes, nose) give the rotation of the head; the lips and
  the chin then give six movements: the jaw opens, each lip moves, the mouth widens, smiles or
  goes to a side.
- The face may be hidden in the first frame, e.g. of a person seen from behind, as long as the
  splat has one, on any side, and the video shows it later. The camera of the first frame is then
  found by matching a render of the splat to it, which needs the same framing in both (a person
  cut by the edge of the video but whole on the splat is off by some more degrees). The face of
  such a splat is a guess of the orbit model: it will not look like the one in the video. If you
  can, rather start from a frame that shows it (`--start_frame`).
- Where the face is hidden or close to profile, the nodes move the head, corrected as in the
  frames around. The longer it stays so, the less exact.
- The mouth needs pixels: its movements fade out as the outer corners of the eyes get from 50 to
  25 pixels apart in the video, and below that only the head turns. The video is read at its own
  resolution: a sharper one helps. Nor can the mouth be read close to profile (more than 50
  degrees): it goes from what was seen before to what is seen after.
- The gaze, the eyelids and the eyebrows do not move, and there is nothing inside the mouth. A
  first frame with the lips slightly apart is better: a closed mouth has no opening to widen.
  And with the eyes open: if it falls in a blink, they stay closed (`--start_frame`).
- The log gives the number of frames where the face was seen, and the first of them. Without a
  face on the splat or in the video, the option is ignored, with a warning.
