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

| | [pablodawson](https://huggingface.co/pablodawson/MiniMax-H3-360-Orbit-LoRA) | [MATLOWAI](https://huggingface.co/MATLOWAI/MiniMax-H3-ORB360-CardSpin) |
|---|---|---|
| LoRA file | `minimax_h3_flf2v_lora_v1` | `minimax_h3_orb360_step1500` (not the `cardspin` ones) |
| Model | H3 **FL2VA**, pruned | H3 **Ref2VA** |
| Picture | as first and last frame | as the reference |
| Size | 768 x 768 | the one of its sizes that shows the subject largest, e.g. 832 x 1024 |
| Frames, steps | 73, 28 | 124, 20 |
| Trained on | people | objects |

The folder gets one picture per LoRA (`pablodawson.png`, `matlowai.png`), a text file with the
settings and the prompt of each, and `photo.png`, for step 3.

## 2. The orbits

In ComfyUI, with [orbit_pablodawson.json](comfyui/orbit_pablodawson.json) and
[orbit_matlowai.json](comfyui/orbit_matlowai.json): the official workflows of H3, with the LoRA,
sizes, frames and steps set. On a rented GPU (24 GB or more),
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
- **`compare.jpg`**: for each orbit, its pictures above the Gaussians, whole then head. The PSNR
  does not measure the likeness: an orbit can be perfectly frozen with another person's face.
- `turntable.mp4`, in each folder, goes around the splat.

`photo.png` is the subject at the full size of the video. It is one more view, with more detail
than the orbit has, and gives the orbit its colors.

The cameras come from COLMAP, background included. If it fails (plain backdrop), the orbit is
taken as a regular circle; `--cameras circle` does so directly.

## 4. Animation

```bash
python inference/video_to_4d.py --input video.mp4 --matting birefnet --representation gaussians \
  --asset output/orbit/matlowai/gaussians.ply --skin --output output/animated
python rendering/render_gaussians.py --input output/animated/gaussians
```

If the first frame was picked with `--start_frame`, give the same one here. The Gaussians keep
their colors and nothing new appears: wrinkles, light and expressions stay those of the first
frame.
