# Motion blur: does it help to remove it first?

Experimental. [RawMoment](https://github.com/script-Yang/rawmoment) redraws a blurred picture as a sharp one.
`inference/deblur_video.py` makes a copy of a video with it, to give to the rest instead of the video.

**In short:** worth trying if a video is badly blurred (shutter open for 1/30 s, fast arms) and
`scene_to_4d.py` runs without `--body`. Not before SAM 3D Body, whose hands it did not improve. Not on
sharp videos, where it does harm.

## What it does

RawMoment restores RAW pictures, as a sensor measures them: one color per pixel, darker, with noise. A
video has none of this left. It was trained on RAW pictures made from the frames of videos, so the same
is done here (`actionmeshv2/deblur.py`), with the least noise that it knows. Then:

- it only looks around the subjects (`--masks`), in squares of 1024 pixels;
- slow changes of color are those of the video, as a generated picture may have another tint;
- only what moves by 3 pixels or more while the shutter is open is taken from it (`--everywhere`: all).
  The motion of a small fast thing, such as a thrown ball, is not found: use `--everywhere` for it;
- all frames get the same noise, to flicker less. Each is still redrawn without the others.

```bash
# In an environment of its own: it needs PyTorch >= 2.9 and transformers 5, the rest transformers 4
git clone https://github.com/script-Yang/rawmoment && cd rawmoment
pip install git+https://github.com/huggingface/diffusers.git && pip install -e .
hf download Qwen/Qwen-Image-2.1 --local-dir pretrained_models/Qwen-Image-2.1 \
  --include 'vae/*' --include 'transformer/*' --include 'scheduler/*'
hf download yscript/RawMoment --local-dir weights --include '512/*' --include '1024/*'

# From this repository
PYTHONPATH=. python inference/deblur_video.py --input video.mp4 --masks masks/character \
  --rawmoment ../rawmoment --output frames_sharp
```

It takes 17 GiB of GPU memory at most, so a card of 24 GB is enough: on an RTX 4090, 8 s for each square of 1024 pixels (often
one per frame), and some 40 s more for each video. The two parts of the model take turns on the GPU, once each way for the whole video;
the one that waits is in the memory of the computer (about 16 GB). The result is the same, pixel for pixel, as when both stay there
(checked with squares of 512 pixels: with 1024, that does not fit on this card). With `--size 512`, it takes 15 GiB and 2 s
for each square, but was further from the truth on the frames tried.

The tests below were made before this, on an A40: 13 to 19 s per frame, and 30 GB.

## The test

The throw of `examples/throw` (46 frames, 1920 x 1080, the thrower 7.6 m away), with a shutter that is
closed at once (sharp), open for 1/60 s, or 1/30 s: 8 or 16 moments of each frame, added as light. What
is true is known. The thrower alone is measured: his splat is made from a sharp orbit in all cases, and the
masks are those of SAM 2 in each video. "NAFNet" is a deblurrer of ordinary pictures (trained on REDS).

![Hands](hands.jpg)

The yellow points are where RTMW sees the joints, with their mean error.

### Shutter open for 1/30 s

| | Sharp | Blurred | NAFNet | RawMoment, everywhere | RawMoment, what moves |
|---|---|---|---|---|---|
| **Pictures** | | | | | |
| Where it is blurred, PSNR (more is better) | | 22.2 | 24.0 | 23.8 | 23.8 |
| Around the subjects, LPIPS (less is better) | 0 | 0.077 | 0.088 | 0.066 | 0.048 |
| Flicker of the error where nothing moves, of 255 | 0 | 3.7 | 3.7 | 5.0 | 3.8 |
| Mask of the ball by SAM 2, overlap | 95% | 71% | 75% | 86% | 82% |
| **Motion of the thrower, `scene_to_4d.py`** (seeds) | 5 | 5 | 5 | 5 | 3 |
| Throwing hand off by | 10.9 cm | 13.4 cm | 14.5 cm | 11.1 cm | 11.7 cm |
| Other hand | 9.6 cm | 10.7 cm | 10.2 cm | 9.7 cm | 9.6 cm |
| Arms | 6.2 cm | 6.8 cm | 6.8 cm | 6.3 cm | 6.6 cm |
| Trunk, head and legs | 3.4 cm | 3.4 cm | 3.3 cm | 3.4 cm | 3.6 cm |
| How much the throwing hand shakes | 2.6 cm | 4.3 cm | 4.3 cm | 2.7 cm | 2.9 cm |
| **RTMW**, joints of the hands, mean | 2.0 cm | 5.8 cm | 7.0 cm | 2.5 cm | 2.5 cm |
| the same, median frame | 1.7 cm | 2.3 cm | 2.5 cm | 2.3 cm | 2.2 cm |
| **MediaPipe**, hands found within 4 cm | 67% | 29% | 36% | 48% | 47% |
| **SAM 3D Body**, sure of a hand | 85% | 59% | 43% | 64% | 63% |
| Joints of the hands from the wrist | 3.3 cm | 4.4 cm | 4.5 cm | 4.9 cm | 4.8 cm |
| The same joints in the picture | 3.5 cm | 4.7 cm | 4.8 cm | 4.7 cm | 4.7 cm |

The hands of the motion are measured at the median of their Gaussians in each frame. This was chosen after a first
look at the averages, which mostly show something else: with some seeds, a part of a hand is tied to the wrong limb, in
almost all the videos, the sharp one included. These averages (throwing hand, seeds 0 to 2) are 18.5 cm sharp, 20.8 blurred,
18.8 with RawMoment, and 17.5 with NAFNet, whose hands are not torn with these seeds.

### Shutter open for 1/60 s (3 seeds)

| | Sharp (5 seeds) | Blurred | RawMoment, everywhere | RawMoment, what moves |
|---|---|---|---|---|
| Around the subjects, LPIPS | 0 | 0.056 | 0.059 | 0.041 |
| Throwing hand off by | 10.9 cm | 11.9 cm | 12.8 cm | |
| Other hand | 9.6 cm | 9.7 cm | 9.3 cm | |
| How much the throwing hand shakes | 2.6 cm | 3.3 cm | 2.6 cm | |
| RTMW, joints of the hands | 2.0 cm | 2.7 cm | 2.2 cm | 2.2 cm |
| SAM 3D Body, sure of a hand | 85% | 67% | 63% | 65% |
| Joints of the hands from the wrist | 3.3 cm | 4.2 cm | 4.3 cm | 4.2 cm |

## What it tells

- **The motion of ActionMeshV2** loses little to blur, as it sees each frame in 224 x 224 pixels: nothing on the
  trunk, 2.5 cm on the hand that throws. RawMoment gives almost all of this back at 1/30 s, with each of the 5
  seeds, and the hand trembles less. At 1/60 s only the trembling improves.
- **RTMW and MediaPipe** gain. For RTMW it is a few frames where the blurred hand was lost altogether (up to 108 cm
  off, 10 cm at worst after); the median frame hardly changes.
- **SAM 3D Body** does not. Blur does cost it (4.4 cm instead of 3.3), but it is not given back: over the frames,
  the difference is between 0 and +0.8 cm, that is as good at best. The likely reason is that the fingers are redrawn
  to look right, not to be where they were.
- **With `--body`** and these bodies (`--keep_hands`, 2 seeds), the throwing hand is 8.0 and 9.9 cm off blurred, 9.2 and 10.8
  with RawMoment, 4.8 sharp (1 seed). So a sharp video would help a lot, this one does not. The other hand
  cannot be judged: it is 30 to 60 cm off in all, the sharp video included, as the hand of the splat is not found.
- **On a sharp video** it does harm if used everywhere: SAM 3D Body is sure of 74% of the hands instead of 85%, and
  they are 3.8 cm off instead of 3.3.
- **More steps are worse**: on 3 frames, where it is blurred, 24.8 dB on average with 5 steps, 24.2 with 10. The
  40 of the paper, on one of them: 23.4, against 25.1 with 5.
- It **invents**: in one frame, the blurred ball got something like the snout of an animal. Do not make a splat, or paint
  hands, from its pictures without looking at them.

**Real clips.** There is no truth for them. By eye, the high-five, the dribble and the tango of the main README have hardly
any motion blur, so there is little to gain. On the tango (80 frames) MediaPipe finds 85% of the hands before and after (what moves; 82%
everywhere), and RTMW is as sure. On 32 frames of [a man who boxes](https://www.pexels.com/video/8612185/), whose hands
are a bit blurred, RawMoment changes almost nothing: 59% before and after with MediaPipe, and SAM 3D Body is sure of all of them.

Not measured: the ball in 3D (its tracking failed on this render, the sharp one included), new hands painted from restored
pictures, two people, and a real clip with heavy blur.

A better use of the GPU time is a faster shutter when filming (1/250 s or less).

`results.json` has the numbers, by seed. To run it again, in this order: `examples/throw/render.py THROW --steps 16
--width 1920` (Blender), `frames.py`, `orbit/fit_splat.py` on `orbit_person`, `masks.py`, `restore.py`, `hands.py`, `body.py`,
`scenes.py`, `measure.py`, `table.py`; `real.py` for real clips.
