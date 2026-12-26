#!/bin/bash
# Get a rented GPU ready to make both orbits: models, LoRAs, and workflows with their prompts.
# In the terminal of a pod that runs ComfyUI (65 GB of downloads: give it a 100 GB disk):
#
#   curl -sL https://raw.githubusercontent.com/samaust/actionmeshv2/orbit-splats/orbit/comfyui/setup.sh | bash
#
# Set COMFYUI to the folder of ComfyUI if it is not found.
set -euo pipefail

main() {  # read whole before it runs: the script itself comes through a pipe
FROM=${FROM:-https://raw.githubusercontent.com/samaust/actionmeshv2/orbit-splats/orbit/comfyui}
if [ -z "${COMFYUI:-}" ]; then
  main=$(find /workspace /root /opt /home -maxdepth 5 -path "*ComfyUI/main.py" 2>/dev/null | head -1 || true)
  [ -n "$main" ] || { echo "ComfyUI not found: run again with COMFYUI=/its/folder" >&2; exit 1; }
  COMFYUI=$(dirname "$main")
fi
echo "ComfyUI: $COMFYUI"
command -v hf >/dev/null || python3 -m pip install -q -U huggingface_hub

hf download Comfy-Org/MiniMax-H3 --local-dir "$COMFYUI/models" \
  diffusion_models/minimax_h3_fl2va_pruned_int8_convrot.safetensors \
  diffusion_models/minimax_h3_ref2va_pruned_int8_convrot.safetensors \
  text_encoders/qwen3vl_32b_minimax_h3_nvfp4_awq.safetensors \
  vae/minimax_h3_video_vae_int8_convrot.safetensors \
  vae/minimax_h3_audio_vae_fp32.safetensors \
  latent_upscale_models/minimax_h3_latent_upscaler_3d_v1_bf16.safetensors
hf download pablodawson/MiniMax-H3-360-Orbit-LoRA minimax_h3_flf2v_lora_v1.safetensors \
  --local-dir "$COMFYUI/models/loras"
hf download MATLOWAI/MiniMax-H3-ORB360-CardSpin minimax_h3_orb360_step1500.safetensors \
  --local-dir "$COMFYUI/models/loras"

# The prompts come from the pages of the LoRAs, to be used word for word.
work=$(mktemp -d)
hf download pablodawson/MiniMax-H3-360-Orbit-LoRA README.md --local-dir "$work/pablodawson"
hf download MATLOWAI/MiniMax-H3-ORB360-CardSpin prompts/orbit_realscene_caption.txt \
  --local-dir "$work/matlowai"
for name in pablodawson matlowai matlowai_author; do
  curl -fsSL "$FROM/orbit_$name.json" -o "$work/orbit_$name.json"
done
python3 - "$work" "$COMFYUI/user/default/workflows" <<'PY'
import json, os, sys

work, output = sys.argv[1:]
with open(f"{work}/pablodawson/README.md", encoding="utf-8") as file:
    section = file.read().split("## Prompt", 1)[1]
with open(f"{work}/matlowai/prompts/orbit_realscene_caption.txt", encoding="utf-8") as file:
    caption = file.read().strip()
# Its times are for 124 frames: a third of the turn at each. The same thirds for 73.
same = caption
for old, new in (
    ("1.708333 seconds (zero-based frame 41)", "1.000000 seconds (zero-based frame 24)"),
    ("3.416667 seconds (zero-based frame 82)", "2.000000 seconds (zero-based frame 48)"),
    ("5.125000 seconds (zero-based frame 123)", "3.000000 seconds (zero-based frame 72)"),
):
    if old not in same:
        sys.exit(f"the prompt of MATLOWAI changed: no {old!r} in it")
    same = same.replace(old, new)
prompts = {
    "pablodawson": section.split("```text", 1)[1].split("```", 1)[0].strip(),
    "matlowai": same,
    "matlowai_author": caption,
}


def fill(value, prompt):
    """The workflow with the prompt in place of its placeholder."""
    if isinstance(value, dict):
        return {key: fill(item, prompt) for key, item in value.items()}
    if isinstance(value, list):
        return [fill(item, prompt) for item in value]
    is_placeholder = isinstance(value, str) and value.startswith("PASTE THE PROMPT")
    return prompt if is_placeholder else value


os.makedirs(output, exist_ok=True)
for name, prompt in prompts.items():
    with open(f"{work}/orbit_{name}.json", encoding="utf-8") as file:
        workflow = fill(json.load(file), prompt)
    with open(f"{output}/orbit_{name}.json", "w", encoding="utf-8") as file:
        json.dump(workflow, file)
PY
echo "Ready: reload ComfyUI and open the orbit_... workflows."
}

main </dev/null
