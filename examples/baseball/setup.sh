cd /w; export HF_HOME=/w/hf PIP_BREAK_SYSTEM_PACKAGES=1 PIP_ROOT_USER_ACTION=ignore SAM2_BUILD_CUDA=0 HF_HUB_ENABLE_HF_TRANSFER=0
curl -sfL -A Mozilla/5.0 -o clip.mp4 https://videos.pexels.com/video-files/5182773/5182773-uhd_3840_2160_25fps.mp4 && echo CLIP-OK
git clone -q --depth 1 -b main --recurse-submodules --shallow-submodules https://github.com/samaust/actionmeshv2.git am && echo REPO $(git -C am rev-parse --short HEAD)
git clone -q --depth 1 https://github.com/comfyanonymous/ComfyUI.git && echo COMFY-OK
pip install -q -U "huggingface_hub[cli]<1" 2>&1 | tail -2
D="python3 -c \"import sys;from huggingface_hub import snapshot_download as s;s(sys.argv[1],allow_patterns=sys.argv[2:] or None)\""
( eval $D facebook/ActionMeshV2 '"config.json"' '"gaussians/*"' '"motion_diffusion_model/*"'; echo DL1 ) &
( eval $D VAST-AI/TripoSplat; eval $D facebook/dinov2-large; echo DL2 ) &
( python3 -c "
from huggingface_hub import hf_hub_download as h
h('Comfy-Org/sam-3d-body','detection/sam_3d_body_dinov3_bf16.safetensors',local_dir='/w/ComfyUI/models')"; eval $D facebook/sam2.1-hiera-large; echo DL3 ) &
( python3 -m venv --system-site-packages cv && cv/bin/pip install -q -r ComfyUI/requirements.txt opencv-python-headless 2>&1 | tail -3; cv/bin/python -c "import torch;print('CV-READY',torch.__version__)" ) &
pip install -q -r am/requirements.txt OpenImageIO ninja 2>&1 | tail -3
pip install -q --no-deps -e am 2>&1 | tail -2
pip install -q --no-build-isolation git+https://github.com/facebookresearch/sam2.git 2>&1 | tail -3; echo sam2-ok
python3 -c "import torch;print('PY-READY',torch.__version__,torch.cuda.is_available())"
pip install -q gsplat --no-binary gsplat --no-build-isolation 2>&1 | tail -3
pip install -q diso --no-build-isolation 2>&1 | tail -3
python3 -c "import torch,gsplat;from gsplat import csrc;import actionmeshv2.pipeline;print('ALL-READY',torch.__version__)"
wait; echo SETUP-DONE
