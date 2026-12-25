set -ex
export OMP_NUM_THREADS=6 MAX_JOBS=9 TORCH_CUDA_ARCH_LIST=8.6 HF_HOME=/w/hf
cd /w
git clone -q --recurse-submodules --depth 1 -b multi-object https://github.com/samaust/actionmeshv2 am
cd am
pip install -q --break-system-packages -r requirements.txt pycolmap
pip install -q --break-system-packages -e .
touch /w/PY-READY
pip install -q --break-system-packages diso --no-build-isolation
pip install -q --break-system-packages gsplat --no-binary gsplat --no-build-isolation
python3 -c 'import gsplat,torch;print(gsplat.__version__,torch.cuda.is_available())'
echo SETUP-DONE
