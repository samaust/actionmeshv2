cd /w; bash setup.sh > setup.log 2>&1 & 
cd /w; bash data.sh > data.log 2>&1
set -e
export OMP_NUM_THREADS=4 HF_HOME=/w/hf HF_HUB_ENABLE_HF_TRANSFER=0
until [ -f /w/PY-READY ]; do sleep 2; done
mkdir -p masks assets; python3 masks.py run > masks.log 2>&1; python3 masks2.py run 0,2,5,10,12,13,14,15,20,21,22,27,28,29,30 > masks2.log 2>&1; python3 truth.py | tail -n 1; echo MASKS-OK
until grep -q SETUP-DONE /w/setup.log; do sleep 2; done
export OMP_NUM_THREADS=7
python3 fitp.py person 38 assets/person | grep "kept out\|DONE"; python3 fitp.py ball 72 assets/ball | grep "kept out\|DONE"
python3 - <<'P'
import sys,os;sys.path.insert(0,'/w')
from pano import *
z=np.load('/w/masks/18.npz')
for d in ('rgb','person','ball'):os.makedirs('/w/in/'+d,exist_ok=True)
for i in range(N):
    img(VID,F0+i).save(f'/w/in/rgb/{i:03d}.png')
    for d in ('person','ball'):Image.fromarray((z[d][i]*255).astype('u1')).convert('RGB').save(f'/w/in/{d}/{i:03d}.png')
P
cd /w/am; git log --oneline -1
python3 inference/scene_to_4d.py --input /w/in/rgb --asset /w/assets/person.ply --masks /w/in/person --object /w/assets/ball.ply /w/in/ball --fov 63.8 --output /w/fin > /w/fin.log 2>&1; grep "overlap\|Object\|rotations" /w/fin.log; echo "=== NEW"; python3 /w/evalp.py /w/fin; echo NEW-DONE
ln -sfn /w/fin /w/out1; git fetch -q --depth 1 origin 859e342cf5f13981b17b526348fe8b816b0bd1f1; git checkout -q 859e342cf5f13981b17b526348fe8b816b0bd1f1; echo "=== OLD"; python3 /w/sg.py /w/old > /w/old.log 2>&1; python3 /w/evalp.py /w/old; git checkout -q -; echo OLD-DONE
python3 /w/film2.py 11; python3 /w/cl.py /w/fin /w/cl.jpg '[0,3,5,7,9,11,13,15,17,18,20,22,24,25,26,27,30,34,40,45]'; echo ALL-DONE
