import sys;sys.path.insert(0,'/w')
from pano import *
from actionmeshv2.representations.gaussians import matching as M
from actionmeshv2.representations.gaussians.gaussians import load_ply
from actionmeshv2.scene import _moved
from scipy.ndimage import binary_erosion as er
D=sys.argv[1];j=json.load(open(D+'/scene.json'));cam=M.Camera(np.array(j['world_to_camera']),np.array(j['intrinsics']));A=np.array(j['objects']['ball']['asset_to_scene']);b=load_ply('/w/assets/ball.ply');T=json.load(open('/w/truth.json'));z=np.load('/w/masks/18.npz');R_=[]
for i in eval(sys.argv[3]):
    X=np.array(T['ball'][i]);a=np.array(T['axis'][i]);c=proj(VID,X)[0][0];s=64;x,y=c-s/2;im=img(VID,F0+i);k=lambda m:np.asarray(m.transform((190,190),Image.EXTENT,(x,y,x+s,y+s),Image.BICUBIC)).copy()
    t=k(im);bm,pm=(k(Image.fromarray((z[n][i]*255).astype('u1')))>127 for n in ('ball','person'))
    t2=t.copy();t2[bm&~er(bm,iterations=2)]=(255,0,0);t2[pm&~er(pm,iterations=2)]=(0,220,0)
    e=proj(VID,np.stack([X+.14*a,X-.14*a]))[0];e=((e-[x,y])/s*190);dd=__import__('PIL.ImageDraw',fromlist=['x']);q=Image.fromarray(t2);dd.Draw(q).line([tuple(e[0]),tuple(e[1])],fill=(255,255,0),width=2)
    re=M.render(_moved(b,A[i]).to('cuda'),cam.viewmat,cam.cropped((x,y,s),190),190)[0];R_.append(np.concatenate([t,np.asarray(q),re]))
while len(R_)%10:R_.append(np.full_like(R_[0],255))
Image.fromarray(np.concatenate([np.concatenate(R_[i:i+10],1) for i in range(0,len(R_),10)])).save(sys.argv[2],quality=85)
