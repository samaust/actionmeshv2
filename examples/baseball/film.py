# films of the result and numbers against the video; use: film.py folder (as o/swing)
import sys,json,subprocess,numpy as np,cv2,torch
from scipy.spatial import cKDTree as KD
from actionmeshv2.representations.gaussians.gaussians import load_ply
from look import draw
O='/w/'+sys.argv[1];T=90;W,H=1200,1680;J=json.load(open(O+'/scene.json'));KK=np.array(J['intrinsics']);VV=np.array(J['world_to_cameras']);D=json.load(open('/w/data.json'))['ball']
ob=J['objects'];A={n:load_ply(f'{O}/{n}/asset.ply') for n in ob};M={n:np.array(ob[n]['asset_to_scene']) for n in ob}
G=[load_ply(f'{O}/scene/frame_{t:03d}.ply').to('cuda') for t in range(T)];N=sum(len(a.positions) for a in A.values());nb=len(G[0].positions)-N
mask=lambda n,t:cv2.imread(f'/w/m_{n}/{t:05d}.png',0)>127
def shot(t,V,K,w,h,sel=slice(None)):
    g=G[t];return draw(g.positions[sel],g.rotations[sel],g.scales[sel],g.opacities[sel],g.colors[sel],V,K,w,h)
px=lambda x,t:(lambda q:q[:,:2]/q[:,2:])((x@VV[t][:3,:3].T+VV[t][:3,3])@KK.T)
pos=lambda n,t:A[n].positions.numpy().astype(float)@M[n][t][:3,:3].T+M[n][t][:3,3]
# a unit in m: the bat is 0.84 m long
x=pos('bat',0);u=np.linalg.svd(x-x.mean(0),full_matrices=False)[2][0];m=.84/np.ptp(x@u);print('m per unit',round(m,4))
for n in ob:print(n,{k:ob[n][k] for k in('last_frame_held','bounces')},'held',[t for t in range(T) if ob[n]['held'][t]],'not seen',[t for t in range(T) if not ob[n]['seen'][t]])
I=[]
for t in range(T):
    al=shot(t,VV[t],KK,W,H,slice(0,nb))[1]>.5;v=mask('batter',t);free=~mask('bat',t);I.append((al&v).sum()/((al|v)&free).sum())
print(f'batter outline shared {100*np.mean(I):.1f}% worst {100*min(I):.1f} at {int(np.argmin(I))}')
bad=[]
for t in range(T):
    v=mask('bat',t);y,z=np.nonzero(v)
    if len(y)<150:bad.append((t,None));continue
    p=np.c_[z,y].astype(float);q=px(pos('bat',t),t);a=lambda s:np.linalg.svd(s-s.mean(0),full_matrices=False)[2][0]
    ang=np.degrees(np.arccos(min(1,abs(a(p)@a(q)))));im=np.zeros((H,W),bool);i=q.round().astype(int);i=i[(i>=0).all(1)&(i[:,0]<W)&(i[:,1]<H)];im[i[:,1],i[:,0]]=1
    bad.append((t,int(np.linalg.norm(p.mean(0)-q.mean(0))),int(ang),round(float((im&v).sum()/max(1,(im|v).sum())),2)))
print('bat: frame, middle off px, angle off deg, overlap',bad)
if 'ball' in M:bb=M['ball'][:,:3,3]
e=[]
for t in range(T if 'ball' in M else 0):
    b=D.get(str(t));p=px(bb[t][None],t)[0];g=KD(pos('bat',t)*m).query(bb[t]*m)[0]-.0367
    dep=(VV[t][:3,:3]@bb[t]+VV[t][:3,3])[2]*m
    if t<35 or t%10==0:e.append((t,int(np.linalg.norm(p-b[:2])) if b else None,round(float(dep),2),round(float(g),2)))
print('ball: frame, off px, depth m, gap to the bat m',e)
c0=G[24].positions[:nb].mean(0).cpu().numpy();print('batter depth m',round(float((VV[24][:3,:3]@c0+VV[24][:3,3])[2]*m),2),'lowest point of bat minus lowest of batter (m, + is below)',[(t,round(float(((pos('bat',t)@VV[t][1,:3]).max()-np.quantile(G[t].positions[:nb].cpu().numpy()@VV[t][1,:3],.999))*m),2)) for t in range(48,90,4)])
def turned(V,c,d):
    a,s=np.cos(np.radians(d)),np.sin(np.radians(d));R=np.array([[a,0,s],[0,1,0],[-s,0,a]]);U=np.eye(4);q=V[:3,:3]@c+V[:3,3];U[:3,:3]=R@V[:3,:3];U[:3,3]=R@(V[:3,3]-q)+q;return U
def lab(im,s):
    for c,b in(((40,40,40),3),((255,255,255),1)):cv2.putText(im,s,(8,22),0,.6,c,b,16)
    return im
def out(n,F,r):
    h,w=F[0].shape[:2];p=subprocess.Popen(f'ffmpeg -v error -y -f rawvideo -pix_fmt bgr24 -s {w}x{h} -r {r} -i - -c:v libx264 -crf 20 -preset slow -pix_fmt yuv420p -movflags +faststart {n}'.split(),stdin=subprocess.PIPE)
    for f in F:p.stdin.write(np.ascontiguousarray(f).tobytes())
    p.stdin.close();p.wait()
def crop(x0,y0,x1,y1,h):   # a camera that sees this part of the picture only
    k=h/(y1-y0);S=np.array([[k,0,-x0*k],[0,k,-y0*k],[0,0,1]]);return S,round((x1-x0)*k),h
S,w,h=crop(0,700,1200,1680,640);F=[];Z=[]
for t in range(T):
    v=np.clip(cv2.imread(f'/w/frames/{t:05d}.png')*1.25,0,255).astype(np.uint8)
    U=turned(VV[t],c0,75);q=U[:3,:3]@c0+U[:3,3];k=h/(3.2/m)*q[2];K2=np.array([[k,0,w*.5-q[0]/q[2]*k],[0,k,h*.5-q[1]/q[2]*k],[0,0,1]])
    F.append(np.hstack([lab(cv2.warpAffine(v,S[:2],(w,h),flags=cv2.INTER_AREA),f'video {t}'),lab(shot(t,VV[t],S@KK,w,h)[0],'result'),lab(shot(t,U,K2,w,h)[0],'result, from the side')]))
F=[f[:,:f.shape[1]//2*2] for f in F];out(O+'/swing.mp4',F,15);out(O+'/hit.mp4',F[14:34],4)
cv2.imwrite(O+'/swing.jpg',np.vstack([cv2.resize(F[t],None,fx=.55,fy=.55,interpolation=3) for t in(0,12,24,30,46,56,65,85)]),[1,84]);print('FILM-DONE')
