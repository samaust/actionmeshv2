# how well each splat matches its frame, turned about the vertical; the best turn is kept
import sys,numpy as np,cv2,torch
from PIL import Image
from actionmeshv2.representations.gaussians.gaussians import load_ply,save_ply
from actionmeshv2.representations.gaussians.matching import match_camera
from look import draw
fov=float(2*np.degrees(np.arctan(600/4870)));S=[]
for a in sys.argv[1:]:
    n,t,*D=a.split(':');t=int(t);f=cv2.imread(f'/w/frames/{t:05d}.png')[:,:,::-1];M=cv2.imread(f'/w/m_batter/{t:05d}.png',0);H=cv2.imread(f'/w/m_bat/{t:05d}.png',0)>127;best=(0,)
    for d in map(int,D):
        c,s=np.cos(np.radians(d)),np.sin(np.radians(d));R=np.eye(4);R[:3,:3]=[[c,0,s],[0,1,0],[-s,0,c]]
        G=load_ply(f'/w/raw/{n}.ply').transformed(torch.from_numpy(R));C,o=match_camera(G.to('cuda'),Image.fromarray(np.dstack([f,M])),H,fov)
        z=float((C.viewmat[:3,:3]@G.positions.mean(0).cpu().double().numpy()+C.viewmat[:3,3])[2]);print(n,'yaw',d,f'overlap {o:.3f} depth {z:.3f} units per px {z/4870:.6f}',flush=True)
        if o>best[0]:best=(o,d,G,C,z)
    o,d,G,C,z=best;save_ply(G,f'/w/{n}.ply');print(n,'KEPT',d,o,'bat size',.84*350*z/4870,'ball size',.0735*350*z/4870)
    G=G.to('cuda');im=draw(G.positions,G.rotations,G.scales,G.opacities,G.colors,C.viewmat,C.intrinsics,1200,1680)[0];S.append(np.hstack([f[950:1680,150:900,::-1],im[950:1680,150:900]]))
cv2.imwrite('/w/see_yaw.jpg',cv2.resize(np.vstack(S),None,fx=.6,fy=.6,interpolation=3),[1,85]);print('YAW-DONE')
