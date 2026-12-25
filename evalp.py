import sys,json,glob;sys.path.insert(0,'/w')
from pano import *
from scipy.spatial.transform import Rotation as Ro
D=sys.argv[1];j=json.load(open(D+'/scene.json'));A=np.array(j['objects']['ball']['asset_to_scene']);P=json.load(open('/w/assets/person.json'));Bj=json.load(open('/w/assets/ball.json'));T=json.load(open('/w/truth.json'))
Rp,sp,op=np.array(P['rot']),P['scale'],np.array(P['origin']);Rb,sb,ob=np.array(Bj['rot']),Bj['scale'],np.array(Bj['origin'])
bc=np.array([b if b else [np.nan]*3 for b in T['ball']]);ax=np.array([b if b else [np.nan]*3 for b in T['axis']])
mid=sb*Rb@(bc[72-F0]-ob);aa=Rb@ax[72-F0]
X=np.einsum('tij,j->ti',A[:,:3,:3],mid)+A[:,:3,3];X=X@Rp/sp+op
Q=A[:,:3,:3]/np.linalg.norm(A[:,:3,0],axis=1)[:,None,None];U=np.einsum('tij,j->ti',Q,aa)@Rp
e=(X-bc)*100;n=np.linalg.norm(e,axis=1);ray=bc-C[VID];ray/=np.linalg.norm(ray,axis=1,keepdims=True);al=(e*ray).sum(1);cr=np.sqrt((n**2-al**2).clip(0))
an=np.degrees(np.arccos(np.abs((U*ax).sum(1)).clip(0,1)))
vm=np.array(j['world_to_camera']);c=(-vm[:3,:3].T@vm[:3,3])@Rp/sp+op;g=Rp.T@vm[:3,:3].T@E[VID][:3,:3];print('camera %.1f cm off, turned %.1f deg'%(np.linalg.norm(c-C[VID])*100,np.degrees(Ro.from_matrix(g).magnitude())))
print('ball size: scale %.3f of the true one'%(np.linalg.norm(A[0,:3,0])/(sp/sb)))
r=j['objects']['ball']['last_frame_held'];rel=27
f=lambda v:'held %.1f (max %.1f) | flight %.1f (max %.1f)'%(np.nanmean(v[:rel+1]),np.nanmax(v[:rel+1]),np.nanmean(v[rel+1:]),np.nanmax(v[rel+1:]))
print('released after',r,'(true about',rel,')');print('place cm ',f(n));print('  across ',f(cr));print('  depth  ',f(np.abs(al)));print('long axis deg',f(an))
print('cm',n.round().tolist());print('depth',al.round().tolist());print('deg',an.round().tolist());print('seen',''.join('x' if s else '.' for s in j['objects']['ball']['seen']))
json.dump(dict(cm=n.tolist(),depth=al.tolist(),deg=an.tolist()),open(D+'/eval.json','w'))
