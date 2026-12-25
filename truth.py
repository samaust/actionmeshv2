# Where the ball really is: seen by all the cameras but the one of the video. Its middle, its long axis, its length.
import sys,os,json;sys.path.insert(0,'/w')
from pano import *
Z={c:np.load(f'/w/masks/{c}.npz')['ball'] for c in sorted(K) if c!=VID and os.path.exists(f'/w/masks/{c}.npz')}
out=dict(ball=[],axis=[],views=[],err=[]);rng=np.random.default_rng(0);prev=np.array([-1.08,-1.14,.56])
for t in range(N):
    ob={}
    for c,z in Z.items():
        m=z[t];n=m.sum();(uv,),(d,)=proj(c,prev)
        if d<.2 or n<30:continue
        a=(K[c][0,0]/d)**2*.0315
        if not .72*a<n<1.9*a or m[[0,-1]].any() or m[:,[0,-1]].any():continue  # partly hidden, or wrong
        q=np.argwhere(m)[:,::-1]+.5;p=q.mean(0)
        if np.linalg.norm(p-uv)>.25*K[c][0,0]/d:continue
        ob[c]=(p,q,d)
    best=None
    ks=list(ob)
    for _ in range(200):  # the largest set that agrees
        if len(ks)<2:break
        i,j=rng.choice(ks,2,replace=False);X,_e=tri({i:ob[i][0],j:ob[j][0]});ok=[c for c in ks if np.linalg.norm(proj(c,X)[0][0]-ob[c][0])<.02*K[c][0,0]/ob[c][2]+1]
        if best is None or len(ok)>len(best):best=ok
    if best is None or len(best)<3:out['ball'].append(None);out['axis'].append(None);out['views'].append(0 if best is None else len(best));out['err'].append(None);continue
    X,e=tri({c:ob[c][0] for c in best});prev=X;A=[];w=[]
    for c in best:  # the long axis lies in the plane of the eye and the axis of the outline
        q=ob[c][1];l,v=np.linalg.eigh(np.cov(q.T));p0=q.mean(0);r0,r1=(np.linalg.solve(K[c]@E[c][:3,:3],np.append(p,1)) for p in (p0,p0+20*v[:,1]));nn=np.cross(r0,r1);A.append(nn/np.linalg.norm(nn));w.append(1-np.sqrt(l[0]/l[1]))
    A=np.array(A)*np.array(w)[:,None];ax=np.linalg.svd(A)[2][-1]
    if out['axis'] and out['axis'][-1] is not None and ax@out['axis'][-1]<0:ax=-ax
    out['ball'].append(X.tolist());out['axis'].append(ax.tolist());out['views'].append(len(best));out['err'].append(round(float(np.mean([e[c]*ob[c][2]/K[c][0,0] for c in best]))*100,2))
json.dump(out,open('/w/truth.json','w'));print('views',out['views']);print('disagreement cm',out['err'])
B=np.array([b if b else [np.nan]*3 for b in out['ball']]);v=np.diff(B,axis=0)*30;print('height',(-B[:,1]).round(2).tolist());print('speed',np.linalg.norm(v,axis=1).round(1).tolist())
f=np.array([i for i in range(30,45) if np.isfinite(B[i,0])]);q=np.polyfit(f/30,B[f],2);print('gravity from the flight',(2*q[0]).round(2),'fit off by cm',(np.linalg.norm(np.stack([np.polyval(q[:,k],f/30) for k in range(3)],1)-B[f],axis=1)*100).round(1).tolist())
