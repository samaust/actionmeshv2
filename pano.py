import json,numpy as np
from PIL import Image
R='/w/pano/data/football/';F0,N=38,46;VID=18
K,E={},{}
for f in ('train','test'):
    m=json.load(open(R+f+'_meta.json'))
    for i,c in enumerate(m['cam_id'][0]):K[c]=np.array(m['k'][0][i]);E[c]=np.array(m['w2c'][0][i])
C={c:-e[:3,:3].T@e[:3,3] for c,e in E.items()}
def proj(c,X):
    q=np.atleast_2d(X)@E[c][:3,:3].T+E[c][:3,3];p=q@K[c].T;return p[:,:2]/p[:,2:],q[:,2]
def tri(o):
    A=[]
    for c,(u,v) in o.items():
        P=K[c]@E[c][:3];A+=[u*P[2]-P[0],v*P[2]-P[1]]
    A=np.array(A);A/=np.linalg.norm(A,axis=1,keepdims=True);X=np.linalg.svd(A)[2][-1];X=X[:3]/X[3]
    return X,{c:float(np.linalg.norm(proj(c,X)[0][0]-o[c]).round(1)) for c in o}
def img(c,t):return Image.open(R+f'ims/{c}/{t:06d}.jpg').convert('RGB')
