# the bat and the ball: their known shapes, with the colors of the video
import torch,numpy as np,cv2
from scipy.spatial.transform import Rotation as R
from actionmeshv2.representations.gaussians.gaussians import Gaussians,save_ply
from look import view
C0=.28209479;rng=np.random.default_rng(0)
def save(name,x,n,col,s):
    a=np.cross(n,np.where(abs(n[:,[0]])<.9,[[1,0,0]],[[0,1,0]]));a/=np.linalg.norm(a,axis=1,keepdims=True)
    q=R.from_matrix(np.stack([a,np.cross(n,a),n],2)).as_quat()[:,[3,0,1,2]];t=lambda v:torch.tensor(np.asarray(v),dtype=torch.float32)
    G=Gaussians(t(x),t(q),t(np.tile([s,s,s*.25],(len(x),1))),torch.full((len(x),),.98),t((col-.5)/C0)[:,None]);save_ply(G,f'/w/{name}.ply');return G.to('cuda')
def sphere(n):
    i=np.arange(n)+.5;z=1-2*i/n;p=np.pi*(1+5**.5)*i;r=np.sqrt(1-z*z);return np.c_[r*np.cos(p),r*np.sin(p),z]
u=np.linspace(0,2*np.pi,4000);a=.44   # the seam of a baseball
seam=np.c_[np.cos(np.pi/2-(np.pi/2-a)*np.cos(u))*0,u*0,u*0]
th=np.pi/2-(np.pi/2-a)*np.cos(u);ph=u/2+a*np.sin(2*u);seam=np.c_[np.sin(th)*np.cos(ph),np.sin(th)*np.sin(ph),np.cos(th)];seam=np.r_[seam,seam]
u2=np.linspace(0,4*np.pi,8000);th=np.pi/2-(np.pi/2-a)*np.cos(u2);ph=u2/2+a*np.sin(2*u2);seam=np.c_[np.sin(th)*np.cos(ph),np.sin(th)*np.sin(ph),np.cos(th)]
from scipy.spatial import cKDTree as KD
n=sphere(30000);d=KD(seam).query(n)[0];leather=np.array([.62,.55,.47]);red=np.array([.42,.22,.18]);w=np.exp(-(d/.05)**2)[:,None]
B=save('ball',n*.5,n,leather*(1-w)+red*w,.0075)
# along the bat, in m: distance from the knob, radius
K=np.array([[0,.004],[.003,.02],[.012,.0245],[.02,.02],[.032,.0135],[.1,.012],[.3,.0125],[.4,.0155],[.47,.0205],[.55,.027],[.63,.0315],[.7,.033],[.81,.032],[.832,.028],[.84,.004]])
z=np.linspace(0,.84,3000);r=np.interp(z,K[:,0],K[:,1]);cum=np.cumsum(r);cum/=cum[-1];N=60000;zz=np.interp((np.arange(N)+.5)/N,cum,z);rr=np.interp(zz,K[:,0],K[:,1]);dr=np.gradient(r,z)[np.searchsorted(z,zz).clip(0,2999)]
p=np.pi*(1+5**.5)*np.arange(N);x=np.c_[rr*np.cos(p),rr*np.sin(p),zz];nn=np.c_[np.cos(p),np.sin(p),-dr];nn/=np.linalg.norm(nn,axis=1,keepdims=True)
dark,ring,wood=np.array([.2,.17,.18]),np.array([.66,.6,.55]),np.array([.64,.43,.27]);col=np.where(zz[:,None]<.435,dark,np.where(zz[:,None]<.46,ring,wood));col=np.where(zz[:,None]>.825,wood*.55,col)
x[:,2]-=.42;A=save('bat',x,nn,col,.0022)
import dataclasses as D
A2=A.transformed(torch.from_numpy(np.block([[R.from_euler('x',90,degrees=True).as_matrix(),np.zeros((3,1))],[np.zeros((1,3)),np.ones((1,1))]])))
cv2.imwrite('/w/see_props.jpg',np.hstack([view(A2,0)]+[view(B,k) for k in(0,60,120,180)]));print('PROPS-DONE')
