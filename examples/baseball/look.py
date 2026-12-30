import torch,numpy as np
from gsplat import rasterization
BG=torch.tensor([205,210,208.],device='cuda')/255
def draw(x,q,s,o,c,V,K,w,h):
    t=lambda a:torch.as_tensor(np.asarray(a),dtype=torch.float32,device='cuda')[None]
    im,al,_=rasterization(x.float(),q.float(),s.float(),o.float(),c.float(),t(V),t(K),w,h,sh_degree=int(c.shape[1]**.5)-1,near_plane=.01)
    im=im[0]+(1-al[0])*BG;return (im.clamp(0,1)*255).byte().cpu().numpy()[:,:,::-1].copy(),al[0,...,0].cpu().numpy()
def view(G,deg,w=400):
    m=G.positions.mean(0).cpu().numpy();a=np.radians(deg);e=np.array([np.sin(a),0,np.cos(a)]);R=np.stack([np.cross([0,-1,0],-e),[0,-1,0],-e]);V=np.eye(4);V[:3,:3]=R;V[:3,3]=-R@(m+3*e)
    return draw(G.positions,G.rotations,G.scales,G.opacities,G.colors,V,[[w*2.4,0,w/2],[0,w*2.4,w/2],[0,0,1]],w,w)[0]
