import sys,torch,numpy as np,cv2;sys.path.insert(0,'/w/am/third_party/TripoSplat')
from PIL import Image
from huggingface_hub import snapshot_download as S
from triposplat import TripoSplatPipeline as P
from actionmeshv2.representations.gaussians.gaussians import load_ply
from look import view
w=S('VAST-AI/TripoSplat')+'/'
pipe=P(ckpt_path=w+'diffusion_models/triposplat_fp16.safetensors',decoder_path=w+'vae/triposplat_vae_decoder_fp16.safetensors',dinov3_path=w+'clip_vision/dino_v3_vit_h.safetensors',flux2_vae_encoder_path=w+'vae/flux2-vae.safetensors',rmbg_path=w+'background_removal/birefnet.safetensors',device='cuda')
rows=[]
for a in sys.argv[1:]:
    t,seed,k,name=a.split(':');t,seed,k=int(t),int(seed),int(k)
    f=cv2.imread(f'/w/frames/{t:05d}.png')[:,:,::-1];m=cv2.imread(f'/w/m_batter/{t:05d}.png',0)
    m=cv2.erode(m,np.ones((k,k),np.uint8));m=cv2.GaussianBlur(m,(0,0),1.2)
    g,pre=pipe.run(Image.fromarray(np.dstack([f,m])),seed=seed,num_gaussians=262144);g.save_ply(f'/w/{name}.ply',transform=(np.array([[0,0,1],[0,-1,0],[1,0,0.]])@np.array(g._DEFAULT_TRANSFORM,float)).tolist())
    G=load_ply(f'/w/{name}.ply').to('cuda');x=G.positions;print(name,len(x),x.min(0)[0].tolist(),x.max(0)[0].tolist())
    rows.append(np.hstack([cv2.resize(np.array(pre)[:,:,::-1],(400,400))]+[view(G,d) for d in(0,90,180,270)]))
cv2.imwrite('/w/see_splats.jpg',np.vstack(rows),[1,88]);print('SPLATS-DONE')
