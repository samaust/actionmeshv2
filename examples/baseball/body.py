import sys,os
C='/w/ComfyUI';sys.path.insert(0,C);os.chdir(C);use=sys.argv[1:];sys.argv=['x','--fp32-unet']
p=C+'/comfy/ldm/sam3d_body/model/model.py';s=open(p).read();k='        body_pose = pose_output["mhr"]["body_pose"][\n'
if 'SURE' not in s:
    assert s.count(k)==1;s=s.replace(k,'        SURE.append(valid_angle[..., 0].cpu())\n'+k)
    s=s.replace('\nclass SAM3DBody(','\nSURE = []\n\n\nclass SAM3DBody(',1);assert 'SURE = []' in s;open(p,'w').write(s)
import comfy.options;comfy.options.enable_args_parsing()
import torch,numpy as np,cv2,json;torch.set_grad_enabled(False)
import comfy.ldm.sam3d_body.model.model as mm, comfy_extras.nodes_sam3d_body as N
from comfy.ldm.sam3.tracker import pack_masks
fov=2*np.degrees(np.arctan(840/4870));T=90;Z=(2400,3360)
M=np.stack([[cv2.imread(f'/w/m_{p}/{t:05d}.png',0)>127 for t in range(T)] for p in('batter','bat')])
def look(p,gray,masks=True):
    mm.SURE.clear();R=[]
    for a in range(0,T,10):
        im=[]
        for t in range(a,min(a+10,T)):
            f=cv2.resize(cv2.imread(f'/w/frames/{t:05d}.png')[:,:,::-1],Z,interpolation=cv2.INTER_CUBIC)
            if gray:
                o=cv2.resize((M[1-p,t]&~M[p,t]).astype(np.uint8),Z,interpolation=1)>0;f=f.copy();f[o]=128
            im.append(f)
        im=torch.from_numpy(np.stack(im)).float()/255;m=torch.from_numpy(M[p,a:a+10])
        if masks:kw=dict(track_data={'packed_masks':pack_masks(m[:,None])})
        else:
            q=[]
            for x in m.numpy():
                y,z=np.nonzero(x);q.append([dict(x=float(z.min()*3),y=float(y.min()*3),width=float(np.ptp(z)*3+3),height=float(np.ptp(y)*3+3))])
            kw=dict(bboxes=q)
        R+=[f[0] for f in N.SAM3DBody_Predict.execute(model,im,fov=float(fov),batch_size=10,**kw).args[0]['frames']]
    return R,torch.cat(mm.SURE).numpy()
model=N.SAM3DBody_Loader.execute('sam_3d_body_dinov3_bf16.safetensors').args[0]
rig=model.model.head_pose.mhr;n=lambda x:x.detach().float().cpu().numpy()
par=n(rig.skel_joint_parents).astype(int);W=np.zeros((18439,127),np.float32);np.add.at(W,(n(rig.lbs_vert_indices).astype(int),n(rig.lbs_skin_indices).astype(int)),n(rig.lbs_skin_weights))
def below(j):
    o=[]
    for i in range(127):
        k=i
        while k>0 and k!=j:k=par[k]
        if k==j:o.append(i)
    return o
bones=W.argmax(1);arms=W[:,below(39)+below(75)].sum(1).clip(0,1);print('points of arms',(arms>.5).sum(),'parents',par[:5])
for p in(0,):
    for masks in(True,):
        A,sa=look(p,0,masks);G,sg=look(p,1,masks);print('person',p,'masks',masks,'sure (left, right)',sa.mean(0).round(2),'other in gray',sg.mean(0).round(2),flush=True)
        V=lambda R:np.stack([r['pred_vertices']+r['pred_cam_t'] for r in R]);Q=lambda R:np.stack([r['pred_joint_coords']+r['pred_cam_t'] for r in R])
        v,j=V(A),Q(A);sure=np.zeros((T,127),bool);s=sa
        if sg.mean()>sa.mean():
            s=sg;v2,j2=V(G),Q(G)
            for h in(42,78):
                w=W[:,below(h)].sum(1)[None,:,None];v=v+w*(v2-j2[:,[h]]+j[:,[h]]-v)
        for i,h in((0,78),(1,42)):sure[:,below(h)]=s[:,[i]]
        f=float(np.ravel(A[0]['focal_length'])[0])/2
        np.savez('/w/body.npz',vertices=v.astype(np.float32),faces=n(torch.as_tensor(np.asarray(model.model.head_pose.faces_np()).astype(np.int64))).astype(np.uint32),arms=arms,focals=np.full(T,f),center=np.array([600.,840.]),bones=bones,parents=par,sure=sure)
print('focal',f,'BODY-DONE')

# seen on the pictures
R=[]
for t in range(0,T,6):
    im=np.clip(cv2.imread(f'/w/frames/{t:05d}.png')*1.3,0,255).astype(np.uint8);q=v[t];u=q[:,:2]/q[:,2:]*f+np.array([600,840.])
    for (a,b),k in zip(u[::4],arms[::4]):
        if 0<a<1200 and 0<b<1680:im[int(b),int(a)]=(0,255,255) if k>.5 else (255,255,0)
    im=im[980:1660,100:900];R.append(cv2.resize(im,None,fx=.5,fy=.5,interpolation=3));cv2.putText(R[-1],str(t),(4,18),0,.6,(255,255,255),2)
cv2.imwrite('/w/see_body.jpg',np.vstack([np.hstack(R[i:i+5]) for i in range(0,15,5)]),[1,82]);print('depth m',v[:,:,2].mean(1).round(2)[::10],'height',np.ptp(v[45,:,1]))
