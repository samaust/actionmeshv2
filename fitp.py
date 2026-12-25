# Splat of the person (frame 38) or the ball (a frame in the air), from the fixed cameras but the one of the video.
import sys,os,json;sys.path.insert(0,'/w')
from pano import *
import torch
from scipy.ndimage import binary_dilation as dil
from scipy.spatial.transform import Rotation as Ro
from actionmeshv2.orbit import training as T
from actionmeshv2.orbit.cameras import Scene,View
from actionmeshv2.representations.gaussians.gaussians import Gaussians,save_ply
who,t,OUT=sys.argv[1],int(sys.argv[2]),sys.argv[3];top,ITER=(120000,9000) if who=='person' else (16000,5000)
V,W=[],[]
X0=np.array([-1.18,-.85,.98]) if who=='person' else np.array(json.load(open('/w/truth.json'))['ball'][t-F0])
for c in [VID]+sorted(set(K)-{VID}):
    f=f'/w/masks/{c}.npz'
    if not os.path.exists(f):continue
    z=np.load(f);me,no=z[who][t-F0],z['ball' if who=='person' else 'person'][t-F0]
    if who=='person':  # the ball he holds is fitted with him, then taken away
        bw=np.array(json.load(open('/w/truth.json'))['ball'][t-F0]);(q,),(e,)=proj(c,bw);yy,xx=np.mgrid[:360,:640];no=no&(np.hypot(xx-q[0],yy-q[1])<.19*K[c][0,0]/max(e,.2));me=me|no
    (uv,),(d,)=proj(c,X0);exp=(K[c][0,0]/d)**2*(.42 if who=='person' else .031)  # its area, about
    if me.sum()<.12*exp or me.sum()>2.2*exp or d<.3:
        print('cam',c,'left out: area %.2f of the one expected'%(me.sum()/exp));continue
    if who=='ball':
        yx=np.argwhere(me).mean(0)[::-1]
        if np.linalg.norm(yx-uv)>8 or me[[0,-1]].any() or me[:,[0,-1]].any():print('cam',c,'left out');continue
    sf=R+f'seg/{c}/{t:06d}.png';seg=np.asarray(Image.open(sf)) if os.path.exists(sf) else np.zeros((360,640),'u1');seg=(seg if seg.ndim==2 else seg[...,0])>0
    # Unknown: behind the other object, or behind another man (what moves and is not one of the two)
    un=(dil(no,iterations=2)&~me) if who=='ball' else np.zeros_like(me)
    if who=='person':
        big=dil(seg&~dil(me|no,iterations=6),iterations=2);un|=big&~me
    V.append(View(np.asarray(img(c,t)),(me*255).astype('u1'),E[c].copy(),K[c].copy(),frame=len(V)));V[-1].cam=c;V[-1].un=un;V[-1].held=no
print(len(V),'views',[v.cam for v in V])
# in the frame of the asset: Y up, 1 unit high, the camera of the video on the side of +Z
up=np.array([0,-1.,0]);fr=C[VID]-X0;fr-=(fr@up)*up;fr/=np.linalg.norm(fr);Rm=np.stack([np.cross(up,fr),up,fr])
rng=np.random.default_rng(0);lo,hi=X0-1.1,X0+1.1
if who=='ball':lo,hi=X0-.25,X0+.25
def votes(P):
    yes=np.zeros(len(P));n=np.zeros(len(P))
    for v in V[1:]:
        p,d=v.project(P);x,y=np.floor(p.T).astype(int);ins=(x>=0)&(x<640)&(y>=0)&(y<360)&(d>.1);i=np.flatnonzero(ins);a=v.mask[y[i],x[i]]>127;u=v.un[y[i],x[i]];yes[i]+=a&~u;n[i]+=~u
    return yes/np.maximum(n,1),n
def known(P,views,least=3):  # really seen on it, in enough pictures
    yes=np.zeros(len(P))
    for v in views:
        p,d=v.project(P);x,y=np.floor(p.T).clip(-1,1e6).astype(int);i=np.flatnonzero((x>=0)&(x<640)&(y>=0)&(y<360)&(d>.1));yes[i]+=(v.mask[y[i],x[i]]>127)&~v.un[y[i],x[i]]
    return yes>=least
for k in range(3):
    P=rng.uniform(lo,hi,(900000,3));s,n=votes(P);P=P[(s>=.93)&(n>=6)];P=P;lo,hi=P.min(0)-.03,P.max(0)+.03
print('volume',len(P),'box',P.min(0).round(2),P.max(0).round(2))
Q=P@Rm.T;a,b=np.quantile(Q,.001,axis=0),np.quantile(Q,.999,axis=0);s=1/(b-a)[1] if who=='person' else 1/(b-a).max();o=Rm.T@((a+b)/2)

scene=Scene([v for v in V],np.zeros((0,3)),len(V)).moved(Rm,s,o)
for v,w in zip(scene.views,V):v.un,v.cam,v.held=w.un,w.cam,w.held
hull=s*(P-o)@Rm.T;json.dump(dict(rot=Rm.tolist(),scale=s,origin=o.tolist()),open(OUT+'.json','w'))
cfg=T.TrainingConfig(iterations=ITER,max_gaussians=top,initial_gaussians=min(top//2,40000),camera_lr=2e-4);dev='cuda';torch.manual_seed(0)
_sv=View.sees_subject
def sees(self,p):  # unknown pixels, and those out of the picture, do not count against
    q,d=self.project(p);x,y=np.floor(q.T).clip(-1,1e6).astype(int);ins=(x>=0)&(x<640)&(y>=0)&(y<360)&(d>0);r=np.ones(len(p),bool);r[ins]=(self.mask[y[ins],x[ins]]>127)|self.un[y[ins],x[ins]];return r
View.sees_subject=sees
cr=[];
for v in scene.views:
    k=T._Crop(v,dev);x,y,w,h=T.cv2.boundingRect((v.mask>127).astype('u1'));pad=int(.08*max(w,h))+1;x0,y0=max(0,x-pad),max(0,y-pad);k.ok=torch.from_numpy(~v.un[y0:y0+k.height,x0:x0+k.width]).to(dev)[...,None];cr.append(k)
tr=np.arange(1,len(cr));model=T._Model(scene,hull,cfg,dev);cams=T._Cameras(scene,np.array([0]),cfg,dev);gain=torch.zeros(len(cr),3,device=dev,requires_grad=True);go=torch.optim.Adam([gain],lr=3e-3);order=[]
for step in range(ITER):
    if not order:order=list(rng.permutation(tr))
    i=int(order.pop());c=cr[i];dc=.01**(step/ITER);g=model.gaussians();col,al=T.render(g,cams.viewmat(i),c.intrinsics,c.width,c.height)
    bg=torch.rand(3,device=dev);im=col*(gain[i]-gain[1:].mean(0)).exp()+(1-al)*bg;tg=c.rgb+(1-c.mask)*bg;im=torch.where(c.ok,im,tg)
    loss=.8*(im-tg).abs().mean()+.2*(1-T._ssim(im,tg))+.01*g.opacities.mean()+.01*g.scales.mean();loss.backward();model.step(dc);cams.step(dc);go.step();go.zero_grad()
    if step and step%100==0 and step<.8*ITER:
        with torch.no_grad():model.parameters['opacities'][torch.from_numpy(~known(model.parameters['positions'].detach().double().cpu().numpy(),scene.views[1:])).to(dev)]=-9.
        model.revise()
    if step%1500==0:print(step,'%.4f'%loss.item(),len(model),flush=True)
with torch.no_grad():
    g=T._clean(model.gaussians(),scene,cfg);kk=torch.from_numpy(known(g.positions.double().cpu().numpy(),scene.views[1:])).to(dev);
    if who=='person':
        P=g.positions.double().cpu().numpy();a=np.zeros(len(P));n=np.zeros(len(P))
        for v in scene.views[1:]:
            if v.held.sum()<60:continue
            p,d=v.project(P);x,y=np.floor(p.T).clip(-1,1e6).astype(int);i=np.flatnonzero((x>=0)&(x<640)&(y>=0)&(y<360)&(d>0));h=dil(v.held);a[i]+=h[y[i],x[i]];n[i]+=1
        off=a/np.maximum(n,1)>.55;print('on the ball',off.sum());kk&=torch.from_numpy(~off).to(dev)
    g=Gaussians(g.positions[kk],g.rotations[kk],g.scales[kk],g.opacities[kk],g.colors[kk]);
    c=cr[0];col,al=T.render(g,cams.viewmat(0),c.intrinsics,c.width,c.height)
    m=(c.mask>.5)&c.ok;w=(m*al).squeeze(-1);k=(w[...,None]*col*c.rgb).sum((0,1))/(w[...,None]*col**2).sum((0,1));print('light of the camera of the video',k.tolist())
    er=((col*k+1-al-(c.rgb+1-c.mask))**2).mean(-1)[m[...,0]].mean();print('seen from the camera kept out: %.1f dB, outlines %.3f'%(-10*torch.log10(er),((al>.5)&(c.mask>.5)&c.ok).sum()/(((al>.5)|(c.mask>.5))&c.ok).sum()))
    g.colors=((g.colors*T.SH_C0+.5)*k-.5)/T.SH_C0;save_ply(g.to('cpu'),OUT+'.ply');print(len(g.positions),'Gaussians; cameras moved by',cams.moves.abs().max().item(),'gains',gain.exp().min().item(),gain.exp().max().item())
    out=[]
    for i in range(len(cr)):
        c=cr[i];col,al=T.render(g,cams.viewmat(i),c.intrinsics,c.width,c.height);f=(gain[i]-gain[0]).exp() if i else 1;a=torch.cat([c.rgb+1-c.mask,(col+1-al)]).clamp(0,1);a=Image.fromarray((a*255).byte().cpu().numpy());a.thumbnail((190,540));q=Image.new('RGB',(192,540),'white');q.paste(a);out.append(np.asarray(q))
    while len(out)%10:out.append(np.full_like(out[0],255))
    Image.fromarray(np.concatenate([np.concatenate(out[i:i+10],1) for i in range(0,len(out),10)])).save(OUT+'.jpg',quality=85)
print('FIT-DONE',who)
