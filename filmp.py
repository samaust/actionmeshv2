import sys,glob,json,subprocess;sys.path.insert(0,'/w')
from pano import *
from PIL import ImageDraw,ImageFont
from actionmeshv2.representations.gaussians import matching as M
from actionmeshv2.representations.gaussians.gaussians import load_ply
D,OT=sys.argv[1],int(sys.argv[2]);j=json.load(open(D+'/scene.json'));cam=M.Camera(np.array(j['world_to_camera']),np.array(j['intrinsics']));P=json.load(open('/w/assets/person.json'));Rp,sp,op=np.array(P['rot']),P['scale'],np.array(P['origin'])
S=sorted(glob.glob(D+'/scene/*.ply'));G=sorted(glob.glob('/w/mer/gaussians/*.ply'));NP=len(load_ply('/w/assets/person.ply').positions);A=np.array(j['objects']['ball']['asset_to_scene']);T=json.load(open('/w/truth.json'));B=json.load(open('/w/assets/ball.json'))
# the merged asset: where its ball goes
mid=B['scale']*np.array(B['rot'])@(np.array(T['ball'][72-F0])-np.array(B['origin']));c0=A[0][:3,:3]@mid+A[0][:3,3];e=[];st=[]
ref=load_ply(G[0]).positions[NP:].double().numpy();cl=np.argsort(np.linalg.norm(ref-c0,axis=1));
for i,f in enumerate(G):
    x=load_ply(f).positions[NP:].double().numpy();a,b=ref.mean(0),x.mean(0);u,s,v=np.linalg.svd((x-b).T@(ref-a));q=u@np.diag([1,1,np.sign(np.linalg.det(u@v))])@v;c=q@(c0-a)+b;e.append(np.linalg.norm(c@Rp/sp+op-np.array(T['ball'][i]))*100);st.append(np.sqrt((((ref-a)@q.T+b-x)**2).sum(1).mean())/sp*100)
print('merged: place cm held %.0f (max %.0f) flight %.0f (max %.0f); torn by cm %.1f in flight'%(np.mean(e[:27]),max(e[:27]),np.mean(e[27:]),max(e[27:]),np.mean(st[27:])))
r=E[OT][:3,:3]@Rp.T;v2=np.eye(4);v2[:3,:3]=r;v2[:3,3]=sp*(E[OT][:3,:3]@op+E[OT][:3,3]);H=1.5;w,h=960,540
def shot(g,v,k):
    k=np.diag([H,H,1])@k;c=M.Camera(v,k);o=[M.render(g.to('cuda'),v,c.cropped((x,0,540),540),540)[0] for x in (0,420)];return np.concatenate([o[0][:,:480],o[1][:,60:]],1)
F=ImageFont.load_default(30);sets=[('/w/A',[('Input video (one fixed camera)',lambda t:np.asarray(img(VID,F0+t).resize((w,h),Image.LANCZOS))),('Separate assets',lambda t:shot(load_ply(S[t]),cam.viewmat,cam.intrinsics)),('One merged asset',lambda t:shot(load_ply(G[t]),cam.viewmat,cam.intrinsics))]),('/w/B',[('Another real camera, not given to the program',lambda t:np.asarray(img(OT,F0+t).resize((w,h),Image.LANCZOS))),('The 4D scene, seen from there',lambda t:shot(load_ply(S[t]),v2,K[OT]))])]
for out,rows in sets:
    n=len(rows);base=Image.new('RGB',(w,n*(h+50)),'white');d=ImageDraw.Draw(base)
    for i,(l,_) in enumerate(rows):d.text((w//2,10+i*(h+50)),l,font=F,fill='black',anchor='mt')
    base=np.asarray(base).copy();p=subprocess.Popen(f'ffmpeg -y -loglevel error -f rawvideo -pix_fmt rgb24 -s {w}x{n*(h+50)} -r 15 -i - -vf tpad=stop_mode=clone:stop_duration=0.8 -c:v libx264 -crf 21 -pix_fmt yuv420p -movflags +faststart {out}.mp4'.split(),stdin=-1);st=[]
    for t in range(N):
        o=base.copy()
        for i,(_,f) in enumerate(rows):o[i*(h+50)+50:(i+1)*(h+50)]=f(t)
        p.stdin.write(o.tobytes())
        if t in (0,14,26,29,34,42):st.append(o[::2,::2])
    p.stdin.close();p.wait();Image.fromarray(np.concatenate([np.concatenate(st[:3],1),np.concatenate(st[3:],1)])).save(out+'.jpg',quality=80)
print('FILM-DONE')
