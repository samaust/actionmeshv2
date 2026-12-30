import torch,numpy as np,cv2,os,json
from sam2.build_sam import build_sam2_video_predictor_hf as B
m=B('facebook/sam2.1-hiera-large');T,H,W=90,1680,1200;out=np.zeros((2,T,H,W),bool)
# object 0 the batter, 1 the bat: frame, points in it, points out of it
P={0:[(0,[(632,1159),(695,1313),(586,1054),(505,1160)],[(704,1063)]),(24,[(640,1200),(660,1400),(550,1100)],[(356,1370)]),(34,[(619,1183),(680,1350),(560,1070)],[(801,1051)]),(45,[(600,1200),(740,1090),(560,1060)],[(523,1148)]),(60,[(580,1200),(760,1165)],[(361,1366)]),(82,[(420,1200),(330,1480),(560,1500)],[(274,1552)])],
 1:[(0,[(704,1063),(664,1086)],[(632,1159),(586,1054)]),(8,[(701,1073)],[(632,1159)]),(15,[(700,1070)],[(600,1120)]),(20,[(643,1121)],[(600,1150),(560,1060)]),(24,[(356,1370),(444,1307)],[(413,1301),(500,1270)]),(28,[(522,1192)],[(560,1230)]),(30,[(717,1105),(667,1142)],[(630,1160)]),(34,[(801,1051),(746,1063)],[(715,1080)]),(40,[(720,1055)],[(757,1070),(640,1050)]),(45,[(698,1065),(523,1148)],[(560,1140)]),(49,[(495,1172)],[(560,1150)]),(52,[(483,1202)],[(560,1200)]),(54,[(431,1244)],[]),(57,[(402,1295),(369,1322)],[]),(60,[(361,1366),(305,1404)],[]),(64,[(326,1475)],[]),(68,[(312,1567)],[]),(75,[(290,1552)],[(370,1560)]),(82,[(274,1552)],[(330,1560)])]}
if os.path.exists('/w/more.json'):
    for o,l in json.load(open('/w/more.json')).items():
        o=int(o);new={a[0] for a in l};P[o]=[a for a in P[o] if a[0] not in new]+[tuple(a) for a in l]
with torch.inference_mode(),torch.autocast('cuda',torch.bfloat16):
    s=m.init_state('/w/jpg',offload_video_to_cpu=True)
    for o,l in P.items():
        for t,a,b in l:m.add_new_points_or_box(s,t,o,points=np.array(a+b,np.float32),labels=np.array([1]*len(a)+[0]*len(b),np.int32))
    for t,ids,l in m.propagate_in_video(s,start_frame_idx=0):
        for i,o in enumerate(ids):out[o,t]=(l[i,0]>0).cpu().numpy()
out[0]&=~out[1]
for k,n in enumerate(('m_batter','m_bat')):
    os.makedirs('/w/'+n,exist_ok=True)
    for t in range(T):
        if k==0:   # the largest pieces only
            c,l,q,_=cv2.connectedComponentsWithStats(out[k,t].astype(np.uint8));out[k,t]=np.isin(l,[i for i in range(1,c) if q[i,4]>400])
        cv2.imwrite(f'/w/{n}/{t:05d}.png',out[k,t]*np.uint8(255))
print('areas bat',out[1].sum((1,2)).tolist());print('areas batter',out[0].sum((1,2)).tolist())
R=[]
for t in range(0,T,3):
    f=cv2.imread(f'/w/frames/{t:05d}.png');f=np.clip(f*1.3,0,255);b=cv2.imread(f'/w/m_ball/{t:05d}.png',0)>127
    for q,c in((out[0,t],(0,160,0)),(out[1,t],(255,0,255)),(b,(0,255,255))):f[q]=f[q]*.45+np.array(c)*.55
    f=f[900:1680,50:900].astype(np.uint8);f=cv2.resize(f,None,fx=.38,fy=.38,interpolation=3);cv2.putText(f,str(t),(4,18),0,.6,(255,255,255),2);R.append(f)
cv2.imwrite('/w/see_masks.jpg',np.vstack([np.hstack(R[i:i+6]) for i in range(0,30,6)]),[1,82]);print('MASKS-DONE')
