import os,sys,torch,numpy as np;sys.path.insert(0,'/w')
from pano import *
from transformers import Sam2VideoModel,Sam2VideoProcessor
BODY={k:tri(v) for k,v in dict(head={18:(550,105),23:(344,92),8:(60,165)},chest={18:(548,180),23:(346,165)},pelvis={18:(535,222),23:(345,195),8:(70,290)},thigh1={18:(538,270),23:(365,235)},thigh2={18:(518,255),23:(335,230)},foot1={18:(525,328),23:(371,278)},foot2={18:(512,293),23:(338,268)}).items()}
h,ch,pe=(BODY[k][0] for k in ('head','chest','pelvis'));BODY.update(neck=(.55*ch+.45*h,0),upper=(.8*ch+.2*h,0),belly=(.5*ch+.5*pe,0))
B38,b=tri({18:(478,157),23:(307,147),8:(70,230)});B72,a=tri({18:(342,111),3:(313,122),8:(213,145)});OTH,d=tri({18:(55,200),3:(76,195)})
for k,v in BODY.items():print(k,v[0].round(2),v[1])
print('ball38',B38.round(2),b,'ball72',B72.round(2),a,'other',OTH.round(2),d)
if len(sys.argv)<2:sys.exit()
def hid(c,X,axis,r):  # behind a vertical column?
    a,b=C[c][[0,2]],X[[0,2]];d=b-a;s=np.clip(((axis[[0,2]]-a)@d)/(d@d),0,1);return s<.97 and C[c][1]+s*(X[1]-C[c][1])>-1.85 and np.linalg.norm(a+s*d-axis[[0,2]])<r
def good(c,X):
    (u,),(z,)=proj(c,X);return z>.2 and 4<u[0]<636 and 4<u[1]<356
dev='cuda';mid='facebook/sam2.1-hiera-large';M=Sam2VideoModel.from_pretrained(mid,dtype=torch.bfloat16).to(dev).eval();P=Sam2VideoProcessor.from_pretrained(mid)
for c in map(int,sys.argv[2].split(",")):
    s=P.init_video_session(video=[img(c,F0+i) for i in range(N)],inference_device=dev,dtype=torch.bfloat16);ids=[]
    pos=[proj(c,x)[0][0] for x,_ in BODY.values() if good(c,x) and not hid(c,x,OTH,.33)];bv=good(c,B38) and not hid(c,B38,BODY['chest'][0],.2) and not hid(c,B38,OTH,.33)
    if len(pos)>1:
        neg=[proj(c,B38)[0][0]] if bv else []
        P.add_inputs_to_inference_session(s,frame_idx=0,obj_ids=1,input_points=[[[p.tolist() for p in pos+neg]]],input_labels=[[[1]*len(pos)+[0]*len(neg)]]);M(inference_session=s,frame_idx=0);ids.append(1)
    j=72-F0;fl=good(c,B72) and c!=14 and not hid(c,B72,OTH,.33) and not hid(c,B72,BODY['chest'][0],.3)
    for on,fi,X in ((bv,0,B38),(fl,j,B72)):
        if on:P.add_inputs_to_inference_session(s,frame_idx=fi,obj_ids=2,input_points=[[[proj(c,X)[0][0].tolist()]]],input_labels=[[[1]]]);M(inference_session=s,frame_idx=fi);ids.append(2)
    ids=sorted(set(ids));print('cam',c,'person points',len(pos),'ball at 38',bv,'at 72',fl,flush=True)
    if not ids:continue
    out=np.zeros((3,N,360,640),bool)
    with torch.inference_mode():
        for rev in (True,False):
            st=(j if not bv else 0) if rev else 0
            if rev and st==0:continue
            for o in M.propagate_in_video_iterator(s,start_frame_idx=st,reverse=rev):
                m=P.post_process_masks([o.pred_masks],original_sizes=[[360,640]],binarize=False)[0]
                for k,oid in enumerate(s.obj_ids):out[oid,o.frame_idx]=(m[k,0]>0).cpu().numpy()
    np.savez_compressed(f'/w/masks/{c}.npz',person=out[1],ball=out[2])
print('MASKS-DONE')
