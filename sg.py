# Everything after ActionMeshV2, on its saved result; the rotations found at every frame against the true long axis.
import sys,glob,json,pickle,os,logging,time;sys.path.insert(0,'/w')
from pano import *
import actionmeshv2.scene as S,actionmeshv2.representations.gaussians.tracking as TK
from actionmeshv2.video import load_frames
from actionmeshv2.representations.gaussians.gaussians import load_ply
from actionmeshv2.representations.gaussians.representation import GaussiansAnimation
logging.basicConfig(format='%(message)s');logging.getLogger('actionmeshv2').setLevel(20)
OUT=sys.argv[1];CA=sys.argv[2] if len(sys.argv)>2 else None
fr=load_frames('/w/in/rgb',0,1,None);mk=lambda n:[np.asarray(i)[...,:3].max(2)>127 for i in load_frames('/w/in/'+n,0,1,None)]
main=[load_ply(f) for f in sorted(glob.glob('/w/out1/person/gaussians/*.ply'))];A=object.__new__(GaussiansAnimation);A.frames=main;A.save=lambda d:None
class Fake:
    device='cuda'
    def animate(self,c,a):return A
Bj=json.load(open('/w/assets/ball.json'));P=json.load(open('/w/assets/person.json'));T=json.load(open('/w/truth.json'));aa=np.array(Bj['rot'])@np.array(T['axis'][72-F0])
_l,_r=TK._look,TK._release
def look(g,scale,first,start,frames,cam,hid,length):
    f=f'{CA}.sights.pkl'
    if CA and os.path.exists(f):s=pickle.load(open(f,'rb'))
    else:
        t=time.time();s=_l(g,scale,first,start,frames,cam,hid,length);print('looked %.0f s'%(time.time()-t))
        if CA:pickle.dump(s,open(f,'wb'))
    ax=cam.viewmat[:3,:3]
    for i,q in enumerate(s):
        if q is None:print(i,None);continue
        ta=np.array(T['axis'][i])@np.array(P['rot']).T;v=np.degrees(np.arccos(np.abs(np.einsum('nij,j->ni',q.rotations,aa)@ax@ta).clip(0,1)))
        print(i,'share %.2f'%q.share,'costs',(q.costs*1000).round(2).tolist(),'axis off',v.round().astype(int).tolist(),'end-on %d'%np.degrees(np.arccos(abs((ax@ta)[2]))))
    return s
TK._look=look
mo=TK.match_object if hasattr(TK,'match_object') else None
if CA and os.path.exists(CA+'.place.pkl'):
    pc,pl=pickle.load(open(CA+'.place.pkl','rb'));S.match_camera=lambda *a,**k:pc;S.match_object=lambda *a,**k:pl
else:
    a1,a2=S.match_camera,S.match_object;box={}
    def f1(*a,**k):box['c']=a1(*a,**k);return box['c']
    def f2(*a,**k):
        box['p']=a2(*a,**k)
        if CA:pickle.dump((box['c'],box['p']),open(CA+'.place.pkl','wb'))
        return box['p']
    S.match_camera,S.match_object=f1,f2
sc=S.animate_scene(Fake(),fr,'/w/assets/person.ply',mk('person'),[S.SceneObject('ball',S.load_object('/w/assets/ball.ply'),mk('ball'),None)],63.8)
sc.save(OUT);t=sc.tracks[0];print('gravity m/s2 %.2f'%(t.gravity*900/P['scale']))
