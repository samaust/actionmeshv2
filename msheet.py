import sys,os;sys.path.insert(0,'/w')
from pano import *
from PIL import ImageDraw
t=int(sys.argv[1]);S=(320,180);o=Image.new('RGB',(6*320,6*180))
for i,c in enumerate(sorted(K)):
    a=np.asarray(img(c,t)).copy();f=f'/w/masks/{c}.npz'
    if os.path.exists(f):
        z=np.load(f);p,b=z['person'][t-F0],z['ball'][t-F0];a[p]=a[p]//2+np.array([0,110,0],'u1');a[b]=a[b]//2+np.array([127,0,0],'u1')
    m=Image.fromarray(a).resize(S);ImageDraw.Draw(m).text((4,2),f'cam {c}',fill='blue');o.paste(m,((i%6)*320,i//6*180))
o.save(sys.argv[2],quality=80)
