import sys,os,json,numpy as np
from PIL import Image,ImageDraw
R='/w/pano/data/football/';t=int(sys.argv[1]);S=(320,180);cams=sorted(map(int,os.listdir(R+'ims')))
o=Image.new('RGB',(6*S[0],-(-len(cams)//6)*S[1]))
for i,c in enumerate(cams):
    m=Image.open(R+f'ims/{c}/{t:06d}.jpg').resize(S);ImageDraw.Draw(m).text((4,2),f'cam {c}',fill='red');o.paste(m,((i%6)*S[0],i//6*S[1]))
o.save(sys.argv[2],quality=80)
