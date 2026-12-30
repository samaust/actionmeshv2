import cv2,numpy as np,os,json
D=json.load(open('/w/data.json'));c=cv2.VideoCapture('/w/clip.mp4');W,H=1200,1680
for d in('frames','jpg','m_ball'):os.makedirs('/w/'+d,exist_ok=True)
for i in range(113):
    f=c.read()[1];t=i-23
    if t<0:continue
    o=cv2.warpPerspective(f,np.array(D['H'][t]).reshape(3,3),(W,H),flags=cv2.INTER_LANCZOS4)
    cv2.imwrite(f'/w/frames/{t:05d}.png',o);cv2.imwrite(f'/w/jpg/{t:05d}.jpg',o,[1,97])
    m=np.zeros((H,W),np.uint8);b=D['ball'].get(str(t))
    if b:
        cv2.circle(m,(round(b[0]*16),round(b[1]*16)),round(b[2]*16),255,-1,cv2.LINE_AA,4);m=np.uint8(m>127)*255
    cv2.imwrite(f'/w/m_ball/{t:05d}.png',m)
print('PREP-DONE',f.shape)
