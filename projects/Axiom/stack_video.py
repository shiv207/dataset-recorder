"""Compare the first two actual Isaac recordings in a shared three-block layout."""
import cv2,json
import numpy as np
from .audit import P

folder=P/"runs/stack-8110000-5-three"
rows=json.loads((folder/"8110000.json").read_bytes())["rows"][:2]
clips=[sorted((folder/f"clip{i}").glob("*.jpg")) for i in range(2)]
frames=max(map(len,clips))+12
path=folder/"stack.mp4"
video=cv2.VideoWriter(str(path),cv2.VideoWriter_fourcc(*"mp4v"),10,(1104,672))
for t in range(frames):
    canvas=np.full((672,1104,3),(35,25,16),np.uint8)
    def label(s,x,y,size=.68):
        cv2.putText(canvas,s,(x,y),cv2.FONT_HERSHEY_SIMPLEX,size,(230,240,235),2,cv2.LINE_AA)
    label("AXIOM   /   ISAAC SIM      |      SAME SCENE, REVERSED INSTRUCTIONS",24,36,.76)
    for i,(row,clip) in enumerate(zip(rows,clips)):
        x=24+544*i
        label(row["instruction"],x,83,.64)
        im=cv2.imread(str(clip[min(t,len(clip)-1)]))
        canvas[102:614,x:x+512]=cv2.resize(im,(512,512))
        label(f"{(t+1)/10:.1f} s" if t<len(clip) else ("Stack verified" if row["success"] else "Failed"),x,649)
    video.write(canvas)
video.release()
cap=cv2.VideoCapture(str(path))
assert cap.isOpened() and sum(1 for _ in range(frames) if cap.read()[0])==frames
cap.release()
cv2.imwrite(str(folder/"result.jpg"),canvas)
print(path,frames)
