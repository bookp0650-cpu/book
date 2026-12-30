"""Independent saved-image SIFT evidence to supplement OCR; no absence inferred from failure."""
from pathlib import Path
import cv2,numpy as np,pandas as pd,json
P=Path(__file__).resolve().parent
inv=pd.read_csv(P/'image_inventory.csv',dtype={'experiment_id':str})
ocr=pd.read_csv(P/'ocr_assignments.csv',dtype={'experiment_id':str})
cv2.setNumThreads(2)
cv2.setRNGSeed(0)
sift=cv2.SIFT_create(nfeatures=12000,contrastThreshold=.025)
ref=inv[inv.experiment_id=='002'].iloc[0]
im=cv2.imread(ref.rgb_path,0);kp,des=sift.detectAndCompute(im,None)
z=np.load(ref.mask_path)['masks'];refpoints=np.array([k.pt for k in kp],dtype=np.float32)
templates={}
for _,r in ocr[ocr.experiment_id=='002'].iterrows():
 m=z[int(r.mask_name.split('_')[1])-1];inside=m[np.round(refpoints[:,1]).astype(int),np.round(refpoints[:,0]).astype(int)]
 idx=np.where(inside)[0];templates[r.book_id]=idx
out=[]
for _,r in inv.iterrows():
 im=cv2.imread(r.rgb_path,0);k2,d2=sift.detectAndCompute(im,None);pts=np.array([k.pt for k in k2],dtype=np.float32)
 flann=cv2.FlannBasedMatcher(dict(algorithm=1,trees=5),dict(checks=100))
 pairs=flann.knnMatch(des,d2,k=2);good={m.queryIdx:m.trainIdx for m,n in pairs if m.distance<.70*n.distance}
 for bid,idx in templates.items():
  srcidx=[i for i in idx if i in good];dstidx=[good[i] for i in srcidx];n=len(srcidx);nin=0;cx=cy=None;span=None
  if n>=4:
   H,ms=cv2.findHomography(refpoints[srcidx],pts[dstidx],cv2.RANSAC,3.0,maxIters=3000,confidence=.995)
   if ms is not None:
    goodmask=ms.ravel().astype(bool);nin=int(sum(goodmask));pp=pts[np.array(dstidx)[goodmask]]
    if nin:cx,cy=np.median(pp,axis=0).tolist();span=float(np.ptp(pp[:,1]))
  strong=nin>=8 and nin/max(n,1)>=.45 and span is not None and span>=60
  out.append(dict(experiment_id=r.experiment_id,book_id=bid,template_experiment='002',template_keypoints=len(idx),ratio_matches=n,
    ransac_inliers=nin,inlier_ratio=nin/max(n,1),matched_center_x=cx,matched_center_y=cy,vertical_span_px=span,
    visual_match_strong=strong,note='SIFT absence is not book absence'))
 print(r.experiment_id,sum(x['visual_match_strong'] for x in out[-26:]),flush=True)
pd.DataFrame(out).to_csv(P/'visual_feature_matches.csv',index=False,encoding='utf-8-sig')
