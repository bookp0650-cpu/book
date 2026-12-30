from pathlib import Path
import cv2,csv,numpy as np
O=Path(__file__).resolve().parent
rs=list(csv.DictReader((O/'all_51_attempts.csv').open(encoding='utf-8-sig')))
keys=[r['attempt_key'] for r in rs if r['book_index']=='9']+['current_024_A1','current_019_A1','current_001_A1','current_039_A1']
for phase in ['recognition','00_start','99_final']:
 tiles=[]
 for key in keys:
  im=cv2.imread(str(O/'images'/f'{key}_{phase}_edge_crop.png'));im=cv2.resize(im,(330,540));cv2.rectangle(im,(0,0),(330,22),(0,0,0),-1);cv2.putText(im,key,(5,17),0,.5,(255,255,255),1);tiles.append(im)
 for group in range(2):
  z=tiles[group*7:group*7+7];cv2.imwrite(str(O/'images'/f'review_{phase}_{group}.jpg'),cv2.hconcat(z))
