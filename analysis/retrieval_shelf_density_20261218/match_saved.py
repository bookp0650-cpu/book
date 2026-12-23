"""Saved OCR/SAM only. No production imports, inference, service, camera or robot calls."""
from pathlib import Path
import json,csv,re,unicodedata
import numpy as np
import pandas as pd
from scipy.optimize import linear_sum_assignment
from rapidfuzz.fuzz import partial_ratio,ratio
from PIL import Image,ImageDraw,ImageFont

OUT=Path(__file__).resolve().parent
ROOT=OUT.parents[1]
DATA=ROOT/'captures/thesis/manip_100test_75mm_formal_A_restart_20261217_201515'
def load(p):return json.loads(p.read_text())
def norm(s):return re.sub(r'[^\w]','',unicodedata.normalize('NFKC',s).lower())
FONT=ImageFont.truetype('/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf',17)
SMALL=ImageFont.truetype('/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf',13)
books=[]
aliases=[['簡単実践ロボットシミュレーション','ロボットシミュレーション'],['ScanSnap'],['コンピューターがネットと出会ったら','コンピュータがネットと出会ったら'],['新版ロボットの力学と制御','ロボットの力学と制御'],['入門ベイズ統計'],['電気推進ロケット入門'],['よくわかる最新プラスチックの仕組みとはたらき','プラスチックの仕組みとはたらき'],['演習機械振動学'],['英語論文のミス100'],['人工知能概論'],['なぜあなたは論文が書けないのか'],['キーポイント線形代数','線形代数'],['機械学習入門'],['現代制御入門'],['ここから始める光学光の教科書','ここから始める光学','光の教科書'],['これで使える3DLiDAR技術','3DLiDAR技術'],['システム制御のための数学1','システム制御のための数学'],['ネットワーク最適化とアルゴリズム'],['CFD最前線'],['工業力学第4版','工業力学']]
extra_aliases=[['MATLABハンドブック','MATLAB最新ハンドブック'],['電子回路','電子回路の基本としくみ'],['自動制御再入門'],['機械系大学院への四力問題精選','四力問題精選'],['ベイズ統計学','これならわかるベイズ統計学'],['線形システム理論']]
master=load(OUT/'inputs/shelf_density_master_20261211.json')
for i,b in enumerate(master['books']):
 books.append(dict(book_id=f'B{i+1:02}',analysis_book_id=b['book_id'],title=b['title'],width_mm=b['width_mm'],isbn=b['isbn'],source='user supplied density JSON',aliases=(aliases+extra_aliases)[i]))
assert np.isclose(sum(b['width_mm'] for b in books[:20]),314.2)
assert np.isclose(sum(b['width_mm'] for b in books),423)
(OUT/'analysis_book_master.json').write_text(json.dumps(books,ensure_ascii=False,indent=2))
pd.DataFrame([{k:v for k,v in b.items() if k!='aliases'} for b in books]).to_csv(OUT/'book_master.csv',index=False,encoding='utf-8-sig')
rows=list(csv.DictReader((DATA/'attempts.csv').open()));first=[r for r in rows if r['attempt_id']=='1']
assert len(first)==100
results={r['trial_id']:r for r in csv.DictReader((DATA/'results.csv').open())}
allmatches=[]; inventory=[]; scenes={}
for r in first:
 tid=r['trial_id'];p=Path(r['capture_path']);scores=load(p/'similarity_scores.json')['scores'];z=np.load(p/'sam3_service_masks.npz');boxes=z['boxes'];masks=z['masks']
 M=np.zeros((26,len(scores)))
 for i,b in enumerate(books):
  for j,s in enumerate(scores):
   box=boxes[int(s['name'].split('_')[1])-1]
   if (box[0]+box[2])/2<250 or box[2]-box[0]>300:continue # outside left bookend or merged whole-shelf region
   texts=[norm(s.get(k,'')) for k in ['text_0deg','text_plus30','text_minus30']]
   # partial string similarity; short fragments incur a length penalty.
   M[i,j]=max((partial_ratio(norm(al),tx)*min(1,len(tx)/len(norm(al))) for al in b['aliases'] for tx in texts if tx),default=0)
 # One copy per title, one title per detected region; dummy unmatched options prevent forced assignment.
 ri,ci=linear_sum_assignment(-np.concatenate([M,np.full((26,26),55.0)],axis=1))
 assigned={}; assignments=[]
 for i,j in zip(ri,ci):
  b=books[i]
  if j>=len(scores):
   assignments.append(dict(experiment_id=tid,book_id=b['book_id'],title=b['title'],mask_name='',score=0,margin=0,status='unmatched',x=None,text=''));continue
  s=scores[j];k=int(s['name'].split('_')[1])-1;box=boxes[k];other=max(np.delete(M[:,j],i));margin=float(M[i,j]-other)
  status='ocr_strong' if M[i,j]>=72 and margin>=12 else 'ocr_review'
  ys,xs=np.where(masks[k]); cx=float(np.median(xs)); xline=float(np.median(xs[np.abs(ys-260)<5])) if np.any(np.abs(ys-260)<5) else cx
  row=dict(experiment_id=tid,book_id=b['book_id'],title=b['title'],mask_name=s['name'],score=float(M[i,j]),margin=margin,status=status,x=cx,x_at_y260=xline,
     x1=float(box[0]),y1=float(box[1]),x2=float(box[2]),y2=float(box[3]),text=' / '.join(s.get(t,'') for t in ['text_0deg','text_plus30','text_minus30']))
  assignments.append(row);assigned[k]=row
 allmatches.extend(assignments)
 scenes[tid]=assignments
 res=results[tid];raw=float(r['estimated_book_roll_deg']);geo=load(p/'sam3_refined_sam2_width_result.json')
 inventory.append(dict(experiment_id=tid,target_book=r['book_title'],target_book_id=f"B{int(r['book_index']):02}",attempt_id=1,
   rgb_path=str(p/'after_init_rgb.png'),depth_path=str(p/'after_init_depth.npy'),raw_depth_path=str(p/'after_init_depth_raw.npy'),
   ocr_path=str(p/'ocr_result.json'),mask_path=str(p/'sam3_service_masks.npz'),ocr_exists=True,masks_exist=True,mask_count=len(boxes),
   raw_pca_roll_deg=raw,target_book_tilt_deg=raw%180-90,final_success=int(res['manual_success']),attempt_count=int(res['attempt_count']),retry_count=int(res['retry_count']),
   first_attempt_success=int(int(res['manual_success'])==1 and int(res['attempt_count'])==1),
   strong_count=sum(x['status']=='ocr_strong' for x in assignments),matched_count=len(assigned),
   unresolved_book_ids=';'.join(x['book_id'] for x in assignments if x['status']!='ocr_strong'),
   timestamp=r['timestamp']))
 im=Image.open(p/'after_init_rgb.png').convert('RGB');dr=ImageDraw.Draw(im)
 for k,box in enumerate(boxes):
  a=assigned.get(k);col=(20,230,100) if a and a['status']=='ocr_strong' else (255,180,0) if a else (140,140,140)
  xy=tuple(float(v) for v in box);dr.rectangle(xy,outline=col,width=2)
  if a:
   x=(box[0]+box[2])/2;y=515+(k%3)*22
   dr.line((x,box[3],x,y),fill=col,width=1);label=a['book_id'];dr.rectangle((x-17,y,x+22,y+20),fill=(0,0,0));dr.text((x-16,y),label,font=SMALL,fill=col)
 dr.rectangle((0,610,1280,720),fill=(245,245,245))
 dr.text((10,617),f"Experiment {tid} / A1 / target B{int(r['book_index']):02} / tilt {raw%180-90:+.2f} deg / SAM regions {len(boxes)}",font=FONT,fill='black')
 dr.text((10,646),'OCR unresolved (NOT absent): '+', '.join(x['book_id'] for x in assignments if x['status']!='ocr_strong'),font=FONT,fill=(120,60,0))
 dr.text((10,676),'Green: strong OCR; orange: review; grey: unassigned region. Presence decisions follow visual review.',font=SMALL,fill='black')
 im.save(OUT/'verification_images'/f'{tid}_ocr_candidates.jpg',quality=92)
pd.DataFrame(allmatches).to_csv(OUT/'ocr_assignments.csv',index=False,encoding='utf-8-sig')
pd.DataFrame(inventory).to_csv(OUT/'image_inventory.csv',index=False,encoding='utf-8-sig')
for group in range(20):
 ids=[f'{i:03}' for i in range(5*group+1,5*group+6)]
 sheet=Image.new('RGB',(1280,5*600),(255,255,255))
 for y,tid in enumerate(ids):
  im=Image.open(OUT/'verification_images'/f'{tid}_ocr_candidates.jpg')
  # Keep full image width; omit floor below book spines, carry concise header.
  crop=im.crop((0,0,1280,580));sheet.paste(crop,(0,y*600+20));dr=ImageDraw.Draw(sheet)
  inv=inventory[int(tid)-1];dr.text((4,y*600),f"{tid} target {inv['target_book_id']} tilt {inv['target_book_tilt_deg']:+.2f}; unresolved {inv['unresolved_book_ids']}",font=FONT,fill='black')
 sheet.save(OUT/'verification_images'/f'contact_{group+1:02}.jpg',quality=95)
print(pd.DataFrame(inventory)[['experiment_id','matched_count','strong_count','unresolved_book_ids']].to_string(index=False))
