"""Rebuild offline tables/figures from saved artifacts and explicit visual-review decisions.
Never imports production modules or writes outside this analysis directory.
"""
from pathlib import Path
import json, hashlib, csv, sys, platform
import numpy as np
import pandas as pd
import os
os.environ.setdefault('MPLCONFIGDIR','/tmp/retrieval_density_matplotlib')
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from PIL import Image,ImageDraw,ImageFont
P=Path(__file__).resolve().parent; ROOT=P.parents[1]
DATA=ROOT/'captures/thesis/manip_100test_75mm_formal_A_restart_20261217_201515'
def js(p):return json.loads(Path(p).read_text())
def save(df,name):df.to_csv(P/name,index=False,encoding='utf-8-sig',float_format='%.10g')
def read(name):return pd.read_csv(P/name,dtype={'experiment_id':str}).fillna('')
master=js(P/'inputs/shelf_density_master_20261211.json');books=master['books'];book={b['book_id']:b for b in books};ids=list(book);width={k:v['width_mm'] for k,v in book.items()};L=master['shelf_width_mm'];baseline=round(sum(width.values()),8)
conv={f'B{i+1:02}':b['book_id'] for i,b in enumerate(books)}
assert baseline==423 and L==450
compare=[]
for source,items in [('frozen_experiment',js(DATA/'experiment.json')['books']),('current_master',js(ROOT/'master_json/master_20260216.json'))]:
 for b in books[:20]:
  matches=[x for x in items if x.get('ISBN_number')==b['isbn']];m=matches[0] if len(matches)==1 else {}
  compare.append(dict(source=source,analysis_book_id=b['book_id'],provided_title=b['title'],source_title=m.get('book_name',''),provided_isbn=b['isbn'],source_isbn=m.get('ISBN_number',''),provided_width_mm=b['width_mm'],source_width_mm=m.get('book_width',''),isbn_match=len(matches)==1,title_exact_match=b['title']==m.get('book_name'),width_match=float(m.get('book_width','nan'))==b['width_mm']))
save(pd.DataFrame(compare),'master_comparison.csv');save(pd.DataFrame(books),'book_master.csv')
inv=read('image_inventory.csv');ocr=read('ocr_assignments.csv');vis=read('visual_feature_matches.csv');review=read('inputs/visual_review_decisions.csv')
ocr.book_id=ocr.book_id.map(conv);vis.book_id=vis.book_id.map(conv)
attempts=pd.read_csv(DATA/'attempts.csv',dtype={'trial_id':str}).fillna('');results=pd.read_csv(DATA/'results.csv',dtype={'trial_id':str}).fillna('')
assert len(inv)==len(review)==len(results)==100 and len(attempts)==113
rows=[];evidence=[];matrix=[];removed=[];issues=[];tiltcheck=[];positions=[]
for _,r in inv.iterrows():
 tid=r.experiment_id;decision=review[review.experiment_id==tid].iloc[0];absent=set(filter(None,decision.removed_book_ids.split(';')));unknown=set(filter(None,decision.unknown_book_ids.split(';')));present=set(ids)-absent-unknown
 assert not(absent&unknown) and absent|unknown<=set(ids)
 res=results[results.trial_id==tid].iloc[0];ats=attempts[attempts.trial_id==tid];first=ats[ats.attempt_id==1].iloc[0]
 adj=js(Path(first.capture_path)/'adjusted_roll.json')['adjusted_roll_deg'];tilt=-adj
 assert np.isclose(tilt,r.target_book_tilt_deg,atol=1e-8)
 tiltcheck.append(dict(experiment_id=tid,raw_pca_roll_deg=first.estimated_book_roll_deg,saved_adjusted_roll_deg=adj,right_positive_tilt_deg=tilt,modulo_conversion_deg=float(first.estimated_book_roll_deg)%180-90))
 target=books[int(first.book_index)-1];assert target['book_id'] in present
 condition='unknown' if unknown else 'full_26' if len(present)==26 else 'right_tilt' if tilt>0 else 'left_tilt' if tilt<0 else 'unresolved_tilt'
 total=sum(width[b] for b in present) if not unknown else np.nan;missing=sum(width[b] for b in absent)
 if not unknown:assert np.isclose(total,baseline-missing)
 # Failures before a subsequent attempt define retry reasons; terminal failure stays a separate field.
 reasons=';'.join(f"A{a.attempt_id}:{a.failure_reason}" for _,a in ats.iloc[:-1].iterrows())
 notes='A1 only; nominal measured-width density; agent visual review, not independent human validation.'
 if tid in ['077','078','079','080']:notes+=' Condition order differs from usual three-full-then-two-tilted sequence.'
 if tid in ['044','045']:notes+=' Removed sets differ between 044 and 045.'
 rr=dict(experiment_id=tid,target_book=target['title'],target_book_id=target['book_id'],target_book_isbn=target['isbn'],target_book_width_mm=target['width_mm'],target_book_tilt_deg=tilt,shelf_condition=condition,book_count=len(present) if not unknown else np.nan,present_book_ids=';'.join(x for x in ids if x in present),removed_book_ids=';'.join(x for x in ids if x in absent),removed_book_titles=';'.join(book[x]['title'] for x in ids if x in absent),removed_width_mm=missing,total_book_width_mm=total,shelf_width_mm=L,filling_ratio_percent=100*total/L,nominal_clearance_mm=L-total,first_attempt_success=int(int(res.manual_success)==1 and int(res.attempt_count)==1),final_success=int(res.manual_success),attempt_count=int(res.attempt_count),retry_count=int(res.retry_count),retry_reason=reasons,terminal_failure_reason=res.get('failure_reason',''),recognition_confidence='high_after_visual_review' if not unknown else 'unresolved',verification_status='agent_visual_verified' if not unknown else 'manual_review_required',rgb_path=r.rgb_path,depth_path=r.depth_path,raw_depth_path=r.raw_depth_path,attempt_id=1,timestamp=r.timestamp,all_registered_shelf_books_visible=int(decision.target_shelf_books_fully_visible),ocr_available=1,sam_available=1,unknown_book_ids=';'.join(sorted(unknown)),notes=notes)
 rows.append(rr);matrix.append(dict(experiment_id=tid,**{b:'absent' if b in absent else 'unknown' if b in unknown else 'present' for b in ids}))
 for b in ids:
  o=ocr[(ocr.experiment_id==tid)&(ocr.book_id==b)].iloc[0];v=vis[(vis.experiment_id==tid)&(vis.book_id==b)].iloc[0];state=matrix[-1][b]
  strong=o.status=='ocr_strong';sift=bool(v.visual_match_strong) and isinstance(v.matched_center_x,(float,int)) and v.matched_center_x>250
  detail='Title/spine appearance and adjacent sequence inspected in complete visible shelf; compared with full reference 002 and same-target images.'
  if state=='absent':detail+=' No matching spine in reviewed shelf; missing OCR alone was not an absence rule.'
  if state=='absent' and (strong or sift):detail+=' Automatic positive candidate rejected after visual identity/location check.'
  ev=dict(experiment_id=tid,book_id=b,title=book[b]['title'],presence=state,confidence='high_visual' if state!='unknown' else 'unknown',ocr_status=o.status,ocr_score=o.score,ocr_margin=o.margin,ocr_mask=o.mask_name,ocr_text=o.text,sift_inliers=v.ransac_inliers,sift_candidate_strong=sift,sift_center_x=v.matched_center_x,sift_center_y=v.matched_center_y,automatic_candidate_rejected=state=='absent' and (strong or sift),reviewer=decision.reviewer,review_sheet=decision.review_sheet,evidence=detail,rgb_path=r.rgb_path)
  evidence.append(ev)
  if state=='absent':removed.append(dict(experiment_id=tid,book_id=b,title=book[b]['title'],width_mm=width[b],evidence=detail,rgb_path=r.rgb_path))
  if state=='unknown':issues.append(dict(experiment_id=tid,book_id=b,reason=detail,comparison_image=decision.review_sheet,rgb_path=r.rgb_path))
  # Overlay anchors are visual aids, never identity evidence. Reject broad/unlocated candidates.
  x=y=None;method='roster_only'
  if state=='present' and o.mask_name and o.x1!='' and o.x2-o.x1<220 and o.x>250:
   x=float(o.x_at_y260 or o.x);y=260.;method='OCR/SAM candidate anchor'
  elif state=='present' and sift:
   x=float(v.matched_center_x);y=float(v.matched_center_y);method='SIFT candidate anchor'
  positions.append(dict(experiment_id=tid,book_id=b,presence=state,x=x,y=y,anchor_method=method))
df=pd.DataFrame(rows);save(df,'shelf_density_all_100.csv');save(pd.DataFrame(matrix),'book_presence_matrix.csv');save(pd.DataFrame(evidence),'book_presence_evidence.csv');save(pd.DataFrame(removed),'removed_books.csv');save(pd.DataFrame(issues,columns=['experiment_id','book_id','reason','comparison_image','rgb_path']),'manual_review_required.csv');save(pd.DataFrame(tiltcheck),'tilt_conversion_audit.csv');save(pd.DataFrame(positions),'overlay_anchor_candidates.csv')
# Independent population checks do not change any decision.
check=df.groupby('target_book_id').shelf_condition.value_counts().unstack(fill_value=0)
save(check.reset_index(),'per_book_condition_check.csv')
assert df.first_attempt_success.sum()==93 and df.final_success.sum()==98 and df.attempt_count.sum()==113 and df.retry_count.sum()==13
stats=[]
for name in ['all','full_26','right_tilt','left_tilt']:
 g=df if name=='all' else df[df.shelf_condition==name];s=dict(condition=name,experiment_count=len(g),valid_density_count=int(g.filling_ratio_percent.notna().sum()),unresolved_count=int(g.filling_ratio_percent.isna().sum()))
 for col,methods in [('book_count',['min','max','mean']),('filling_ratio_percent',['min','max','mean','median','std']),('nominal_clearance_mm',['min','max','mean']),('target_book_tilt_deg',['min','max']),('target_book_width_mm',['min','max'])]:
  for method in methods:s[col+'_'+method]=g[col].std(ddof=0) if method=='std' else getattr(g[col],method)()
 s.update(first_success_count=int(g.first_attempt_success.sum()),first_success_percent=100*g.first_attempt_success.mean(),final_success_count=int(g.final_success.sum()),final_success_percent=100*g.final_success.mean(),retry_experiment_count=int((g.retry_count>0).sum()),total_retries=int(g.retry_count.sum()))
 stats.append(s)
stats=pd.DataFrame(stats);save(stats,'summary_statistics.csv');save(stats,'condition_comparison.csv')
explore=[]
for outcome in ['first_attempt_success','final_success']:
 for value in [0,1]:
  g=df[df[outcome]==value];explore.append(dict(outcome=outcome,value=value,n=len(g),density_mean=g.filling_ratio_percent.mean(),density_min=g.filling_ratio_percent.min(),density_max=g.filling_ratio_percent.max(),abs_tilt_mean=g.target_book_tilt_deg.abs().mean(),width_mean=g.target_book_width_mm.mean(),width_min=g.target_book_width_mm.min(),width_max=g.target_book_width_mm.max()))
save(pd.DataFrame(explore),'exploratory_outcome_summary.csv');save(df[df.retry_count>0],'retry_experiments.csv');save(df[df.target_book_id.isin(df.loc[df.final_success==0,'target_book_id'])],'failure_same_book_comparison.csv')
plt.rcParams.update({'font.family':'DejaVu Sans','font.size':10,'figure.facecolor':'white','axes.facecolor':'white','pdf.fonttype':42,'ps.fonttype':42,'savefig.facecolor':'white'})
colors={'full_26':'#386cb0','right_tilt':'#e58b28','left_tilt':'#159c8b'};names={'full_26':'Full 26 books','right_tilt':'Right tilt','left_tilt':'Left tilt'}
def finish(fig,name):
 fig.tight_layout();fig.savefig(P/'figures'/f'{name}.png',dpi=220);fig.savefig(P/'figures'/f'{name}.pdf');plt.close(fig)
def scatter(ax,x,y):
 for c in colors:
  g=df[df.shelf_condition==c];ax.scatter(g[x],g[y],c=colors[c],label=names[c],s=28,alpha=.8,edgecolors='white',linewidths=.35)
 ax.grid(alpha=.18);ax.legend(fontsize=8)
fig,ax=plt.subplots(figsize=(10,3.6));d=df.copy();df['experiment_number']=df.experiment_id.astype(int);scatter(ax,'experiment_number','filling_ratio_percent');ax.set(xlabel='Experiment number',ylabel='Nominal filling ratio (%)',xlim=(0,101));finish(fig,'01_density_by_experiment')
fig,ax=plt.subplots(figsize=(6.5,4));ax.hist([df[df.shelf_condition==c].filling_ratio_percent for c in colors],bins=np.arange(76,96,1),stacked=True,color=list(colors.values()),label=list(names.values()),edgecolor='white');ax.set(xlabel='Nominal filling ratio (%)',ylabel='Number of experiments');ax.legend();finish(fig,'02_density_histogram')
fig,ax=plt.subplots(figsize=(6.5,4));scatter(ax,'target_book_tilt_deg','filling_ratio_percent');ax.set(xlabel='Target tilt (deg; left < 0 < right)',ylabel='Nominal filling ratio (%)');finish(fig,'03_tilt_vs_density')
fig,ax=plt.subplots(figsize=(6.5,4));
for c in colors:
 g=df[df.shelf_condition==c].groupby(['filling_ratio_percent','retry_count']).size().reset_index(name='n');ax.scatter(g.filling_ratio_percent,g.retry_count,s=20+14*g.n,color=colors[c],alpha=.65,label=names[c],edgecolor='white');
ax.set(xlabel='Nominal filling ratio (%)',ylabel='Retries per experiment',yticks=[0,1,2,3]);ax.legend();ax.text(.01,.97,'Marker area reflects repeated observations',transform=ax.transAxes,va='top',fontsize=8);finish(fig,'04_density_vs_retries')
fig,axes=plt.subplots(1,2,figsize=(10,3.7),sharey=True)
for ax,outcome,title in zip(axes,['first_attempt_success','final_success'],['First attempt','Final outcome']):
 for c in colors:
  g=df[df.shelf_condition==c].groupby(['filling_ratio_percent',outcome]).size().reset_index(name='n');ax.scatter(g.filling_ratio_percent,g[outcome],s=20+14*g.n,color=colors[c],alpha=.65,label=names[c],edgecolor='white')
 ax.set(title=title,xlabel='Nominal filling ratio (%)',yticks=[0,1],yticklabels=['Failure','Success'],ylim=(-.25,1.3));ax.grid(alpha=.15)
axes[0].legend(fontsize=8);finish(fig,'05_density_vs_success')
fig,ax=plt.subplots(figsize=(7,4.3));x=np.arange(3)
for offset,key,label,color in [(-.18,'first','First attempt','#8bb5d8'),(.18,'final','Final','#244b70')]:
 sub=stats[stats.condition!='all'];bars=ax.bar(x+offset,sub[key+'_success_percent'],.36,label=label,color=color)
 for bar,(_,r) in zip(bars,sub.iterrows()):ax.text(bar.get_x()+bar.get_width()/2,bar.get_height()+1.5,f"{int(r[key+'_success_count'])}/{int(r.experiment_count)}",ha='center',fontsize=9)
ax.set(xticks=x,xticklabels=list(names.values()),ylabel='Success rate (%)',ylim=(0,119));ax.legend(loc='lower left');finish(fig,'06_condition_success')
fig,axes=plt.subplots(3,1,figsize=(10,11))
for ax,tid in zip(axes,['073','074','075']):
 r=df[df.experiment_id==tid].iloc[0];im=np.asarray(Image.open(r.rgb_path));ax.imshow(im);ax.axis('off');ax.set_title(f"Experiment {tid}: {names[r.shelf_condition]} | {r.book_count} books | {r.filling_ratio_percent:.2f}% | tilt {r.target_book_tilt_deg:+.2f} deg",fontsize=11)
finish(fig,'07_representative_rgb')
# Final verification images retain the untouched full RGB and overlay evidence-anchored ID tags.
# Candidate anchors are explicitly distinguished from the verified presence roster.
font=ImageFont.truetype('/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf',19);small=ImageFont.truetype('/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf',14)
pos=pd.DataFrame(positions)
for _,r in df.iterrows():
 im=Image.new('RGB',(1280,925),'white');im.paste(Image.open(r.rgb_path),(0,0));dr=ImageDraw.Draw(im)
 anchors=pos[(pos.experiment_id==r.experiment_id)&pos.x.notna()].sort_values('x')
 for k,(_,a) in enumerate(anchors.iterrows()):
  xx=float(a.x);yy=float(a.y);label_y=560+(k%4)*24;dr.line((xx,yy,xx,label_y),fill=(20,160,50),width=1);dr.rectangle((xx-18,label_y,xx+20,label_y+20),fill='white');dr.text((xx-17,label_y),a.book_id,font=small,fill=(0,110,30))
 dr.rectangle((0,720,1280,925),fill='white')
 dr.text((12,728),f"Experiment {r.experiment_id} / A1 / {r.shelf_condition} / {r.book_count} books / density {r.filling_ratio_percent:.3f}%",font=font,fill='black')
 dr.text((12,759),f"Target {r.target_book_id}, tilt {r.target_book_tilt_deg:+.2f} deg. Present = P, absent = A, unknown = U. Agent visual review.",font=small,fill='black')
 states=matrix[int(r.experiment_id)-1]
 for k,b in enumerate(ids):
  x=12+(k%13)*97;y=791+(k//13)*28;state=states[b];color=(0,110,35) if state=='present' else (180,45,25) if state=='absent' else (150,110,0);dr.text((x,y),f"{b}:{state[0].upper()}",font=font,fill=color)
 dr.text((12,853),'Absent: '+(r.removed_book_ids or 'none')+' | Unknown: '+(r.unknown_book_ids or 'none'),font=font,fill='black')
 dr.text((12,886),'On-image tag positions are OCR/SIFT candidate anchors; the reviewed roster above is the presence decision.',font=small,fill='black')
 im.save(P/'verification_images'/f'{r.experiment_id}_verified.png')
# TeX table with exact sample sizes; SD is population SD.
lines=[r'\begin{tabular}{lrrrrrr}',r'\hline',r'Condition & $n$ & Books & Filling ratio (\%) & First success & Final success & Retries \\',r'\hline']
for _,r in stats.iterrows():
 name='All' if r.condition=='all' else names[r.condition];lines.append(f"{name} & {int(r.experiment_count)} & {int(r.book_count_min)}--{int(r.book_count_max)} & {r.filling_ratio_percent_mean:.2f} $\\pm$ {r.filling_ratio_percent_std:.2f} & {int(r.first_success_count)}/{int(r.experiment_count)} & {int(r.final_success_count)}/{int(r.experiment_count)} & {int(r.total_retries)} \\\\")
lines += [r'\hline',r'\end{tabular}',r'% Filling ratio = sum of measured widths / 450 mm; mean +/- population SD.',r'% Initial shelf state from A1. Retry means additional attempt, maximum three per task.']
(P/'paper_table.tex').write_text('\n'.join(lines)+'\n')
(P/'evidence/environment.json').write_text(json.dumps(dict(python=sys.version,platform=platform.platform(),numpy=np.__version__,pandas=pd.__version__,matplotlib=matplotlib.__version__),indent=2))
print(stats.to_string(index=False));print('master differences',pd.DataFrame(compare).query('not title_exact_match or not width_match or not isbn_match').to_string(index=False));print('explore',pd.DataFrame(explore).to_string(index=False));print('retries',df[df.retry_count>0][['experiment_id','shelf_condition','filling_ratio_percent','first_attempt_success','final_success','retry_count']].to_string(index=False))
