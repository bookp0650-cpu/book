from analyze import *
rr=list(csv.DictReader((OUT/'target_all_attempts.csv').open(encoding='utf-8-sig')));cur=[r for r in rr if r['series_root']==str(RUN)];profiles=[]
fig,axs=plt.subplots(3,5,figsize=(18,9))
for ax,r in zip(axs.flat,rr):
 p=Path(r['capture_read_from']);m=read(p/'tracking/reference_error_mm.json');im=cv2.flip(cv2.imread(str(p/'tracking/raw/99_final_rgb.png')),-1);gray=cv2.GaussianBlur(cv2.cvtColor(im,cv2.COLOR_BGR2GRAY).astype(np.float32),(3,3),.7)
 a,b=m['edge_refinement']['raw_line_x_of_y'];ys=np.arange(math.ceil(float(r['search_y_min'])),min(718,math.floor(float(r['search_y_max']))+1),2);off=np.arange(-18,19,dtype=np.float32);base=a*(ys-359.5)+b;valid=(base-24>=0)&(base+24<1279);ys=ys[valid];base=base[valid];xx=(base[:,None]+off).astype(np.float32);yy=np.broadcast_to(ys[:,None],xx.shape).astype(np.float32).copy();sample=lambda dx:cv2.remap(gray,xx+dx,yy,cv2.INTER_LINEAR)
 center=sample(0);contrast=np.minimum((sample(-3)+sample(-5))/2-center,(sample(3)+sample(5))/2-center);block=np.array([np.median(v,axis=0) for v in np.array_split(np.maximum(contrast,0),6)]);score=np.median(block,axis=0)
 for o,sc in zip(off,score):profiles.append(dict(attempt_key=r['attempt_key'],offset_px=float(o),median_dark_contrast=float(sc),ranked_score=float(sc-.1*abs(o))))
 ax.plot(off,score);ax.axhline(7,c='gray',ls=':');ax.axvline(m['edge_refinement']['offset_px'],color='green' if m['edge_refinement']['accepted'] else 'red');ax.set_title(('90_' if '90mm' in r['attempt_key'] else '75_')+r['trial_id']+'A'+r['attempt_id']);ax.set_xlabel('Offset from B [px]');ax.set_ylabel('Dark contrast')
 # Show reconstructed region actually searched; lines are sensitivity overlay, not observed physical edge.
 z=im.copy();poly=np.array([[a*(ys[0]-359.5)+b-18,ys[0]],[a*(ys[0]-359.5)+b+18,ys[0]],[a*(ys[-1]-359.5)+b+18,ys[-1]],[a*(ys[-1]-359.5)+b-18,ys[-1]]],dtype=np.int32);cv2.polylines(z,[poly],True,(0,165,255),1);delta=m['edge_refinement']['offset_px'];cv2.line(z,(round(a*(ys[0]-359.5)+b+delta),int(ys[0])),(round(a*(ys[-1]-359.5)+b+delta),int(ys[-1])),(0,255,0),1);cv2.putText(z,'Orange: searched ROI; green: adopted line (B if rejected)',(10,30),0,.65,(0,165,255),2);cv2.imwrite(str(OUT/'images'/(r['attempt_key']+'_search_region.png')),z)
fig.tight_layout();fig.savefig(OUT/'graphs/dark_seam_profiles.png',dpi=160);plt.close(fig);csvwrite('dark_seam_profiles.csv',profiles)
# Per-attempt diagnostic policies. These are commands, not predicted successes.
cols=['y_A_mm','y_B_mm','y_stricter_seam_example_mm','y_deadband_0.5_mm','y_deadband_1.0_mm','y_deadband_2.0_mm','y_gain_05_mm'];fig,ax=plt.subplots(figsize=(12,6));xx=np.arange(len(cur))
for k in cols:ax.plot(xx,[float(r[k]) for r in cur],'o-',label=k)
ax.set_xticks(xx,[r['trial_id']+'A'+r['attempt_id'] for r in cur]);ax.set_ylabel('Offline Y command [mm]');ax.set_title('Current target book: policy sensitivities, NO success counterfactual');ax.legend(fontsize=8);fig.tight_layout();fig.savefig(OUT/'graphs/candidate_policy_commands.png',dpi=160);plt.close(fig)
g=list(csv.DictReader((OUT/'geometry_saved_values.csv').open(encoding='utf-8-sig')));g=[r for r in g if r['book']=='英語論文のミス100'];fig,ax=plt.subplots(figsize=(12,5));x=np.arange(len(g));ax.bar(x-.2,[float(r['reaching_empirical_y_offset_mm']) for r in g],width=.4,label='Existing reaching empirical offset');ax.bar(x+.2,[float(r['y_command_mm']) for r in g],width=.4,label='Subsequent image Y command');ax.plot(x,[float(r['empirical_offset_plus_command_mm']) for r in g],'ko-',label='Sum (not physical accuracy)');ax.axhline(0,c='gray',lw=.5);ax.set_xticks(x,[r['trial']+'A'+r['attempt'] for r in g]);ax.set_ylabel('Base Y [mm]');ax.legend();fig.tight_layout();fig.savefig(OUT/'graphs/reaching_and_image_correction.png',dpi=160);plt.close(fig)
# Other JSON result families are recognition-only, not physical attempts.
excluded=[]
for p in TH.rglob('result.json'):
 d=read(p)
 if isinstance(d,dict) and d.get('target_title')=='英語論文のミス100' and 'recognition_success' in d:excluded.append(dict(path=str(p),category='recognition_only_not_manipulation',case_id=d.get('case_id')))
csvwrite('excluded_recognition_only_records.csv',excluded)
