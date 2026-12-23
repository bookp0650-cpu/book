"""Visual-only independent face-colour boundary; NEVER claims hidden physical edge ground truth.
All physical-C fields stay null: rounded/blue dust-jacket edge, contact seam and
out-of-frame grasp height do not uniquely identify the load-bearing book edge.
"""
from analyze import *
rows=[];assets=[];manual=[];prefix='manip_100test_75mm_formal_A_restart_20261217_201515_'
# ROI chosen by inspecting unannotated final RGB, not by reading A/B line values.
# Broad white-face -> blue-border red-channel transition. This is C-prime, not C.
roi={
 '90mm_retained_041_A1':(590,615),'90mm_retained_042_A1':(585,610),'90mm_retained_043_A1':(590,615),'90mm_retained_044_A1':(580,610),'90mm_retained_045_A1':(605,630),
 **{prefix+k:v for k,v in {'041_A1':(585,615),'041_A2':(600,630),'041_A3':(585,615),'042_A1':(585,615),'043_A1':(585,615),'043_A2':(580,615),'044_A1':(580,610),'044_A2':(580,615),'044_A3':(580,615),'044_A4':(580,615)}.items()}}
for row in csv.DictReader((OUT/'target_all_attempts.csv').open(encoding='utf-8-sig')):
 p=Path(row['capture_read_from']);key=row['attempt_key'];m=read(p/'tracking/reference_error_mm.json');im=cv2.imread(str(OUT/'images'/f'{key}_final_display.png'));mask=cv2.flip(cv2.imread(str(p/'tracking/raw/99_final_mask.png'),0),-1)
 lo,hi=roi[key];ys=np.arange(480,710,2);red=cv2.GaussianBlur(im[:,:,2].astype(np.float32),(3,3),.7);der=cv2.Sobel(red,cv2.CV_32F,1,0,ksize=3)/8
 xs=np.array([lo+np.argmin(der[y,lo:hi+1]) for y in ys]);weights=np.array([-der[y,x] for y,x in zip(ys,xs)]);keep=(xs>lo)&(xs<hi)&(weights>8)
 slope,intercept=MOD._robust_line_slope(ys[keep],xs[keep]);line=[slope,intercept+slope*359.5];u,v=m['tcp_projection']['uv_display_px'];fx=m['camera_fx_px'];rr=num(row['reaching_roll_deg']);cos=abs(math.cos(math.radians(rr)));yp=(u-(slope*v+intercept))/math.sqrt(1+slope*slope)*185/fx/cos
 residual=xs[keep]-(slope*ys[keep]+intercept)
 r=dict(attempt_key=key,series=row['series_root'],trial=row['trial_id'],attempt=row['attempt_id'],A_y_mm=num(row['y_A_mm']),B_y_mm=num(row['y_B_mm']),C_physical_edge_line=None,C_physical_y_mm=None,C_reason='physical outer edge / curved jacket vs shadow ambiguous; grasp height outside RGB; no physical ground truth',Cprime_face_colour_line=line,Cprime_y_mm=yp,Cprime_label='visible white-face/blue-border colour transition, NOT verified physical boundary',roi_x=[lo,hi],roi_y=[480,708],accepted_rows=int(keep.sum()),row_residual_median_abs_px=float(np.median(abs(residual))),manual_review='unannotated full and crop RGB visually inspected',display_180flip=True)
 rows.append(r);manual.append({k:r[k] for k in ['attempt_key','roi_x','roi_y','manual_review','Cprime_label','C_reason']})
 # Overlay: original frame intensity preserved except faint mask tint; extrapolated area explicit.
 canvas=np.full((960,1280,3),30,np.uint8);canvas[:720]=im;canvas[:720][mask>0]=(im[mask>0]*.82+np.array([100,190,30])*.18).astype('uint8')
 def draw(line,color):
  s,b=line
  for y1,y2 in [(480,719),(720,729),(740,749),(760,769),(780,789),(800,809),(820,829),(840,849),(860,869),(880,889)]:cv2.line(canvas,(round(s*(y1-359.5)+b),y1),(round(s*(y2-359.5)+b),y2),color,2,cv2.LINE_AA)
 draw(m['edge_refinement']['raw_line_x_of_y'],(255,160,0));draw(m['current_line_x_of_y'],(0,230,0));draw(line,(255,0,255));cv2.circle(canvas,(round(u),round(v)),5,(0,0,255),-1)
 # Direction means predicted book image motion for positive base Y, NOT a measured after image.
 xedge=m['current_line_x_of_y'][0]*(660-359.5)+m['current_line_x_of_y'][1];sgn=np.sign(r['A_y_mm']);cv2.arrowedLine(canvas,(round(xedge),660),(round(xedge+sgn*45),660),(0,220,255),2,tipLength=.2)
 labels=[key,'Green=A dark seam; blue=B mask fit; magenta=C-prime COLOUR ONLY; red=TCP',f"A Y={r['A_y_mm']:+.3f} mm; B={r['B_y_mm']:+.3f}; C-prime={yp:+.3f}; physical C=UNKNOWN",'Arrow: predicted image shift for command, not measured movement','Below y=719: extrapolation only; NO POST-CORRECTION RGB']
 for j,t in enumerate(labels):cv2.putText(canvas,t,(8,25+j*24),0,.51,(255,255,255),1,cv2.LINE_AA)
 cv2.line(canvas,(0,720),(1279,720),(170,170,170),1);cv2.imwrite(str(OUT/'images'/f'{key}_ABC_overlay.png'),canvas)
 cv2.imwrite(str(OUT/'images'/f'{key}_ABC_crop.png'),canvas[430:930,480:740])
 # Reference / recognition / target and all saved tracking images. Raw RGB images flipped only for consistent view.
 imagepaths=[('input RGB',p/'after_init_rgb.png',True),('recognition mask',p/'selected_mask_refined_overlay.png',True),('initial target',p/'target_point_before_after.png',True)]
 imagepaths += [(f.stem,f,True) for f in sorted((p/'tracking/raw').glob('*_rgb.png'))]
 imagepaths += [('final mask',p/'tracking/raw/99_final_mask.png',True),('saved edge/TCP',p/'tracking/101_final_reference_error_mm.png',False)]
 tiles=[]
 for label,file,flip in imagepaths:
  if not file.exists():assets.append(dict(attempt_key=key,type=label,path=str(file),exists=False));continue
  z=cv2.imread(str(file));z=cv2.flip(z,-1) if flip else z;z=cv2.resize(z,(384,288));cv2.rectangle(z,(0,0),(384,22),(0,0,0),-1);cv2.putText(z,label,(5,16),0,.43,(255,255,255),1);tiles.append(z);assets.append(dict(attempt_key=key,type=label,path=str(file),exists=True,sha256=sha(file),display_flip=flip))
 while len(tiles)%3:tiles.append(np.zeros_like(tiles[0]))
 cv2.imwrite(str(OUT/'images'/f'{key}_contact.jpg'),cv2.vconcat([cv2.hconcat(tiles[i:i+3]) for i in range(0,len(tiles),3)]))
 # Full mask boundary binary and saved numeric source are referenced, not changed.
csvwrite('ABC_comparison.csv',rows);csvwrite('image_inventory.csv',assets);write('independent_visual_annotation.json',dict(physical_ground_truth_available=False,annotations=manual,warning='C-prime tracks an independently chosen visible colour boundary; it is not a substitute for requested physical C. Do not score algorithm accuracy against it.'))
fig,ax=plt.subplots(figsize=(14,5));x=np.arange(len(rows));labels=[('90_' if '90mm' in r['attempt_key'] else '75_')+r['trial']+'A'+r['attempt'] for r in rows]
for k in ['A_y_mm','B_y_mm','Cprime_y_mm']:ax.plot(x,[r[k] for r in rows],'o-',label=k)
ax.axhline(0,c='gray',lw=.5);ax.set_xticks(x,labels,rotation=60);ax.set_ylabel('Calculated Y [mm]');ax.set_title('C-prime is a colour-boundary sensitivity, NOT physical ground truth');ax.legend();fig.tight_layout();fig.savefig(OUT/'graphs/ABC_comparison.png',dpi=160);plt.close(fig)
