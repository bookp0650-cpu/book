#!/usr/bin/env python3
"""Generate parameter inventory and read-only source/history evidence; no project imports."""
from pathlib import Path
import csv, json, subprocess, hashlib
OUT=Path(__file__).resolve().parent
ROOT=OUT.parents[1]
T='captures/thesis/manip_100test/script/formal75/experiment_tracking.py'
W='captures/thesis/manip_100test/script/formal75/retrieval_100test_worker.py'
rows=[]
def add(category,name,symbol,value,unit,op,meaning,var,lines,table=False,file=T):
    rows.append(dict(category=category,english_name=name,suggested_symbol=symbol,effective_value=value,unit=unit,comparison_operator=op,meaning_ja=meaning,code_variable=var,file=file,lines=lines,table_III_minimal=table))
add('coordinate','Saved-image rotation',r'\theta_{\rm img}','180','deg','=','raw座標を(u,v)→(W-1-u,H-1-v)へ変換。解析raw保存は回転前','save_flip_code=-1','53;476-491')
add('fit','Minimum mask area',r'N_{\rm mask,min}','60','pixel','>=','未満は矩形近似不能','count','388-392')
add('fit','Longitudinal fitting percentiles',r'(q_l,q_h)','3;97','percentile','inclusive after ceil/floor','mask画素のy分位点から行区間を定める','ylo,yhi','393-396')
add('fit','Minimum row occupancy',r'N_{x,\min}','4','pixel/row','>=','行のmask画素数が4以上なら左右端を採用','len(xx)','397-399')
add('fit','Minimum fitting rows',r'N_{\rm fit,min}','12','row','>=','幅外れ値除去の前後で必要','len(rows)','400-412')
add('fit','Minimum median row width',r'w_{\min}','2','px','>=','行端間隔の中央値の下限','median_width','403-406')
add('fit','Row-width tolerance',r'\tau_w','max(3,3*1.4826*MAD(width),0.22*median(width))','px','abs(width-median(width)) <= tolerance','局所幅が中央値から許容差以内の行のみ使用。MAD=median(abs(width-median(width)))','width_mad,tolerance,good','407-410')
add('fit','Robust line iterations',r'N_{\rm IRLS}','6','iteration','=','左右端を個別に重み付き最小二乗','for _ in range(6)','373-385')
add('fit','Residual scale',r'\sigma_r','max(1,1.4826*median(abs(r-median(r))))','px','max','各反復で更新する残差尺度','sigma,mad','381-384')
add('fit','Robust residual weights',r'w_i','min(1,1.5*sigma/max(abs(r_i),1e-6))','dimensionless','min/max','Huber型重み。残差のゼロ除算回避1e-6 px','weights','384')
add('fit','Common edge slope',r'a','(a_left+a_right)/2','px/px','=','左右傾き平均。切片はmedian(x-a*y)','slope,left_intercept,right_intercept','414-419')
add('fit','Minimum perpendicular width',r'w_{\perp,\min}','2','px','>=','width_px=(right_intercept-left_intercept)/sqrt(1+a^2)','width_px','420-425')
add('coordinate','Displayed right-edge selection',r'\ell_R','edge with larger mean display x','px','mean(edge_a.x) > mean(edge_b.x)','180度回転後の右端（rawでは反対側）。同値時edge_b','edge_a,edge_b','480-491')
add('coordinate','Minimum edge vertical extent',r'h_{\ell,\min}','10','px','abs(y1-y0) >= 10','線が水平に近すぎる場合は例外','_line_x_at_y','524-528')
add('coordinate','Line reference row',r'v_m','(H-1)/2 = 359.5','px','=','x(y)=a*(y-v_m)+b。midとmid+100の評価で傾きを復元','mid,_line_params','531-536')
add('seam','Seam refinement enabled',r'E_s','True','boolean','=','workerはconfigを渡さずdefaultを使用','edge_refine_enabled','54;607-609;894')
add('seam','Seam evaluation start',r'v_{\rm start}','max(ceil(2H/3), fitted_top); H=720 -> lower third starts at 480','px','max','表示画像の下1/3と近似矩形の交差。幅軸法線方向ではなく水平探索','visible_start,fitted_top','683-695')
add('seam','Seam evaluation end',r'v_{\rm end}','min(H-1,fitted_bottom)','px','min','画像内だけ使用し外挿領域を探索しない','fitted_bottom','683-695')
add('seam','Minimum visible edge extent',r'h_{\rm vis,min}','40','px','min(H-1,floor(bottom))-max(ceil(2H/3),ceil(top)) >= 40','未満は計測そのものが例外','visible_start,fitted_top,fitted_bottom','688-690')
add('seam','Grayscale conversion',r'I','cv2.COLOR_BGR2GRAY; then float32','8-bit gray-level scale','=','概ね0.114B+0.587G+0.299Rの8bit変換値。注釈やmask overlayを使わない','_gray,gray','60-61;611-612')
add('seam','Gaussian smoothing kernel',r'K_G','3 x 3','px','=','float32輝度をGaussianBlur。境界モードはAPI既定値','gray','612')
add('seam','Gaussian standard deviation',r'\sigma_G','0.7','px','=','GaussianBlurのsigmaX引数','gray','612')
add('seam','Seam search half-width',r'r_s','18','px','-18 <= offset <= 18','候補37点。端の候補は採用不可','edge_refine_radius_px,radius,offsets','55;610;614;648',True)
add('seam','Horizontal sampling step',r'\Delta u_s','1','px','=','np.arange(-radius,radius+1)、傾き固定の平行線候補','offsets','614')
add('seam','Vertical sampling step',r'\Delta v_s','2','px','=','arange(max(2,ceil(start)), min(H-2,floor(end)+1), 2)。上限はexclusive','ys','613')
add('seam','Minimum sampled rows',r'N_{s,\min}','25','row','>=','候補区間生成後と画像幅チェック後の両方で必要','len(ys)','615-623')
add('seam','Horizontal image margin',r'm_x','6 beyond search radius','px','base-radius-6 >= 0 AND base+radius+6 < W-1','全候補と両側輝度サンプルが画像内の行だけ残す。mask内に限定しない','valid,base','618-620')
add('seam','Neighbor intensity offsets',r'\mathcal D_n','left=(-3,-5); right=(+3,+5)','px','=','各側2点平均。cv2.remap INTER_LINEARで非整数座標を補間','sample,left,right','626-630')
add('seam','Local darkness evidence',r'E_i(\delta)','max(0,min((I(x-3)+I(x-5))/2-I(x),(I(x+3)+I(x+5))/2-I(x)))','gray level','min/max','両側より暗い場合だけ正。絶対輝度閾値でも輝度比でもない','contrast,evidence','628-633')
add('seam','Longitudinal consensus blocks',r'B_s','6','block','=','有効評価行をnp.array_splitで順序維持の6群へ分割（長さ差最大1）。各群各候補の中央値','blocks,profiles','635-636',True)
add('seam','Minimum seam contrast',r'\tau_c','7.0','gray level','scores[k] >= 7; profiles[:,k] >= 7','候補スコアは6群中央値の中央値。ブロック支持にも同じ閾値','edge_refine_min_contrast,scores,profiles','56;637;643;647',True)
add('seam','Offset penalty',r'\lambda_s','0.10','gray level/px','=','ranked(delta)=scores(delta)-0.10*abs(delta)。最大を選択。同値ならoffset昇順で最初','ranked,k','639-640',True)
add('seam','Alternative-peak exclusion radius',r'r_a','3','px','abs(offset-offset[k]) > 3','選択候補近傍±3pxを次点候補から除く','alternative,second','641-642')
add('seam','Minimum block support',r'\rho_s','2/3 = 4/6','fraction','>=','profiles>=7となるブロックが6個中4個以上。連続行長の判定は存在しない','support','643;647',True)
add('seam','Minimum score margin',r'\tau_m','2.0','gray level','ranked[k]-second >= 2','penalty込みの最良と次点の差','ranked,second','642;648',True)
add('seam','Interior peak requirement',r'\delta_k','integer -17..17','px','k not in (0,len(offsets)-1)','±18pxの探索端を拒否。補間後の最大絶対変位は17.5px','k','648')
add('seam','Subpixel curvature threshold',r'\epsilon_q','-1e-6','gray level','scores[k-1]-2*scores[k]+scores[k+1] < -1e-6','負の曲率の場合のみpenaltyなしscoreを放物線補間','denom','653-655')
add('seam','Subpixel correction bound',r'\delta_{\rm sub,max}','0.5','px','clip(-0.5,+0.5)','delta=offset[k]+clip(0.5*(scores[k-1]-scores[k+1])/denom,-.5,.5)','delta','651-655')
add('seam','Accepted-line update',r'(a^*,b^*)','(a,b+delta)','px/px;px','=','傾き不変、切片だけ更新。不採用は元のa,bでoffset=0','refined_line_x_of_y','605-609;615-623;647-658')
add('conversion','Reference distance',r'd_0','185.0','mm','=','画素→mm換算の固定仮定。実測Depthではない。既存表III行を維持','DISTANCE_CONVERSION_DEPTH_MM','24-25;706-709;801-802')
add('conversion','Color-camera focal length',r'f_x','912.4371948242188','px','finite and >0','全113保存記録で同じ。color stream intrinsicsから取得、ハードコードではない','color_fx_px,camera_fx_px','699-701;1023-1024')
add('conversion','Signed perpendicular pixel gap',r'e_{\rm px}','(u_TCP-a*(v_TCP-v_m)-b)/sqrt(1+a*a)','px','=','水平差ではなく直線への符号付き垂直距離。評価TCP点は1点','signed_px','703-718;807-810')
add('conversion','TCP point offset',r'\mathbf o_T','(0,0,0)','mm','=','爪先offsetではなくTCP原点を投影','TCP_TIP_OFFSET_TCP_MM','31;575-590')
add('conversion','Minimum roll-cosine magnitude',r'c_{\min}','0.5','dimensionless','abs(cos(phi)) >= 0.5','phiはreachingへ渡した調整後roll。固定奥行き換算値をabs(cos)で割る','cos_roll,magnitude_signed_mm','418-423',file=W)
add('conversion','Minimum camera-X/base-Y alignment',r'\gamma_{\min}','0.35','dimensionless','abs(gamma) >= 0.35','gammaの符号だけを使う。abs(gamma)で大きさを割らない','REPROJECTION_Y_AXIS_MIN_ALIGNMENT,y_projection','430-439',file=W)
add('conversion','Correction magnitude limits',r'(\Delta s_{\min},\Delta s_{\max})','0.1;10','mm','skip if abs(delta)<0.1; reject if abs(delta)>=10','補正は各attempt最大1回。反復収束ループなし','REPROJECTION_MIN_CORRECTION_MM,REPROJECTION_MAX_Y_CORRECTION_MM','453-454;1018-1038',file=W)
with (OUT/'seam_parameters.csv').open('w',newline='') as f:
    w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
(OUT/'table_III_rows.tex').write_text(r'''% Add these six rows to the existing Parameter / Symbol / Value table.
% Gray level means the 8-bit grayscale intensity-difference scale (0--255).
Seam search half-width & $r_s$ & $18\,\mathrm{px}$ \\
Longitudinal consensus blocks & $B_s$ & $6$ \\
Minimum seam contrast & $\tau_c$ & $7\,\text{gray levels}$ \\
Minimum block support & $\rho_s$ & $2/3$ \\
Offset penalty & $\lambda_s$ & $0.10\,\text{gray level}/\mathrm{px}$ \\
Minimum score margin & $\tau_m$ & $2\,\text{gray levels}$ \\
% Existing rows: retain Reference distance & $d_0$ & $185\,\mathrm{mm}$.
% For this formal series, Target height is $75\,\mathrm{mm}$ (not 90 mm).
% The remaining sampling and acceptance rules belong in Method; see REPORT.md.
''')
evidence=OUT/'evidence';evidence.mkdir(exist_ok=True)
ranges={T:[(1,65),(373,449),(476,491),(524,658),(663,718),(790,814),(890,940),(985,1042),(1149,1280)],W:[(90,106),(399,455),(790,820),(864,880),(888,957),(1018,1075)],
 'captures/thesis/manip_100test_75mm_formal_A_restart_20261217_201515_runtime/launch.py':[(1,80)],
 'captures/thesis/manip_100test/script/formal75/experiment_conditions.py':[(130,160),(200,226),(300,310)],
 'captures/thesis/manip_100test/script/formal75/retrieval_100test.py':[(9,16),(48,58)],
 'xarm7/control/xarm7.py':[(390,401),(663,720)],
 'xarm7/control/robot_base_coordinate.py':[(185,199)],
 'xarm7/handeye_pairs/handeye_T_tcp_cam_20261026_233751.json':[(1,90)],
 'xarm7/tcp_calib_logs/tcp_pivot_result.json':[(1,39),(185,195)],
 'analysis/thesis_reviewer_response_audit_20261211/evidence/paper_20261210.txt':[(200,249),(347,357)],
 'analysis/retrieval_y_correction_diagnosis_20261217/REPORT.md':[(163,171)],
 'analysis/thesis_reviewer_response_audit_20261211/gripper_specifications.md':[(1,22)]}
evhash=[]
with (evidence/'source_excerpts.txt').open('w') as f:
    for path,sections in ranges.items():
        b=(ROOT/path).read_bytes();h=hashlib.sha256(b).hexdigest(); evhash.append(dict(path=path,sha256=h))
        lines=b.decode().splitlines();f.write(f'\nFILE {path}\nSHA256 {h}\n')
        for lo,hi in sections:
            f.write(f'--- lines {lo}-{hi} ---\n')
            for n in range(lo,min(hi,len(lines))+1): f.write(f'{n}: {lines[n-1]}\n')
commands=[['git','log','--all','--format=%H %aI %s','--','xarm7/control/tracking.py'],
 ['git','log','--all','--format=%H %aI %s','-S','DISTANCE_CONVERSION_DEPTH_MM','--','xarm7/control/tracking.py'],
 ['git','show','fb593ed939ad088ad9313951312c15f492e3757d:xarm7/control/tracking.py'],
 ['git','log','--all','--format=%H %aI %s','-S','185.0','--','Retrieval_integration_from_capture_roop.py','xarm7/control/xarm7.py'],
 ['rg','-n','185|0\\.185|固定距離|基準距離','xarm7/calibration','xarm7/tcp_calib_logs','--glob','*.py','--glob','*.md','--glob','*.txt','--glob','*.yaml']]
with (evidence/'history_search.txt').open('w') as f:
    for cmd in commands:
        r=subprocess.run(cmd,cwd=ROOT,text=True,capture_output=True)
        f.write('\nCOMMAND '+repr(cmd)+'\nEXIT '+str(r.returncode)+'\n'+r.stdout+r.stderr)
(evidence/'additional_input_hashes.json').write_text(json.dumps(evhash,ensure_ascii=False,indent=2)+'\n')
print('Wrote',len(rows),'parameter rows and numbered source/history evidence')
