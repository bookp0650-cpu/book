"""Independent RGB-D diagnostics. Imports no production modules; controls cameras only.

Production reproduction: get_book_points.py:71-94 and
get_book_points_no_mask_merge_no_side_filter.py:653-754, read on 2026-12-05.
Live 'pointcloud_input' uses a manually specified diagnostic book ROI, not SAM.
No recognition, robot communication, device reset, or firmware changes.
"""
from concurrent.futures import ThreadPoolExecutor
import argparse
import json
import time
from datetime import datetime, timezone, timedelta
from pathlib import Path
import cv2
import numpy as np
import pyrealsense2 as rs
from camera_inventory import options

ROOT=Path(__file__).resolve().parents[1]

def write_json(path, value):
    with Path(path).open('x') as f: json.dump(value,f,indent=2,ensure_ascii=False)

def intrinsics(frame):
    i=frame.profile.as_video_stream_profile().get_intrinsics()
    return dict(width=i.width,height=i.height,fx=i.fx,fy=i.fy,ppx=i.ppx,ppy=i.ppy,model=str(i.model),coeffs=i.coeffs)

def meta(frame):
    out=dict(number=frame.get_frame_number(), timestamp_ms=frame.get_timestamp(),domain=str(frame.get_frame_timestamp_domain()),intrinsics=intrinsics(frame))
    for k in [rs.frame_metadata_value.actual_exposure,rs.frame_metadata_value.gain_level,rs.frame_metadata_value.auto_exposure,rs.frame_metadata_value.frame_timestamp,rs.frame_metadata_value.sensor_timestamp]:
        if frame.supports_frame_metadata(k):out[str(k)]=frame.get_frame_metadata(k)
    return out

def vis(depth,scale,existing=False):
    a=depth.astype(np.float64); valid=np.isfinite(a)&(a>0)
    v=np.zeros(a.shape,np.uint8)
    lo,hi=(.1/scale,1./scale)
    if existing and valid.any():
        lo,hi=np.percentile(a[valid],[2,98]); hi=max(hi,lo+1.)
    v[valid]=np.clip((a[valid]-lo)*255/(hi-lo),0,255).astype(np.uint8)
    im=cv2.applyColorMap(v,cv2.COLORMAP_TURBO); im[~valid]=0
    return im

def save_stage(folder,name,array,scale,unit='z16_count'):
    np.save(folder/(name+'.npy'),array,allow_pickle=False)
    if unit!='disparity':
        s=1. if unit=='m' else scale
        cv2.imwrite(str(folder/(name+'_common.png')),vis(array,s))
        cv2.imwrite(str(folder/(name+'_existing.png')),vis(array,s,True))
    else:
        # Disparity is not distance: a separately labelled scalar visualization.
        cv2.imwrite(str(folder/(name+'_disparity.png')),vis(array,1,True))

def make_filters(viewer):
    spatial=rs.spatial_filter()
    for k,v in [(rs.option.filter_magnitude,2),(rs.option.filter_smooth_alpha,.5),(rs.option.filter_smooth_delta,20),(rs.option.holes_fill,0)]:spatial.set_option(k,v)
    seq=[]
    if viewer:
        dec=rs.decimation_filter();dec.set_option(rs.option.filter_magnitude,1)
        seq.extend([('decimation',dec),('hdr_merge',rs.hdr_merge())])
    seq.extend([('disparity',rs.disparity_transform(True)),('spatial',spatial)])
    if viewer:
        temp=rs.temporal_filter()
        for k,v in [(rs.option.filter_smooth_alpha,.4),(rs.option.filter_smooth_delta,20),(rs.option.holes_fill,3)]:temp.set_option(k,v)
        seq.append(('temporal',temp))
    seq.append(('depth_from_disparity',rs.disparity_transform(False)))
    if not viewer:seq.append(('hole_filling',rs.hole_filling_filter(1)))
    return seq

def process(frame,filters):
    stages={}
    for name,filt in filters:
        frame=filt.process(frame)
        a=np.asanyarray(frame.get_data()).copy()
        if name in ('disparity','spatial','temporal') and a.dtype==np.uint32:
            a=a.view(np.float32)
        stages[name]=a
    return frame.as_depth_frame(),stages

def roi_mask(shape):
    # Conservative interior rectangle of the visible book group, manually chosen
    # from Viewer RGB. It is a diagnostic ROI, not a ground-truth/SAM mask.
    h,w=shape; m=np.zeros(shape,bool)
    m[int(.20*h):int(.80*h),int(.10*w):int(.40*w)]=True
    return m

def main():
    p=argparse.ArgumentParser()
    p.add_argument('--condition',required=True)
    p.add_argument('--mode',choices=['viewer','production'],default='production')
    p.add_argument('--depth-size',default='1280x720');p.add_argument('--fps',type=int,default=6)
    p.add_argument('--color-fps',type=int);p.add_argument('--bag')
    p.add_argument('--option',action='append',default=[],help='camera option=value; independent sweeps preferred')
    p.add_argument('--times',default='0,1,3,5,10')
    args=p.parse_args(); out=ROOT/'captures'/args.condition
    out.mkdir(parents=True,exist_ok=True)
    if (out/'run.json').exists() or list(out.glob('frame_*')):raise FileExistsError(out)
    w,h=map(int,args.depth_size.split('x')); times=list(map(float,args.times.split(',')))
    pipe=rs.pipeline();cfg=rs.config();ctx=rs.context();sensor=None; restore=[];advanced=None;adv_json=None
    if args.bag:
        cfg.enable_device_from_file(str(Path(args.bag).resolve()),False)
    else:
        # Exact serial prevents opening a different device.
        devices=[d for d in ctx.query_devices() if d.get_info(rs.camera_info.serial_number)=='420122071084']
        if len(devices)!=1:raise RuntimeError('Expected authorized D435i')
        device=devices[0];sensor=device.first_depth_sensor()
        write_json(out/'sensor_before.json',options(sensor))
        cfg.enable_device('420122071084')
        cfg.enable_stream(rs.stream.depth,w,h,rs.format.z16,args.fps)
        cfg.enable_stream(rs.stream.color,1280,720,rs.format.rgb8 if args.mode=='viewer' else rs.format.bgr8,args.color_fps or args.fps)
    started=False; records=[]; filters=make_filters(args.mode=='viewer');align=rs.align(rs.stream.color)
    colorizer=rs.colorizer()
    for k,v in [(rs.option.color_scheme,0),(rs.option.histogram_equalization_enabled,1),(rs.option.min_distance,0),(rs.option.max_distance,6)]:colorizer.set_option(k,v)
    run=dict(args=vars(args),timestamp_jst=datetime.now(timezone(timedelta(hours=9))).isoformat(),sdk=getattr(rs,'__version__','unknown'),common_visualization=dict(min_m=.1,max_m=1.,colormap='OpenCV TURBO',invalid='black'),roi=dict(normalized_xyxy=[.10,.20,.40,.80],kind='manual diagnostic book interior; not segmentation'),filter_options={n:options(f) for n,f in filters})
    def emit(tag,elapsed,raw,color,aligned,final,stages,rec):
        folder=out/f'frame_{tag}'; folder.mkdir(exist_ok=False)
        raw_a=np.asanyarray(raw.get_data()).copy(); aligned_a=np.asanyarray(aligned.get_data()).copy()
        rgb=np.asanyarray(color.get_data()).copy()
        if color.profile.format()==rs.format.rgb8:rgb=cv2.cvtColor(rgb,cv2.COLOR_RGB2BGR)
        cv2.imwrite(str(folder/'rgb.png'),rgb)
        save_stage(folder,'01_raw',raw_a,scale);save_stage(folder,'02_aligned',aligned_a,scale)
        for n,a in stages.items():save_stage(folder,'03_'+n,a,scale,'disparity' if n in ('disparity','spatial','temporal') else 'z16_count')
        final_a=np.asanyarray(final.get_data()).copy();save_stage(folder,'04_final_camera',final_a,scale)
        save_stage(folder,'05_meters',final_a.astype(np.float64)*scale,scale,'m')
        cv2.imwrite(str(folder/'06_viewer_colorizer.png'),cv2.cvtColor(np.asanyarray(colorizer.colorize(final).get_data()),cv2.COLOR_RGB2BGR))
        np.save(folder/'06_visualization_bgr.npy',vis(final_a,scale,True))
        # Viewer output remains in the native depth coordinate frame. Only
        # production aligned output can use the RGB book rectangle directly.
        if args.mode=='production':
            mask=roi_mask(final_a.shape);valid=final_a[mask&(final_a>0)]
            med=int(np.median(valid)) if valid.size else 0
            ranged=final_a.copy();ranged[~mask | (ranged<med-30) | (ranged>med+30)]=0
            save_stage(folder,'07_pointcloud_input_roi_proxy',ranged,scale)
            yy,xx=np.nonzero(ranged);z=ranged[yy,xx].astype(float)*scale;i=intrinsics(final)
            points=np.c_[(xx-i['ppx'])/i['fx']*z,(yy-i['ppy'])/i['fy']*z,z]
            np.save(folder/'07_pointcloud_roi_proxy_xyz_m.npy',points)
            cv2.imwrite(str(folder/'book_roi_proxy.png'),mask.astype(np.uint8)*255)
        write_json(folder/'metadata.json',rec)
        print(args.condition,tag,round(elapsed,3),'raw_valid',round(float((raw_a>0).mean()),4),'final_valid',round(float((final_a>0).mean()),4),flush=True)
    executor=ThreadPoolExecutor(max_workers=1);futures=[]
    try:
        if sensor:
            if any(v.startswith('visual_preset=') for v in args.option):
                advanced=rs.rs400_advanced_mode(device);adv_json=advanced.serialize_json()
                write_json(out/'advanced_before.json',json.loads(adv_json))
            for spec in args.option:
                name,value=spec.split('=');opt=getattr(rs.option,name)
                if name not in ['visual_preset','laser_power','emitter_enabled','exposure','enable_auto_exposure','gain']:raise ValueError(name)
                restore.append((opt,sensor.get_option(opt)))
                sensor.set_option(opt,float(value))
        begin=time.monotonic(); profile=pipe.start(cfg);started=True;started_at=time.monotonic()
        dev=profile.get_device();scale=dev.first_depth_sensor().get_depth_scale()
        if args.bag:dev.as_playback().set_real_time(False)
        run.update(start_duration_s=started_at-begin,depth_scale=scale,device={str(k):dev.get_info(k) for k in [rs.camera_info.name,rs.camera_info.serial_number,rs.camera_info.firmware_version]},sensors=[dict(name=s.get_info(rs.camera_info.name),options=options(s)) for s in dev.query_sensors()])
        run['streams']=[dict(stream=str(s.stream_type()),format=str(s.format()),fps=s.fps(),width=s.as_video_stream_profile().width(),height=s.as_video_stream_profile().height()) for s in profile.get_streams() if s.is_video_stream_profile()]
        target=0; first_ts=None;count=0
        while target<len(times):
            frames=pipe.wait_for_frames(10000); count+=1
            raw=frames.get_depth_frame();color=frames.get_color_frame()
            if not raw or not color:continue
            if first_ts is None:first_ts=raw.get_timestamp()
            elapsed=(raw.get_timestamp()-first_ts)/1000. if args.bag else time.monotonic()-started_at
            # Continuous temporal history for Viewer reproduction; fresh filters
            # per frame in production reproduction, exactly as source helper.
            aligned=align.process(frames).get_depth_frame()
            proc_input=raw if args.mode=='viewer' else aligned
            final,stages=process(proc_input,filters if args.mode=='viewer' else make_filters(False))
            if elapsed<times[target] and count!=11:continue
            tag='production_frame11' if count==11 and elapsed<times[target] else f't{times[target]:g}'
            if tag!='production_frame11':target+=1
            rec=dict(tag=tag,elapsed_s=elapsed,frames_seen=count,raw=meta(raw),color=meta(color),aligned=meta(aligned),final=meta(final),depth_scale=scale)
            records.append(rec)
            futures.append(executor.submit(emit,tag,elapsed,raw,color,aligned,final,stages,rec))
        run['status']='ok'
    except BaseException as e:
        run['status']='error';run['error']=repr(e);raise
    finally:
        if started:pipe.stop()
        executor.shutdown(wait=True)
        failures=[]
        if advanced is not None and adv_json:
            try:advanced.load_json(adv_json)
            except Exception as e:failures.append(str(e))
        for opt,value in reversed(restore):
            try:sensor.set_option(opt,value)
            except Exception as e:failures.append(str(e))
        if sensor:run['sensor_after_restore']=options(sensor)
        if advanced is not None and adv_json:
            run['advanced_restored_equal']=json.loads(advanced.serialize_json())==json.loads(adv_json)
            write_json(out/'advanced_after.json',json.loads(advanced.serialize_json()))
        run['restore_errors']=failures;run['records']=records
        write_json(out/'run.json',run)
        for future in futures:future.result()
        if failures:raise RuntimeError(f'Restore failed: {failures}')

if __name__=='__main__':main()
