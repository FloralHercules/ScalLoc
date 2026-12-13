"""E1 calibrated Homography baseline; no VGGT or DSM, including motion.

First-frame geographic state initializes a causal constant-velocity prior.
Later input metadata is restricted to pitch/relative height. The evaluation
reference is only read when emitting error columns and is never used by gates.
"""
import argparse
import csv
import json
import math
import os
from pathlib import Path
import time
import traceback
from types import SimpleNamespace
os.environ.setdefault("OPENCV_IO_MAX_IMAGE_PIXELS", str(2**40))
import cv2
import numpy as np
import pandas as pd
import yaml
from common import DEFAULT_CONFIG, FROZEN, REPO_ROOT, load_base, write_json, selected_sequences, errors_summary, SOURCE_SHA256
from geometry import planar_pose


def initialize(base,out):
    base.seed_everything(42)
    legacy=base.load_module_from_path('legacy_planar_runtime',base.ROOT/'绝了卧槽_MINIMA_SE2.py')
    opt=SimpleNamespace(device='cuda',pose_priori='yp',Ref_type=base.REF_TYPE,
                        resize_ratio=1.,crop_size_m=1200,crop_gain=1,save_dir=str(out))
    config=yaml.safe_load((base.ROOT/'data/Regions_params/changsha.yaml').read_text())
    full,_,_,_=legacy.load_config_parameters_new(config,opt,base.REGION_NAME)
    if full is None:raise RuntimeError('Satellite reference failed to load')
    from Matching_Models.MINIMA.MINIMA_match1 import MINIMA_Init, MINIMA_match
    matcher=MINIMA_Init(base.MINIMA_METHOD)
    return legacy, config, full, matcher, MINIMA_match


def infer_frame(base, runtime, image, prior_xy, prior_yaw, pitch, height, out):
    legacy, config, full, matcher, match=runtime
    h,w=image.shape[:2]
    down=abs(pitch)
    if not (0.1<down<89.9 and height>0):
        return None, dict(accepted=False,reason='invalid_onboard_prior',match_calls=0)
    distance=min(height/max(math.tan(math.radians(down)),1e-12),
                 base.SATELLITE_MAX_PITCH_GROUND_RANGE_M)
    center=prior_xy+distance*np.array([math.sin(math.radians(prior_yaw)),math.cos(math.radians(prior_yaw))])
    sat,oe,on,gsd,inside,meta=base.crop_satellite_tile_at_utm_like_ly(
        full,config,*center,base.MULTIFRAME_SATELLITE_TILE_SIZE_PX)
    sat_input,_,inverse,_=base.rotate_satellite_tile_with_ly_context(
        legacy,full,sat,meta,prior_yaw)
    thermal=legacy.make_raw_thermal_bgr(image,np.full((h,w),255,np.uint8))
    a,b,conf=match(thermal,sat_input,matcher,str(out),'unused.jpg',False,False)
    a,b,conf=np.asarray(a).reshape(-1,2),np.asarray(b).reshape(-1,2),np.asarray(conf)
    b=b@inverse[:,:2].T+inverse[:,2]
    keep=(np.isfinite(a).all(axis=1)&np.isfinite(b).all(axis=1)&np.isfinite(conf)
          &(conf>=base.MINIMA_MIN_CONF)&(a[:,0]>=0)&(a[:,0]<w)&(a[:,1]>=0)&(a[:,1]<h)
          &(b[:,0]>=0)&(b[:,0]<sat.shape[1])&(b[:,1]>=0)&(b[:,1]<sat.shape[0]))
    a,b,conf=a[keep],b[keep],conf[keep]
    ids=base._dual_grid_balanced_indices(a,b,conf,(h,w),sat.shape[:2])
    a,b=a[ids],b[ids]
    anchor_origin=np.array([oe+sat.shape[1]*gsd/2,on-sat.shape[0]*gsd/2])
    xy=base.pixels_to_utm(b,oe,on,gsd)-anchor_origin
    cal=base.VGGT_FIXED_SOURCE_INTRINSICS
    K=np.array([[cal['fx']*w/cal['width'],0,cal['cx']*w/cal['width']],
                [0,cal['fy']*h/cal['height'],cal['cy']*h/cal['height']],[0,0,1.]])
    pose,stats=planar_pose(a,xy,K)
    stats.update(match_calls=1,crop_inside=inside,crop_center_e=float(center[0]),
                 crop_center_n=float(center[1]))
    if pose is None:return None,stats
    estimate=pose['center'][:2]+anchor_origin
    yaw=pose['yaw']
    # Gates operate only on allowed priors and estimated pose; no GT selection.
    reasons=[]
    if not .25*height<=pose['center'][2]<=4*height:reasons.append('height_inconsistent')
    if abs(base.wrap_deg(yaw-prior_yaw))>90:reasons.append('yaw_innovation')
    if abs(pose['pitch']-pitch)>20:reasons.append('pitch_inconsistent')
    if np.linalg.norm(estimate-prior_xy)>.5*base.MULTIFRAME_SATELLITE_TILE_SIZE_PX*gsd:
        reasons.append('position_innovation_half_crop')
    stats.update(candidate_e=float(estimate[0]),candidate_n=float(estimate[1]),candidate_yaw=yaw)
    if reasons:return None,dict(stats,accepted=False,reason=';'.join(reasons))
    return (estimate,yaw),stats


def run_sequence(base,runtime,name,out,max_frames=0):
    base.seed_everything(42)
    folder=base.DATASET_ROOT/name
    paths=sorted(p for p in (folder/'Thermal').iterdir() if p.suffix.lower() in ['.jpg','.png'])
    expected_images=len(paths)
    if max_frames:paths=paths[:max_frames]
    records=pd.read_csv(folder/'Thermal_info.csv')
    by_name={Path(str(r['filename'])).stem:r for _,r in records.iterrows()}
    first=by_name[paths[0].stem]
    legacy, config,_,_,_=runtime
    initial=np.asarray(legacy.deg2utm(base.REGION_NAME,config,float(first['lon']),float(first['lat'])))
    history=[(0,initial,float(first['yaw']))]
    rows=[];log=[];started=time.time();calls=0
    out.mkdir(parents=True,exist_ok=True)
    for i,path in enumerate(paths):
        begin=time.perf_counter()
        record=by_name[path.stem]
        if i==0:
            xy,yaw=initial.copy(),float(first['yaw'])
            stats=dict(accepted=True,reason='known_initial_state',match_calls=0)
        else:
            t1,p1,y1=history[-1]
            if len(history)>1:
                t0,p0,y0=history[-2]
                dt=max(t1-t0,1)
                prior_xy=p1+(i-t1)*(p1-p0)/dt
                prior_yaw=base.wrap_deg(y1+(i-t1)*base.wrap_deg(y1-y0)/dt)
            else:prior_xy,prior_yaw=p1.copy(),y1
            estimate=None
            image=cv2.imread(str(path),cv2.IMREAD_UNCHANGED)
            if image is None:
                stats=dict(accepted=False,reason='image_read_failed',match_calls=0)
            else:
                try:
                    estimate,stats=infer_frame(base,runtime,image,prior_xy,prior_yaw,
                        float(record['pitch']),float(record['rel_height']),out)
                except Exception as exc:
                    stats=dict(accepted=False,reason='inference_exception',error=str(exc),
                               trace=traceback.format_exc(),match_calls=0)
            if estimate is None:xy,yaw=prior_xy,prior_yaw
            else:
                xy,yaw=estimate
                history.append((i,xy.copy(),float(yaw)))
                history=history[-2:]
        calls+=stats['match_calls']
        # EVALUATION ONLY: these quantities never enter inference or history.
        e,n=legacy.deg2utm(base.REGION_NAME,config,float(record['lon']),float(record['lat']))
        position_error=float(np.linalg.norm(xy-[e,n]))
        yaw_error=abs(base.wrap_deg(yaw-float(record['yaw'])))
        rows.append(dict(frame=path.stem,frame_index=i,gt_easting=e,gt_northing=n,
            gt_yaw_deg=float(record['yaw']),corrected_easting=float(xy[0]),corrected_northing=float(xy[1]),
            corrected_yaw_deg=yaw,corrected_position_error_m=position_error,
            corrected_yaw_error_deg=yaw_error,anchor_accepted=stats['accepted'],
            initialized=(i==0),frame_compute_sec=time.perf_counter()-begin))
        log.append(dict(frame=path.stem,frame_index=i,**stats))
        if i%10==0:
            write_json(out/'frame_progress.json',dict(frame=i+1,expected=len(paths),match_calls=calls))
    pd.DataFrame(rows).to_csv(out/'trajectory_per_frame_comparison.csv',index=False)
    pd.DataFrame(log).to_csv(out/'anchor_diagnostics.csv',index=False)
    errors=[r['corrected_position_error_m'] for r in rows]
    yaw_errors=[r['corrected_yaw_error_deg'] for r in rows]
    summary=errors_summary(errors,yaw_errors)
    summary.update(sequence=name,expected_images=expected_images,pilot_truncated=bool(max_frames),
        match_calls=calls,accepted_matches=sum(r['anchor_accepted'] for r in rows[1:]),
        failed_matches=sum(not r['anchor_accepted'] for r in rows[1:]),
        inference_exceptions=sum(r['reason']=='inference_exception' for r in log),
        runtime_sec=time.time()-started)
    write_json(out/'metrics.json',summary)
    if summary['inference_exceptions']:
        # CSV retains all frames, but numerical results aren't accepted as a
        # completed experiment until infrastructure errors are investigated.
        raise RuntimeError(f"{summary['inference_exceptions']} inference exceptions; inspect diagnostics")
    write_json(out/'revision_completed.json',summary)
    return summary


def main():
    ap=argparse.ArgumentParser()
    ap.add_argument('--root',help='Generated compatibility workspace; defaults to runtime config')
    ap.add_argument('--config',default=str(DEFAULT_CONFIG))
    ap.add_argument('--repo-root')
    ap.add_argument('--source',default=str(FROZEN/'ScalLoc1.py'))
    ap.add_argument('--output',default=str(REPO_ROOT/'outputs/reproduction/planar'/'E1_planar_full'))
    ap.add_argument('--sequences',default='')
    ap.add_argument('--max-sequences',type=int,default=0)
    ap.add_argument('--max-frames',type=int,default=0)
    args=ap.parse_args();out=Path(args.output).resolve();out.mkdir(parents=True,exist_ok=True)
    base=load_base(args.root,args.source,args.config,args.repo_root,require_vggt=False);names=selected_sequences(base,args)
    protocol=dict(method='Planar-H',source_sha256=SOURCE_SHA256,sequences=names,max_frames=args.max_frames,
        uses_vggt=False,uses_dsm=False,known_initial='position,yaw,height',
        later_inputs=['thermal image','relative height','camera pitch','fixed K','satellite map'],
        search='1024px fixed crop centred on propagated position plus pitch footprint; propagated yaw rotation',
        plane='Z=0 local metric map plane; no DSM; estimated camera height checked against onboard relative height',
        fallback='constant velocity from last two accepted estimates; hold if only initial estimate',
        pose='calibrated world-plane-to-image H decomposition + planar reprojection refinement',
        gates=dict(homography_px=5,min_inliers=12,min_inlier_ratio=.16,positive_depth=.95,
                   height_ratio=[.25,4],pitch_delta=20,yaw_delta=90,xy_delta_half_crop=True))
    pp=out/'protocol.json'
    if pp.exists() and json.loads(pp.read_text())!=protocol:raise RuntimeError('Output protocol mismatch')
    write_json(pp,protocol);runtime=initialize(base,out)
    start=time.time();summaries=[];failures=[]
    for name in names:
        mark=out/name/'revision_completed.json'
        try:
            if mark.exists():summary=json.loads(mark.read_text())
            else:summary=run_sequence(base,runtime,name,out/name,args.max_frames)
            summaries.append(summary)
        except Exception as exc:
            failures.append(dict(sequence=name,error=str(exc),trace=traceback.format_exc()))
            write_json(out/name/'revision_failed.json',failures[-1])
        write_json(out/'progress.json',dict(expected=len(names),completed=len(summaries),failures=failures,
                    current=name,elapsed_sec=time.time()-start))
        pd.DataFrame(summaries).to_csv(out/'sequence_metrics.csv',index=False)
        print(json.dumps(dict(completed=len(summaries),expected=len(names),failed=len(failures),sequence=name)),flush=True)
    write_json(out/'completed.json',dict(expected=len(names),completed=len(summaries),failures=failures,
                    elapsed_sec=time.time()-start))
    if failures:raise SystemExit(2)


if __name__=='__main__':main()
