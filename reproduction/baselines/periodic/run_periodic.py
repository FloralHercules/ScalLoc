"""Frozen native SLAM trajectories with causal window-end map pose resets.

This is external georeferencing replay, not feedback into native SLAM mapping.
Only the frame-zero pose/height is an inference input. Native caches may include
offline SLAM optimization. All failed frames remain in evaluation.
"""
import argparse, hashlib, json, math, os, sys, time
from dataclasses import asdict
from pathlib import Path
import cv2
import numpy as np
import rasterio
from rasterio.vrt import WarpedVRT
from rasterio.enums import Resampling
from scipy.spatial.transform import Rotation
import torch
from benchmark_common import load_sequence, evaluate_sequence, summarize_result_root
from benchmark_common.dataset import RasterPair, read_rgb, dji_attitude_from_camera_c2w_enu
from benchmark_common.metrics import Prediction
from benchmark_common.framewise import _rotate_and_center_crop

HERE=Path(__file__).resolve().parent
from baseline_runtime import resource, source_path, repository_root
REMOTE=repository_root()

def save(path,obj):
    path=Path(path);path.parent.mkdir(parents=True,exist_ok=True)
    tmp=path.with_suffix(path.suffix+'.tmp')
    tmp.write_text(json.dumps(obj,indent=2,allow_nan=False),encoding='utf-8');tmp.replace(path)

def window_ends(n,size=12,stride=11):
    # One shared frame; include a shortened final window, skip overlap-only tail.
    return sorted({min(s+size,n)-1 for s in range(0,n,stride) if min(s+size,n)-s>=2})

def baseline(cache,seed,n):
    info=json.loads((cache/'info.json').read_text())
    p0=np.array([seed.easting,seed.northing,seed.abs_height_m],float)
    r0=seed.camera_c2w_enu
    pp=np.repeat(p0[None],n,axis=0);rr=np.repeat(r0[None],n,axis=0)
    valid=np.zeros(n,bool)
    diag={'native_cache':info,'initialization':'frame_zero_pose; hold until native tracking starts',
          'scale_policy':'first_relative_height / native_ground_plane_distance',
          'native_cache_is_offline':True,'later_gt_used_for_georeferencing':False}
    if not info['raw_file'] or info['scale'] is None:
        diag['failure']='native_trajectory_or_metric_ground_plane_unavailable'
        return pp,rr,valid,diag
    path=cache/info['raw_file']
    assert hashlib.sha256(path.read_bytes()).hexdigest()==info['raw_sha256']
    if info['method']=='VGGT-SLAM':
        raw=np.loadtxt(path,ndmin=2);byid={int(round(x[0])):x for x in raw}
        ids=np.array(sorted(byid));raw=np.stack([byid[i] for i in ids])
        xyz=raw[:,1:4];rot=Rotation.from_quat(raw[:,4:8]).as_matrix()
        # VGGT cache scale already uses only first-frame height.
        scale=float(info['scale'])
    elif info['method']=='DROID-SLAM':
        raw=np.load(path);ids=np.arange(len(raw));xyz=raw[:,:3]
        rot=Rotation.from_quat(raw[:,3:7]).as_matrix()
        plane=info['inherited_scale_metadata']['ground_plane']['z_ax_by_c']
        distance=abs(plane[2])/np.linalg.norm([plane[0],plane[1],-1.0])
        scale=seed.rel_height_m/distance
    else:
        raw=np.loadtxt(path,ndmin=2)
        # Adapter writes EuRoC nanoseconds at synthetic 1000 Hz.
        stamp=np.where(np.abs(raw[:,0])>1e5,raw[:,0],raw[:,0]*1e9)
        byid={int(round(s/1e6)):row for s,row in zip(stamp,raw)}
        ids=np.array(sorted(i for i in byid if 0<=i<n))
        if not len(ids):raise ValueError('no_ORB_timestamps_match')
        raw=np.stack([byid[i] for i in ids]);xyz=raw[:,1:4]
        rot=Rotation.from_quat(raw[:,4:8]).as_matrix()
        plane=info['inherited_scale_metadata']['ground_plane']['z_ax_by_c']
        distance=abs(plane[2])/np.linalg.norm([plane[0],plane[1],-1.0])
        scale=seed.rel_height_m/distance
    if not np.isfinite(scale) or scale<=0:raise ValueError('invalid_initial_scale')
    assert np.all((ids>=0)&(ids<n))
    align=r0@rot[0].T
    pp[ids]=p0+scale*(xyz-xyz[0])@align.T
    rr[ids]=np.einsum('ij,njk->nik',align,rot);valid[ids]=True
    for i in range(1,n):
        if not valid[i]:pp[i]=pp[i-1];rr[i]=rr[i-1]
    diag.update(scale_m_per_native_unit=float(scale),native_first_index=int(ids[0]),native_valid_frames=int(valid.sum()))
    return pp,rr,valid,diag

class Maps(RasterPair):
    def __init__(self,dop,dsm):
        self.dop_path=Path(dop);self.dsm_path=Path(dsm)
        self.dop=rasterio.open(dop);self.source_dsm=rasterio.open(dsm)
        self.dsm=WarpedVRT(self.source_dsm,crs=self.dop.crs,transform=self.dop.transform,
            width=self.dop.width,height=self.dop.height,resampling=Resampling.bilinear,
            src_nodata=self.source_dsm.nodata,nodata=float('nan'),dtype='float32')
    def crop_centered(self,easting,northing,size_px):
        # WarpedVRT does not support boundless reads. Read intersecting windows
        # then pad both images consistently onto the requested map grid.
        from rasterio.windows import Window
        from benchmark_common.dataset import RasterCrop
        row,col=self.dop.index(easting,northing)
        x=int(round(col-size_px/2));y=int(round(row-size_px/2));s=int(size_px)
        win=Window(x,y,s,s);rgb=np.zeros((s,s,3),np.uint8);z=np.full((s,s),np.nan,np.float32)
        x0=max(0,x);y0=max(0,y);x1=min(self.dop.width,x+s);y1=min(self.dop.height,y+s)
        if x1>x0 and y1>y0:
            w=Window(x0,y0,x1-x0,y1-y0);sl=(slice(y0-y,y1-y),slice(x0-x,x1-x))
            rgb[sl]=np.moveaxis(self.dop.read([1,2,3],window=w),0,-1)
            z[sl]=self.dsm.read(1,window=w)
        return RasterCrop(rgb,z,self.dop.window_transform(win),self.crs)
    def close(self):
        self.dsm.close();self.source_dsm.close();self.dop.close()

def build_matcher():
    sys.path.insert(0,str(source_path("MINIMA")))
    from MINIMA_match1 import MINIMA_Init,MINIMA_match
    old=os.getcwd();os.chdir(REMOTE)
    try:model=MINIMA_Init('MINIMA_Roma')
    finally:os.chdir(old)
    def match(q,m):
        np.random.seed(42);torch.manual_seed(42);torch.cuda.manual_seed_all(42)
        a,b,c=MINIMA_match(cv2.cvtColor(q,cv2.COLOR_RGB2BGR),cv2.cvtColor(m,cv2.COLOR_RGB2BGR),model,'','',False,False)
        return np.asarray(a,float).reshape(-1,2),np.asarray(b,float).reshape(-1,2),np.asarray(c,float)
    return match

def pnp(query,map_pts,crop,k):
    xyz,valid=crop.sample_xyz(map_pts);valid &= np.isfinite(query).all(1)
    q=query[valid];xyz=xyz[valid]
    if len(xyz)<12:raise ValueError('insufficient_DSM_2D3D_matches')
    # Center UTM coordinates before PnP to retain numerical precision.
    origin=np.median(xyz,axis=0);local=xyz-origin
    cv2.setRNGSeed(42)
    ok,rv,tv,ins=cv2.solvePnPRansac(local,q,k,None,iterationsCount=10000,
        reprojectionError=5.0,confidence=0.999,flags=cv2.SOLVEPNP_SQPNP)
    if not ok or ins is None or len(ins)<12:raise ValueError('pnp_insufficient_inliers')
    ix=ins.ravel();ok,rv,tv=cv2.solvePnP(local[ix],q[ix],k,None,rv,tv,True,flags=cv2.SOLVEPNP_ITERATIVE)
    if not ok:raise ValueError('pnp_refinement_failed')
    wc=cv2.Rodrigues(rv)[0];rc=wc.T;center=origin-rc@tv.ravel()
    proj=cv2.projectPoints(local[ix],rv,tv,k,None)[0].reshape(-1,2)
    rmse=float(np.sqrt(np.mean(np.sum((proj-q[ix])**2,axis=1))))
    positive=float(np.mean(((wc@local[ix].T).T+tv.ravel())[:,2]>0))
    return center,rc,{'inliers':len(ix),'valid_matches':len(xyz),'reprojection_rmse_px':rmse,'positive_depth_fraction':positive}

def localize(image,pos,rot,seed,maps,k,matcher,crop_size):
    # Ground datum and camera calibration are fixed from first-frame metadata.
    ground=seed.abs_height_m-seed.rel_height_m
    forward=rot[:,2];down=-float(forward[2])
    if down<=0.02:raise ValueError('predicted_camera_not_downward')
    height=pos[2]-ground
    if height<=1:raise ValueError('predicted_height_invalid')
    footprint=pos[:2]+forward[:2]*(height/down)
    yaw,pitch,_=dji_attitude_from_camera_c2w_enu(rot)
    crop=_rotate_and_center_crop(maps.crop_centered(*footprint,int(crop_size*2)),yaw,crop_size)
    q=read_rgb(image);qr=0.4;gsd=height/down/k[0,0];mr=qr*maps.gsd_m/gsd
    # Preserve fixed map-search extent; resize only matcher input.
    qm=cv2.resize(q,None,fx=qr,fy=qr,interpolation=cv2.INTER_AREA)
    mm=cv2.resize(crop.image_rgb,None,fx=mr,fy=mr,interpolation=cv2.INTER_AREA if mr<1 else cv2.INTER_LINEAR)
    a,b,c=matcher(qm,mm)
    good=np.isfinite(a).all(1)&np.isfinite(b).all(1)&np.isfinite(c)
    a=a[good]/qr;b=b[good]/mr
    center,rotation,diag=pnp(a,b,crop,k)
    py,pp,pr=dji_attitude_from_camera_c2w_enu(rotation)
    yaw_delta=abs((py-yaw+180)%360-180)
    innovation=float(np.linalg.norm(center[:2]-pos[:2]))
    diag.update(position_innovation_m=innovation,yaw_innovation_deg=float(yaw_delta),
        height_m=float(center[2]),pitch_deg=float(pp),roll_deg=float(pr),crop_center=footprint.tolist())
    reason=''
    if not np.isfinite(center).all():reason='nonfinite_pose'
    elif diag['positive_depth_fraction']<0.95:reason='cheirality'
    elif diag['reprojection_rmse_px']>5:reason='reprojection_error'
    elif innovation>crop_size*maps.gsd_m*0.5:reason='position_innovation'
    elif yaw_delta>90:reason='yaw_innovation'
    elif abs(pp-pitch)>20:reason='pitch_innovation'
    elif abs(center[2]-seed.abs_height_m)>0.75*seed.rel_height_m:reason='height_innovation'
    diag['accepted']=not reason;diag['reason']=reason
    return center,rotation,diag

def infer(images,seed,k,base_p,base_r,valid,maps,matcher,args):
    n=len(images);outp=base_p.copy();outr=base_r.copy();events=[]
    # Incremental native motion is applied to the last corrected world pose.
    # Missing poses give zero motion; resumed native motion uses last valid pose.
    current_p=base_p[0].copy();current_r=base_r[0].copy();ends=set(window_ends(n,args.window,args.stride))
    for i in range(1,n):
        delta_p=base_r[i-1].T@(base_p[i]-base_p[i-1])
        delta_r=base_r[i-1].T@base_r[i]
        current_p=current_p+current_r@delta_p;current_r=current_r@delta_r
        if i in ends:
            t=time.perf_counter();event={'frame_index':i,'accepted':False,'native_tracking_available':bool(valid[i])}
            try:
                p,r,detail=localize(images[i],current_p,current_r,seed,maps,k,matcher,args.crop_size)
                event.update(detail)
                if event['accepted']:current_p=p;current_r=r
            except (ValueError,cv2.error) as e:event['reason']=str(e)
            torch.cuda.synchronize();event['seconds']=time.perf_counter()-t;events.append(event)
            print(json.dumps({'event':'correction',**event}),flush=True)
        outp[i]=current_p;outr[i]=current_r
    return outp,outr,events

def predictions(pp,rr,valid,events):
    accepted={e['frame_index'] for e in events if e['accepted']}
    costs={e['frame_index']:e['seconds'] for e in events}
    result=[]
    for i,(p,r) in enumerate(zip(pp,rr)):
        yaw,pitch,roll=dji_attitude_from_camera_c2w_enu(r)
        result.append(Prediction(i,float(p[0]),float(p[1]),float(yaw),bool(valid[i] or i in accepted),
            costs.get(i,0.0),'periodic_map_reset' if i in accepted else 'native_relative_propagation',
            '' if valid[i] else 'native_tracking_unavailable',float(p[2]),float(pitch),float(roll)))
    return result

def main():
    p=argparse.ArgumentParser();p.add_argument('--output',type=Path,required=True)
    p.add_argument('--methods',nargs='+',default=['VGGT-SLAM','DROID-SLAM','ORB-SLAM3'])
    p.add_argument('--sequences',nargs='*');p.add_argument('--max-frames',type=int,default=0)
    p.add_argument('--window',type=int,default=12);p.add_argument('--stride',type=int,default=11)
    p.add_argument('--crop-size',type=int,default=1024);p.add_argument('--preflight-only',action='store_true')
    args=p.parse_args();args.output.mkdir(parents=True,exist_ok=True)
    cv2.setNumThreads(4);torch.set_num_threads(4)
    maps=Maps(resource("reference_map"),resource("dsm_map"))
    tasks=[]
    for method in args.methods:
        for cache in sorted((resource("native_cache")/method).iterdir()):
            if args.sequences and cache.name not in args.sequences:continue
            info=json.loads((cache/'info.json').read_text());n=info['frames']
            if args.max_frames:n=min(n,args.max_frames)
            tasks.append((method,cache,n))
    protocol={'kind':'external_causal_map_correction_on_frozen_native_SLAM',
        'later_GT_used':False,'matcher':'MINIMA_RoMa','correction':'full_SE3_reset_at_window_end_then_relative_motion',
        'scale_update_from_PnP':False,'window':args.window,'stride':args.stride,'crop_size_px':args.crop_size,
        'gates':{'min_inliers':12,'max_reprojection_px':5,'min_positive_depth':0.95,
                 'max_xy_innovation_half_crop':True,'max_yaw_deg':90,'max_pitch_deg':20,'height_fraction':0.75},
        'DSM_resampling':'bilinear WarpedVRT onto DOP EPSG:32649 grid',
        'missing_native_policy':'hold pose and still attempt scheduled map localization; count all frames',
        'initialization':'first-frame GT XYZ/attitude/height, native ground-plane scale; ORB delayed start holds first pose',
        'limitations':['native caches may include offline optimization','DROID/ORB native ground planes fitted using sequence map',
                      'external map correction does not feed factors back into native SLAM','DSM may not cover entire DOP'],
        'expected_tasks':len(tasks),'expected_frames':sum(t[2] for t in tasks),
        'expected_corrections':sum(len(window_ends(t[2],args.window,args.stride)) for t in tasks),
        'script_sha256':hashlib.sha256(Path(__file__).read_bytes()).hexdigest()}
    save(args.output/'protocol.json',protocol);print(json.dumps(protocol),flush=True)
    matcher=None;start=time.perf_counter();done=0
    for method,cache,n in tasks:
        out=args.output/method/cache.name
        if (out/'completed.json').exists():done+=1;continue
        seq=load_sequence(resource("dataset_root")/cache.name)
        info=json.loads((cache/'info.json').read_text())
        assert len(seq.frames)==info['frames']
        assert [f.name for f in seq.frames]==info['images']
        if args.max_frames:seq=load_sequence(seq.root,max_frames=args.max_frames)
        # Reconstruct from full native cache, then cut only for timing pilot.
        bp,br,valid,diag=baseline(cache,seq.frames[0],info['frames']);bp=bp[:n];br=br[:n];valid=valid[:n]
        save(out/'baseline_provenance.json',diag)
        if args.preflight_only:
            done+=1;continue
        if matcher is None:matcher=build_matcher();print('MATCHER_READY',flush=True)
        began=time.perf_counter();print(json.dumps({'event':'sequence_start','method':method,'sequence':cache.name,'frames':n}),flush=True)
        pp,rr,events=infer([f.image_path for f in seq.frames],seq.frames[0],seq.calibration.matrix,bp,br,valid,maps,matcher,args)
        # Freeze predictions before evaluating any later-frame labels.
        out.mkdir(parents=True,exist_ok=True);np.savez_compressed(out/'predictions_frozen.npz',positions=pp,rotations=rr,native_valid=valid)
        save(out/'corrections.json',events)
        evaluate_sequence(method+'-first-frame',seq,predictions(bp,br,valid,[]),args.output/'baseline'/method/cache.name,metadata=diag)
        _,metrics=evaluate_sequence(method+'-periodic-PnP',seq,predictions(pp,rr,valid,events),out,metadata={
            'correction_attempts':len(events),'accepted_corrections':sum(e['accepted'] for e in events),
            'native_valid_frames':int(valid.sum()),'only_correction_runtime':True,'protocol':protocol['kind']})
        elapsed=time.perf_counter()-began;done+=1
        summary={'method':method,'sequence':cache.name,'frames':n,'attempts':len(events),
            'accepted':sum(e['accepted'] for e in events),'elapsed_sec':elapsed,'position_ME_m':metrics['position_mean_error_m']}
        save(out/'completed.json',summary);save(args.output/'progress.json',{'done':done,'total':len(tasks),'elapsed_sec':time.perf_counter()-start,'last':summary})
        print(json.dumps({'event':'sequence_done',**summary}),flush=True)
    if not args.preflight_only:
        for method in args.methods:
            for root,label in [(args.output/method,method+'-periodic-PnP'),(args.output/'baseline'/method,method+'-first-frame')]:
                report=summarize_result_root(root,method=label)
                # Legacy helper incorrectly equates presence of a CSV with
                # successful tracking. Replace that claim with explicit counts.
                report.pop('successful_trajectory_count',None)
                report.pop('all_trajectories_successful',None)
                provenance=[json.loads(f.read_text()) for f in (args.output/method).glob('*/baseline_provenance.json')]
                report['completed_trajectory_count']=len(provenance)
                report['native_trajectory_unavailable_count']=sum('failure' in d for d in provenance)
                report['native_full_coverage_sequence_count']=sum(d.get('native_valid_frames',0)==d['native_cache']['frames'] for d in provenance)
                report['failure_fill_policy']='hold_last_pose; scheduled_map_resets_still_attempted' if 'periodic' in label else 'hold_last_pose'
                report['runtime_scope']='map_correction_only; cached_SLAM_runtime_excluded'
                save(root/'batch_metrics.json',report)
    save(args.output/'completed.json',{'tasks':done,'expected':len(tasks),'elapsed_sec':time.perf_counter()-start,'preflight':args.preflight_only})
    maps.close()

if __name__=='__main__':main()
