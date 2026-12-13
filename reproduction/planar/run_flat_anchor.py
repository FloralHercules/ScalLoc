"""E2: remove surface relief, retaining original estimated ground/poses.

All anchor branches consume the same flattened prediction/geometry. This is
NOT a no-VGGT baseline: VGGT camera motion, confidence and plane remain.
"""
import argparse
import copy
import json
from pathlib import Path
import time
import traceback
import numpy as np
from common import DEFAULT_CONFIG, FROZEN, REPO_ROOT, load_base, write_json, selected_sequences, SOURCE_SHA256
from geometry import flatten_on_observation_rays


def install_flat_surface(base, log):
    original = base.build_ground_geometry
    def build(prediction, seed, canonical_pitch_deg=None):
        # Repeated orbit rebuild must use the SAME unmodified cloud for plane
        # and camera coordinate estimation, never refit the flattened cloud.
        if not hasattr(prediction, "_flat_original_points"):
            prediction._flat_original_points = prediction.points.copy()
        source_points = prediction._flat_original_points
        prediction.points = source_points
        geometry, stats = original(prediction, seed, canonical_pitch_deg)
        flat, valid = flatten_on_observation_rays(
            source_points, base.camera_centers(prediction.extrinsics),
            prediction.point_frame_ids, geometry.origin, geometry.up)
        prediction.points = flat.astype(source_points.dtype)
        delta = flat-geometry.origin
        geometry.point_height = delta@geometry.up
        if canonical_pitch_deg is not None and np.isfinite(canonical_pitch_deg):
            geometry.point_xy = base.local_xy_from_xyz_canon(flat, canonical_pitch_deg)
        else:
            geometry.point_xy = np.column_stack([delta@geometry.basis_x, delta@geometry.basis_y])
        max_plane_error = float(np.nanmax(np.abs(geometry.point_height)))
        stats.update(flat_surface=True, flattened_points=int(valid.sum()),
                     invalid_ray_intersections=int((~valid).sum()),
                     max_plane_residual_local=max_plane_error)
        log.append({"seed":seed, "canonical_pitch":canonical_pitch_deg,
                    "origin":geometry.origin.tolist(), "up":geometry.up.tolist(),
                    "points":len(valid), "valid":int(valid.sum()),
                    "max_plane_residual_local":max_plane_error})
        if valid.sum()<100:
            raise RuntimeError("Insufficient valid plane-ray intersections")
        return geometry, stats
    base.build_ground_geometry = build


def main():
    ap=argparse.ArgumentParser()
    ap.add_argument('--root',help='Generated compatibility workspace; defaults to runtime config')
    ap.add_argument('--config',default=str(DEFAULT_CONFIG))
    ap.add_argument('--repo-root')
    ap.add_argument('--source',default=str(FROZEN/'ScalLoc1.py'))
    ap.add_argument('--output',default=str(REPO_ROOT/'outputs/reproduction/planar'/'E2_reference_full'))
    ap.add_argument('--sequences',default='')
    ap.add_argument('--max-sequences',type=int,default=0)
    ap.add_argument('--mode',choices=['flat','full'],default='full')
    args=ap.parse_args()
    if args.mode == "flat" and Path(args.output) == REPO_ROOT/"outputs/reproduction/planar/E2_reference_full":
        ap.error("For the incomplete flat ablation, explicitly supply a separate --output directory.")
    out=Path(args.output).resolve();out.mkdir(parents=True,exist_ok=True)
    base=load_base(args.root,args.source,args.config,args.repo_root,require_vggt=True)
    names=selected_sequences(base,args)
    protocol={"method":"Full-flat-anchor" if args.mode=='flat' else 'Full',
              "source_sha256":SOURCE_SHA256,"sequences":names,
              "plane_source":"original Full VGGT RANSAC fitted ground per window",
              "camera_geometry_changed":False,"extra_onboard_priors":False,
              "flattened_branches":["direct","BEV","all rescue"],
              "invalid_ray_policy":"no forward intersection or near-parallel => NaN",
              "near_parallel_cosine_threshold":.001}
    pp=out/'protocol.json'
    if pp.exists() and json.loads(pp.read_text()) != protocol:
        raise RuntimeError('Output protocol mismatch; use a new output directory')
    write_json(pp,protocol)
    log=[]
    if args.mode=='flat':install_flat_surface(base,log)
    runtime=base.create_runtime_context(out)
    start=time.time(); failures=[]; done=[]
    for name in names:
        mark=out/name/'revision_completed.json'
        if mark.exists():
            done.append(name);continue
        try:
            log.clear()
            result=base.run_pipeline(name,runtime,out)
            write_json(out/name/'flat_geometry_audit.json',log)
            brief={k:result[k] for k in ['dataset_name','window_count','frame_count',
                                        'accepted_anchor_count','runtime_sec']}
            write_json(mark,brief);done.append(name)
        except Exception as exc:
            failures.append({"sequence":name,"error":str(exc),"trace":traceback.format_exc()})
            write_json(out/name/'revision_failed.json',failures[-1])
        write_json(out/'progress.json',dict(expected=len(names),completed=len(done),
                                           failures=failures,current=name,elapsed_sec=time.time()-start))
        print(json.dumps({"done":len(done),"expected":len(names),"failed":len(failures),"sequence":name}),flush=True)
    write_json(out/'completed.json',dict(expected=len(names),completed=len(done),
                                        failures=failures,elapsed_sec=time.time()-start))
    if failures:raise SystemExit(2)


if __name__=='__main__':main()
