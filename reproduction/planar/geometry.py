"""Pure CPU geometric functions for the planar ablations (no GT access)."""
import cv2
import numpy as np


def planar_pose(image_xy, world_xy, intrinsics, threshold_px=5.0):
    """Calibrated plane Z=0 -> image homography; return physical camera pose.

    world_xy is centred in local metres, NOT absolute UTM to avoid conditioning.
    No pose candidate is selected by reference position/heading.
    """
    uv = np.ascontiguousarray(image_xy, dtype=np.float64)
    xy = np.ascontiguousarray(world_xy, dtype=np.float64)
    K = np.asarray(intrinsics, dtype=np.float64)
    stats = {"matches": len(uv), "accepted": False}
    if len(uv) < 12:
        return None, dict(stats, reason="too_few_matches")
    H, mask = cv2.findHomography(xy, uv, cv2.RANSAC, threshold_px,
                               maxIters=3000, confidence=0.999)
    if H is None or mask is None:
        return None, dict(stats, reason="homography_failed")
    keep = mask.ravel().astype(bool)
    n = int(keep.sum())
    stats.update(inliers=n, inlier_ratio=n/len(uv))
    if n < 12 or n/len(uv) < 0.16:
        return None, dict(stats, reason="inlier_support")
    B = np.linalg.solve(K, H)
    scale = 2.0/(np.linalg.norm(B[:, 0])+np.linalg.norm(B[:, 1]))
    obj = np.ascontiguousarray(np.column_stack([xy[keep], np.zeros(n)]))
    candidates = []
    for sign in [1., -1.]:
        r1, r2, t = (sign*scale*B).T
        R0 = np.column_stack([r1, r2, np.cross(r1, r2)])
        U, _, V = np.linalg.svd(R0)
        R = U @ np.diag([1., 1., np.linalg.det(U@V)]) @ V
        rv = cv2.Rodrigues(R)[0]
        ok, rv, tv = cv2.solvePnP(obj, uv[keep], K, None, rv,
                                t.reshape(3, 1), True, cv2.SOLVEPNP_ITERATIVE)
        if not ok:
            continue
        R = cv2.Rodrigues(rv)[0]
        C = -R.T @ tv.ravel()
        depth = (obj@R.T + tv.ravel())[:, 2]
        reproj = cv2.projectPoints(obj, rv, tv, K, None)[0].reshape(-1, 2)
        rmse = float(np.sqrt(np.mean(np.sum((reproj-uv[keep])**2, axis=1))))
        positive = float(np.mean(depth>0))
        if C[2] > 0 and positive >= .95 and np.isfinite(C).all():
            candidates.append((rmse, C, R.T, positive))
    if not candidates:
        return None, dict(stats, reason="no_above_plane_positive_depth_pose")
    rmse, C, camera_to_world, positive = min(candidates, key=lambda x:x[0])
    optical = camera_to_world[:, 2]
    yaw = float(np.degrees(np.arctan2(optical[0], optical[1])))
    pitch = float(np.degrees(np.arctan2(optical[2], np.linalg.norm(optical[:2]))))
    stats.update(reprojection_rmse_px=rmse, positive_depth_ratio=positive,
                 estimated_height_m=float(C[2]), pitch_deg=pitch)
    if rmse > threshold_px:
        return None, dict(stats, reason="reprojection_rmse")
    stats.update(accepted=True, reason="accepted")
    return {"center": C, "yaw": yaw, "pitch": pitch,
            "camera_to_world": camera_to_world}, stats


def flatten_on_observation_rays(points, centres, point_frame_ids, origin, up):
    """Intersect each existing observation ray with the original fitted plane.

    Invalid / parallel / behind-camera intersections are NaN; no original
    depth is retained. Camera positions and original plane are unchanged.
    """
    pts = np.asarray(points, dtype=np.float64)
    ids = np.asarray(point_frame_ids, dtype=np.int64)
    C = np.asarray(centres, dtype=np.float64)[ids]
    ray = pts-C
    norm = np.linalg.norm(ray, axis=1)
    denom = ray @ up
    with np.errstate(divide="ignore", invalid="ignore"):
        alpha = ((origin-C)@up)/denom
    valid = (np.isfinite(alpha) & (alpha>0) & (norm>1e-12)
             & (np.abs(denom)>1e-3*norm))
    flat = np.full_like(pts, np.nan)
    flat[valid] = C[valid]+alpha[valid, None]*ray[valid]
    return flat, valid
