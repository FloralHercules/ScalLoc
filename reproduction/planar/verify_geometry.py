"""Synthetic metric-pose recovery and ray-flattening checks, no model load."""
import json
import numpy as np
import cv2
from geometry import planar_pose, flatten_on_observation_rays


def main():
    K=np.array([[2001.,0,640],[0,2001.,512],[0,0,1.]])
    reports=[]
    for yaw,pitch in [(0,-30),(75,-35),(-130,-40)]:
        a,b=np.radians([yaw,pitch])
        f=np.array([np.sin(a)*np.cos(b),np.cos(a)*np.cos(b),np.sin(b)])
        r=np.array([np.cos(a),-np.sin(a),0.]);d=np.cross(f,r)
        Rc2w=np.column_stack([r,d,f]);C=np.array([21.,-17.,180.])
        rng=np.random.default_rng(7)
        uv=np.column_stack([rng.uniform(40,1240,150),rng.uniform(40,984,150)])
        rays=np.column_stack([uv,np.ones(len(uv))])@np.linalg.inv(K).T@Rc2w.T
        pts=C+(-C[2]/rays[:,2])[:,None]*rays
        pose,stats=planar_pose(uv,pts[:,:2],K)
        assert pose is not None,stats
        position_delta=np.linalg.norm(pose['center']-C)
        yaw_delta=abs((pose['yaw']-yaw+180)%360-180)
        assert position_delta<1e-3,(pose,C)
        assert yaw_delta<1e-3
        # Image-centre ground point must be far from camera XY at oblique views.
        intercept=C-C[2]/f[2]*f
        assert np.linalg.norm(intercept[:2]-C[:2])>100
        relief=C+.9*(pts-C)
        flat,valid=flatten_on_observation_rays(relief,C[None],np.zeros(len(uv),int),np.zeros(3),np.array([0,0,1.]))
        assert valid.all() and np.max(np.abs(flat-pts))<1e-8
        reports.append(dict(yaw=yaw,pitch=pitch,position_delta_m=float(position_delta),yaw_delta_deg=yaw_delta))
    print(json.dumps(dict(status='passed',cases=reports),indent=2))


if __name__=='__main__':main()
