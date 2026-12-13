import tempfile
from pathlib import Path
from types import SimpleNamespace
import numpy as np
from scipy.spatial.transform import Rotation
import run_periodic as m

assert m.window_ends(23)==[11,22]
assert m.window_ends(24)==[11,22,23]
assert m.window_ends(1)==[]
assert m.window_ends(12)==[11]

# A reset affects the current endpoint and future propagation, never the past.
n=24;p=np.column_stack([np.arange(n),np.zeros((n,2))]);r=np.repeat(np.eye(3)[None],n,axis=0)
old=m.localize;old_sync=m.torch.cuda.synchronize
turn=Rotation.from_euler('z',90,degrees=True).as_matrix()
def reset(image,pos,rot,*args):
    if int(image)==11:return np.array([50.,60.,0.]),turn,{'accepted':True,'reason':''}
    return pos,rot,{'accepted':False,'reason':'synthetic_rejection'}
m.localize=reset;m.torch.cuda.synchronize=lambda:None
q,s,events=m.infer(list(range(n)),None,None,p,r,np.ones(n,bool),None,None,SimpleNamespace(window=12,stride=11,crop_size=1024))
assert np.allclose(q[:11],p[:11])
assert np.allclose(q[11],[50,60,0])
assert np.allclose(q[12],[50,61,0])
assert np.allclose(q[-1],[50,72,0])
assert len(events)==3 and sum(e['accepted'] for e in events)==1
m.localize=old;m.torch.cuda.synchronize=old_sync

# PnP recovers a known georeferenced pose using centered UTM coordinates.
rng=np.random.default_rng(5);xyz=rng.uniform([-30,-25,-5],[30,25,5],size=(200,3))
origin=np.array([696000.,3129000.,20.]);xyz+=origin
camera=origin+np.array([0.,0.,150.]);rc=np.diag([1.,-1.,-1.])
k=np.array([[2001.,0,640],[0,2001.,512],[0,0,1]])
cp=(xyz-camera)@rc;uv=(cp@k.T);uv=uv[:,:2]/uv[:,2:]
class Crop:
    def sample_xyz(self,x):return xyz,np.ones(len(x),bool)
center,rot,diag=m.pnp(uv,np.zeros_like(uv),Crop(),k)
assert np.linalg.norm(center-camera)<0.001
assert np.allclose(rot,rc,atol=1e-5)
assert diag['inliers']==200
print('PASS: window schedule, causal SE3 propagation, rejection fallback, large-coordinate PnP')
