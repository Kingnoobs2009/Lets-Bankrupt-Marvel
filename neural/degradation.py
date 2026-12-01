"""T06 local blind estimates. Synthetic LR JPEG severity, not H264 CRF."""
import cv2,numpy as np,torch
from torch import nn
NAMES=('blur_x','blur_y','noise_sigma','jpeg_severity','moire_amplitude','gain_shift')
SCALE=np.array([2.5,2.5,14,1,10,.15],np.float32)
P=48

def features(rgb):
    g=cv2.cvtColor(rgb,cv2.COLOR_RGB2GRAY).astype(np.float32)/255
    hp=g-cv2.GaussianBlur(g,(0,0),.8);dx=np.diff(g,axis=1);dy=np.diff(g,axis=0)
    f=[g.mean(),g.std(),*np.quantile(g,[.05,.5,.95])]
    for a in (abs(dx),abs(dy),abs(hp),abs(cv2.Laplacian(g,cv2.CV_32F))):
        f.extend([a.mean(),a.std(),*np.quantile(a,[.25,.5,.75,.9,.99])])
    for a in (dx,dy.T):
        m=abs(a).mean(axis=0);f.extend([m[i::8].mean() for i in range(8)])
    p=abs(np.fft.rfft2(hp*np.outer(np.hanning(g.shape[0]),np.hanning(g.shape[1]))))**2;p[0,0]=0;v=p.ravel();tot=v.sum()+1e-12
    f.extend([v.max()/tot,np.sort(v)[-5:].sum()/tot,np.log1p(tot)]);f.extend((rgb.astype(np.float32)/255).std(axis=(0,1)));return np.asarray(f,np.float32)

class Net(nn.Module):
    def __init__(self,n):
        super().__init__();self.net=nn.Sequential(nn.Linear(n,64),nn.SiLU(),nn.Linear(64,48),nn.SiLU(),nn.Linear(48,6),nn.Sigmoid())
    def forward(self,x):return self.net(x)

class LocalEstimator:
    def __init__(self,path):
        d=torch.load(path,map_location='cpu',weights_only=True);self.mu=d['mu'].numpy();self.sd=d['sd'].numpy();self.rad=d['radius'].numpy();self.models=[]
        for state in d['models']:
            m=Net(len(self.mu));m.load_state_dict(state);m.eval();self.models.append(m)
    def predict_features(self,f):
        z=torch.from_numpy(np.clip((f-self.mu)/self.sd,-8,8))
        with torch.inference_mode():a=torch.stack([m(z) for m in self.models]).numpy()*SCALE
        p=a.mean(0);r=self.rad+a.std(0)+np.maximum(0,np.max(abs(z.numpy()),axis=1)-3)[:,None]*.12*SCALE
        p[:,5]-=.075;return p,r,np.clip(1-r/SCALE,0,1)
    def maps(self,rgb,stride=24):
        if rgb.dtype!=np.uint8 or rgb.ndim!=3 or rgb.shape[2]!=3 or min(rgb.shape[:2])<2 or not 1<=stride<=P:raise ValueError('invalid RGB or stride')
        h,w=rgb.shape[:2];pad=cv2.copyMakeBorder(rgb,P//2,P//2,P//2,P//2,cv2.BORDER_REFLECT_101)
        ys=np.unique(np.r_[np.arange(0,h,stride),h-1]);xs=np.unique(np.r_[np.arange(0,w,stride),w-1]);f=np.stack([features(pad[y:y+P,x:x+P]) for y in ys for x in xs]);p,r,c=self.predict_features(f)
        def dense(a):
            a=a.reshape(len(ys),len(xs),6);b=np.stack([np.stack([np.interp(np.arange(w),xs,row[:,k]) for k in range(6)],1) for row in a]);return np.stack([np.stack([np.interp(np.arange(h),ys,b[:,x,k]) for k in range(6)],1) for x in range(w)],1).astype(np.float32)
        return {'estimate':dense(p),'radius':dense(r),'confidence':dense(c),'names':NAMES}
