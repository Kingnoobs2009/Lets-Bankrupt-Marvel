"""Experimental 2x inverse imaging using DIS flow, robust weights and exact adjoint."""
import cv2,numpy as np
from scipy.sparse import csr_matrix

def grid(shape):
 y,x=np.indices(shape,dtype=np.float32);return np.stack((x,y),-1)
def warp(a,p):return cv2.remap(a,p,None,cv2.INTER_LINEAR,borderMode=cv2.BORDER_CONSTANT)
def weight(a,b,f,g,p):
 q=p+f;h,w=a.shape;v=(q[...,0]>=1)&(q[...,0]<w-2)&(q[...,1]>=1)&(q[...,1]<h-2);z=warp(b,q);cy=np.linalg.norm(f+warp(g,q),axis=-1);diff=z-a;off=float(np.clip(np.median(diff[v]) if v.any() else 0,-.045,.045));return z-off,(v*np.exp(-cy/.8-abs(diff-off)/.055)).astype('f'),off
class Observation:
 def __init__(self,f,sigma):
  h,w=f.shape[:2];self.lr=h,w;self.hr=2*h,2*w;self.sigma=sigma;q=2*(grid((h,w))+f)+.5;xx=np.clip(q[...,0],0,2*w-1.0001);yy=np.clip(q[...,1],0,2*h-1.0001);x=xx.astype('i');y=yy.astype('i');a=xx-x;b=yy-y
  ids=np.stack((y*2*w+x,y*2*w+x+1,(y+1)*2*w+x,(y+1)*2*w+x+1),-1).astype('i');vals=np.stack(((1-a)*(1-b),a*(1-b),(1-a)*b,a*b),-1).astype('f');self.mat=csr_matrix((vals.ravel(),ids.ravel(),np.arange(0,4*(h*w+1),4,dtype='i')),shape=(h*w,4*h*w));self.trans=self.mat.T.tocsr()
 def blur(self,x):return cv2.GaussianBlur(x,(0,0),self.sigma,borderType=cv2.BORDER_CONSTANT) if self.sigma else x
 def forward(self,x):return (self.mat@self.blur(x).ravel()).reshape(self.lr)
 def adjoint(self,y):return self.blur((self.trans@y.ravel()).reshape(self.hr))
def inverse(anchor,obs,iterations=3):
 x=anchor.copy();norm=sum(op.adjoint(w) for op,y,w in obs)
 for _ in range(iterations):
  grad=sum(op.adjoint(w*np.clip(y-op.forward(x),-.055,.055)) for op,y,w in obs);x=np.clip(x+.65*(grad/(norm+.12)-.18*(x-anchor)),0,1);x=np.clip(x,anchor-.045,anchor+.045)
 return x

def restore(frames, cuts=(), sigma=.65, neural=None, modes=('inverse','hybrid')):
 if neural is not None:
  from neural.detail_fusion import features
 frames=np.asarray(frames,dtype=np.uint8);n,h,w=frames.shape;p=grid((h,w));c32=frames.astype('f')/255;cuts=set(cuts)
 for i,(a,b) in enumerate(zip(frames[:-1],frames[1:]),1):
  ha=cv2.calcHist([a],[0],None,[32],[0,256]);hb=cv2.calcHist([b],[0],None,[32],[0,256]);ha/=ha.sum();hb/=hb.sum()
  if cv2.compareHist(ha,hb,cv2.HISTCMP_BHATTACHARYYA)>.45 or np.mean(cv2.absdiff(a,b))>65:cuts.add(i)
 dis=cv2.DISOpticalFlow_create(cv2.DISOPTICAL_FLOW_PRESET_MEDIUM);cache={}
 def get(i,j):
  if (i,j) not in cache:cache[i,j]=dis.calc(frames[i],frames[j],None)
  return cache[i,j]
 result={k:[] for k in ('aligned_medium',*modes)};stats=[];ftrs=features(frames,cuts)[0] if neural is not None else None
 for i,c in enumerate(c32):
  acc=c.copy();ws=np.ones_like(c);div=np.zeros_like(c);seen=[frames[i]];neighbors=[]
  for j in sorted(range(max(0,i-2),min(n,i+3)),key=lambda j:abs(j-i)):
   if i==j or any(min(i,j)<k<=max(i,j) for k in cuts) or any(np.array_equal(frames[j],a) for a in seen):continue
   seen.append(frames[j]);f,g=get(i,j),get(j,i);v,w1,_=weight(c,c32[j],f,g,p);_,w2,off=weight(c32[j],c,g,f,p);scale=1/(1+.25*(abs(j-i)-1));w1*=scale;w2*=scale;acc+=v*w1;ws+=w1;div+=w1*np.minimum(1,np.linalg.norm(f-np.round(f),axis=-1)/.5)
   if w2.mean()>.015:neighbors.append((g,np.clip(c32[j]+off,0,1),w2))
  a=cv2.resize(np.clip(acc/ws,0,1),(2*w,2*h),interpolation=cv2.INTER_CUBIC).clip(0,1);result['aligned_medium'].append(a);conf=cv2.resize(np.clip(div/1.5,0,1),(2*w,2*h),interpolation=cv2.INTER_LINEAR);stats.append({'neighbors':len(neighbors),'phase_confidence':float(conf.mean())})
  if not neighbors or not np.any(conf>.03):
   for k in modes:result[k].append(a.copy())
   continue
  obs=[(Observation(np.zeros_like(p),sigma),c,np.ones_like(c))]+[(Observation(g,sigma),y,ww) for g,y,ww in neighbors]
  if 'inverse' in modes:result['inverse'].append(np.clip(a+conf*(inverse(a,obs)-a),0,1))
  if 'hybrid' in modes:
   import torch
   with torch.inference_mode():nn=neural(torch.from_numpy(ftrs[i:i+1]),'fusion')[0,0].numpy()
   prior=np.clip(a+.25*conf*np.clip(nn-a,-.04,.04),0,1);result['hybrid'].append(np.clip(a+conf*(inverse(prior,obs)-a),0,1))
 return {k:np.stack(v) for k,v in result.items()},stats,sorted(cuts)
