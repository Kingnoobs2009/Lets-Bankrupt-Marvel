"""Archived FSRCNN frozen graph, using OpenCV DNN and explicit TF depth-to-space."""
import hashlib
from pathlib import Path
import cv2
import numpy as np
HASHES={2:'366b33f0084c7b3f2bf6724f0a2c77bca94fcec9d7b6d72389d330073b380d5c',4:'5c68d18db561aed8ead4ffedf1b897ea615baaf60ebf6c35f8e641f8fa4a21bf'}
def varint(b,i):
    n=s=0
    while True:
        v=b[i];i+=1;n|=(v&127)<<s;s+=7
        if v<128:return n,i
        if s>70:raise ValueError('bad varint')
def fields(b):
    i=0
    while i<len(b):
        start=i;k,i=varint(b,i);w=k&7
        if w==2:n,i=varint(b,i);v=b[i:i+n];i+=n
        elif w==0:v,i=varint(b,i)
        elif w in (1,5):n=8 if w==1 else 4;v=b[i:i+n];i+=n
        else:raise ValueError('unsupported graph wire type')
        if i>len(b):raise ValueError('truncated graph')
        yield k>>3,w,v,b[start:i]
def trim(b):
    kept=[];removed=[]
    for tag,w,v,raw in fields(b):
        if tag==1 and w==2:
            name=next(x for t,wt,x,_ in fields(v) if t==1 and wt==2).decode()
            if name in ('DepthToSpace','NHWC_output','NCHW_output'):
                removed.append(name);continue
        kept.append(raw)
    if set(removed)!={'DepthToSpace','NHWC_output','NCHW_output'}:raise ValueError(removed)
    return b''.join(kept)
def final_bias(b):
    for tag,w,v,_ in fields(b):
        if tag==1 and next(x for t,wt,x,_ in fields(v) if t==1)==b'b8':
            for t,wt,attr,_ in fields(v):
                if t==5 and next(x for k,kw,x,_ in fields(attr) if k==1)==b'value':
                    value=next(x for k,kw,x,_ in fields(attr) if k==2)
                    tensor=next(x for k,kw,x,_ in fields(value) if k==8)
                    raw=next(x for k,kw,x,_ in fields(tensor) if k==5)
                    return float(np.frombuffer(raw,dtype='<f4')[0])
    raise ValueError('missing final bias')
def shuffle(x,s):
    if x.ndim!=4 or x.shape[:2]!=(1,s*s):raise ValueError(x.shape)
    h,w=x.shape[2:];return x[0].reshape(s,s,h,w).transpose(2,0,3,1).reshape(h*s,w*s)
class FSRCNN:
    def __init__(self,path,scale):
        if scale not in HASHES:raise ValueError('unsupported FSRCNN scale')
        self.factor=scale;b=Path(path).read_bytes();self.weight_hash=hashlib.sha256(b).hexdigest()
        if self.weight_hash!=HASHES[scale]:raise ValueError('unexpected weights')
        if not hasattr(cv2.dnn,'readNetFromTensorflow'):
            raise RuntimeError('FSRCNN needs OpenCV 4.x TensorFlow importer; install opencv-python-headless>=4.8,<5')
        self.backend='OpenCV DNN conv8 + explicit TF depth-to-space'
        self.bias=final_bias(b)
        self.net=cv2.dnn.readNetFromTensorflow(np.frombuffer(trim(b),np.uint8))
        self.net.setPreferableBackend(cv2.dnn.DNN_BACKEND_OPENCV)
        self.net.setPreferableTarget(cv2.dnn.DNN_TARGET_CPU)
        self.flow_engine=cv2.DISOpticalFlow_create(cv2.DISOPTICAL_FLOW_PRESET_MEDIUM);self.flow_engine.setFinestScale(0)
    def enhance(self,rgb):
        rgb=np.asarray(rgb)
        if rgb.dtype!=np.uint8 or rgb.ndim!=3 or rgb.shape[-1]!=3 or min(rgb.shape[:2])<1:
            raise ValueError('expected nonempty uint8 RGB input')
        ycc=cv2.cvtColor(rgb.astype(np.float32)/255,cv2.COLOR_RGB2YCrCb)
        self.net.setInput(np.ascontiguousarray(ycc[:,:,0][None,None]))
        y=shuffle(self.net.forward('conv8'),self.factor)+self.bias
        chroma=cv2.resize(ycc[:,:,1:],(y.shape[1],y.shape[0]),interpolation=cv2.INTER_LINEAR)
        out=cv2.cvtColor(np.dstack((y,chroma)),cv2.COLOR_YCrCb2RGB)
        if not np.isfinite(out).all():raise ValueError('nonfinite output')
        return np.clip(np.rint(out*255),0,255).astype(np.uint8)
    def flow(self,a,b):return self.flow_engine.calc(np.ascontiguousarray(a),np.ascontiguousarray(b),None)
    def close(self):pass
