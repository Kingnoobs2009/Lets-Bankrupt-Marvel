"""Experimental 2x luma restoration with motion-aware fusion; no generative prior."""
import cv2
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F


def features(frames, cuts=()):
    frames=np.asarray(frames,dtype=np.uint8)
    n,h,w=frames.shape
    yy,xx=np.mgrid[:h,:w].astype(np.float32); grid=np.stack((xx,yy),-1)
    cuts=set(cuts)
    for i in range(1,n):
        a,b=frames[i-1],frames[i]
        ha=cv2.calcHist([a],[0],None,[32],[0,256]); hb=cv2.calcHist([b],[0],None,[32],[0,256]);ha/=ha.sum();hb/=hb.sum()
        if cv2.compareHist(ha,hb,cv2.HISTCMP_BHATTACHARYYA)>.45 or np.mean(cv2.absdiff(a,b))>65:cuts.add(i)
    flow=cv2.DISOpticalFlow_create(cv2.DISOPTICAL_FLOW_PRESET_FAST);cache={}
    def get(i,j):
        if (i,j) not in cache:cache[i,j]=flow.calc(frames[i],frames[j],None)
        return cache[i,j]
    result=[]
    for i in range(n):
        c=frames[i].astype(np.float32)/255;sums=c.copy();ws=np.ones_like(c);phases=np.zeros((*c.shape,2),np.float32);motion=np.zeros_like(c);var=np.zeros_like(c)
        for j in range(max(0,i-2),min(n,i+3)):
            if i==j or any(min(i,j)<k<=max(i,j) for k in cuts) or np.array_equal(frames[i],frames[j]):continue
            f=get(i,j);g=get(j,i);p=grid+f
            warp=lambda z:cv2.remap(z,p,None,cv2.INTER_LINEAR,borderMode=cv2.BORDER_CONSTANT)
            v=warp(frames[j].astype(np.float32)/255);back=warp(g);cycle=np.linalg.norm(f+back,axis=-1);diff=np.abs(v-c)
            valid=(p[...,0]>=0)&(p[...,0]<=w-1)&(p[...,1]>=0)&(p[...,1]<=h-1)
            weight=valid*np.exp(-cycle-diff/.075)/(1+.25*(abs(j-i)-1))
            sums+=v*weight;ws+=weight;phases+=(f-np.round(f))*weight[...,None];motion+=weight*np.minimum(1,np.linalg.norm(f,axis=-1));var+=weight*(v-c)**2
        result.append(np.stack((c,sums/ws,np.clip((ws-1)/4,0,1),phases[...,0]/ws,phases[...,1]/ws,motion/ws,np.sqrt(var/ws))))
    return np.asarray(result,np.float32),sorted(cuts)


class Expert(nn.Module):
    def __init__(self,channels,width=12):
        super().__init__();self.net=nn.Sequential(nn.Conv2d(channels,width,3,padding=1),nn.LeakyReLU(.1),nn.Conv2d(width,width,3,padding=1),nn.LeakyReLU(.1),nn.Conv2d(width,4,3,padding=1),nn.PixelShuffle(2));nn.init.zeros_(self.net[-2].weight);nn.init.zeros_(self.net[-2].bias)
    def forward(self,x):return .18*torch.tanh(self.net(x))


class DetailFusion(nn.Module):
    def __init__(self):
        super().__init__();self.spatial=Expert(1);self.temporal=Expert(7);self.gate=nn.Sequential(nn.Conv2d(7,8,3,padding=1),nn.LeakyReLU(.1),nn.Conv2d(8,1,1));self.detail=Expert(7,8)
    def forward(self,x,mode='fusion'):
        base=F.interpolate(x[:,:1],scale_factor=2,mode='bicubic',align_corners=False);s=base+self.spatial(x[:,:1])
        if mode=='spatial':return s.clamp(0,1)
        t=base+self.temporal(x);conf=F.interpolate(x[:,2:3],scale_factor=2,mode='bilinear',align_corners=False);t=torch.where(conf>1e-5,t,s)
        if mode=='temporal':return t.clamp(0,1)
        w=F.interpolate(torch.sigmoid(self.gate(x))*x[:,2:3].clamp(0,1),scale_factor=2,mode='bilinear',align_corners=False);mixed=s*(1-w)+t*w
        if mode=='gate_only':return mixed.clamp(0,1)
        d=self.detail(x);d=d-F.interpolate(F.avg_pool2d(d,2),scale_factor=2,mode='bilinear',align_corners=False)
        return (mixed+.35*d*conf).clamp(0,1)


def restore_rgb(frames,model,mode='fusion',cuts=()):
    frames=np.asarray(frames);ycc=[cv2.cvtColor(a,cv2.COLOR_RGB2YCrCb) for a in frames];x,_=features([a[:,:,0] for a in ycc],cuts);device=next(model.parameters()).device;result=[]
    with torch.inference_mode():
        for a,b in zip(x,ycc):
            y=model(torch.from_numpy(a[None]).to(device),mode)[0,0].cpu().numpy();up=cv2.resize(b,None,fx=2,fy=2,interpolation=cv2.INTER_CUBIC);up[:,:,0]=np.rint(y*255).astype(np.uint8);result.append(cv2.cvtColor(up,cv2.COLOR_YCrCb2RGB))
    return np.stack(result)
