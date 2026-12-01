"""CinemaRestore BTCHW inference with explicit geometry, shot and precision contracts."""
import hashlib
import importlib.util
from pathlib import Path

import torch
import torch.nn.functional as F

VRT = dict(model="vrt-gopro", scale=1, spatial_multiple=64, temporal_multiple=6,
           device="cpu", precision="fp32", color="nonlinear RGB", range=[0,1],
           weights_sha256="9b65303ede076c4aa3d7c18737f9b76d98f3cdb26b975c2b5b5e2b1de1cb54ef",
           source_sha256="030198a46fad6a93212a9837c99dcad47ce4d94f49bde74acc7b0c28ea5065fc",
           license="VRT repository: CC-BY-NC with upstream exceptions; no separate checkpoint redistribution permission assumed",
           url="https://github.com/JingyunLiang/VRT/releases/download/v0.0/006_VRT_videodeblurring_GoPro.pth")
REGISTRY = {VRT["model"]: VRT}

def digest(p):
    with Path(p).open("rb") as f:
        return hashlib.file_digest(f,"sha256").hexdigest()

def load(model, source, weights, device="cpu", precision="fp32"):
    spec=REGISTRY[model]
    if precision!="fp32":
        raise ValueError("Only FP32 verified for this checkpoint; BF16 disabled")
    if digest(weights)!=spec["weights_sha256"] or digest(source)!=spec["source_sha256"]:
        raise ValueError("Source or checkpoint checksum mismatch")
    module_spec=importlib.util.spec_from_file_location("cinema_vrt",source)
    module=importlib.util.module_from_spec(module_spec)
    module_spec.loader.exec_module(module)
    net=module.VRT(upscale=1,img_size=[6,192,192],window_size=[6,8,8],depths=[8]*7+[4]*4,
                   indep_reconsts=[9,10],embed_dims=[96]*7+[120]*4,num_heads=[6]*11,pa_frames=2,deformable_groups=16)
    state=torch.load(weights,weights_only=True,map_location="cpu")
    net.load_state_dict(state.get("params",state),strict=True)
    return net.to(device).eval()

@torch.inference_mode()
def restore(net, frames, shot_ids, mask, spec=VRT):
    if frames.ndim!=5 or frames.shape[2]!=3 or frames.dtype!=torch.float32:
        raise ValueError("Expected FP32 BTCHW RGB")
    b,t,c,h,w=frames.shape
    if min(b,t,h,w)<1 or not torch.isfinite(frames).all() or frames.min()<0 or frames.max()>1:
        raise ValueError("Invalid observation")
    if shot_ids.shape!=(b,t) or torch.any(shot_ids!=shot_ids[:,:1]):
        raise ValueError("Split at shot boundaries before inference")
    if mask.shape!=(b,t,1,h,w) or mask.device!=frames.device or not torch.all(mask==1):
        raise ValueError("This model requires full observations")
    block=spec["spatial_multiple"]
    padded=F.pad(frames.flatten(0,1),(0,(-w)%block,0,(-h)%block),mode="replicate").unflatten(0,(b,t))
    extra=(-t)%spec["temporal_multiple"]
    if extra:
        padded=torch.cat((padded,padded[:,-1:].expand(-1,extra,-1,-1,-1)),dim=1)
    out=net(padded)
    scale=spec["scale"]
    if out.shape!=(*padded.shape[:3],padded.shape[3]*scale,padded.shape[4]*scale) or not torch.isfinite(out).all():
        raise ValueError("Invalid model result")
    return out[:,:t,:,:h*scale,:w*scale].clamp(0,1).contiguous(), None
