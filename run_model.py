"""Process a single shot from an NPZ containing frames, shot_ids and mask tensors."""
import argparse
import json
import numpy as np
import torch
from neural.adapter import load,restore,REGISTRY

p=argparse.ArgumentParser(description=__doc__)
for name in ("source","weights","input","output"):p.add_argument(name)
p.add_argument("--model",choices=list(REGISTRY),default="vrt-gopro")
p.add_argument("--threads",type=int,default=2)
args=p.parse_args()
torch.set_num_threads(args.threads)
net=load(args.model,args.source,args.weights)
with np.load(args.input,allow_pickle=False) as data:
    fields=[torch.from_numpy(data[k]) for k in ("frames","shot_ids","mask")]
out,_=restore(net,*fields,spec=REGISTRY[args.model])
with open(args.output,"xb") as f:
    np.savez_compressed(f,frames=out.numpy(),shot_ids=fields[1].numpy(),confidence_status="unknown",model=args.model)
