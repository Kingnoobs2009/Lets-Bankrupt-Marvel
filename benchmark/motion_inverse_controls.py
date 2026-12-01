"""Standalone synthetic controls; no footage or checkpoint required."""
import argparse
import json
from pathlib import Path
import sys
import cv2
import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from neural.motion_inverse import Observation, restore, weight, grid


def controls():
    cv2.setNumThreads(1)
    torch.set_num_threads(2)
    rng = np.random.default_rng(4512)
    f = rng.uniform(-1, 1, (24, 32, 2)).astype('f')
    x = rng.random((48, 64), dtype=np.float32)
    y = rng.random((24, 32), dtype=np.float32)
    adj = {}
    for sigma in (0, .65, 1.1):
        op = Observation(f, sigma)
        a = float(np.vdot(op.forward(x), y))
        b = float(np.vdot(x, op.adjoint(y)))
        adj[str(sigma)] = abs(a-b) / max(abs(a), 1e-8)
        assert adj[str(sigma)] < 1e-6
    a = rng.integers(0, 255, (64, 96), dtype=np.uint8)
    pred, stats, _ = restore(np.stack([a]*4), modes=('inverse',))
    assert np.array_equal(pred['inverse'], pred['aligned_medium'])
    assert all(s['neighbors'] == 0 for s in stats)
    pred, stats, cuts = restore(np.stack([a,a,255-a,255-a]), cuts=(2,), modes=('inverse',))
    assert all(s['neighbors'] == 0 for s in stats) and 2 in cuts
    a = cv2.GaussianBlur(rng.integers(0,255,(128,192),dtype=np.uint8),(0,0),1.2)
    dx,dy = 2.35,-1.7
    b = cv2.warpAffine(a,np.array([[1,0,dx],[0,1,dy]],np.float32),(192,128),borderMode=cv2.BORDER_REFLECT)
    b[42:80,75:110] = 0
    errors = {}
    for name,preset in [('fast',cv2.DISOPTICAL_FLOW_PRESET_FAST),('medium',cv2.DISOPTICAL_FLOW_PRESET_MEDIUM)]:
        flow = cv2.DISOpticalFlow_create(preset)
        f,g = flow.calc(a,b,None),flow.calc(b,a,None)
        _,w,_ = weight(a.astype('f')/255,b.astype('f')/255,f,g,grid(a.shape))
        mask = np.ones(a.shape,bool)
        mask[:12] = mask[-12:] = False
        mask[:,:12] = mask[:,-12:] = False
        mask[35:90,65:120] = False
        err = np.linalg.norm(f-np.array([dx,dy]),axis=-1)
        errors[name] = {'epe_valid':float(err[mask].mean()),'confidence_valid':float(w[mask].mean()),'confidence_occluded':float(w[45:75,80:105].mean())}
        assert errors[name]['confidence_valid'] > errors[name]['confidence_occluded']
    return {'scope':'synthetic controls only; no natural footage or effective resolution claim','adjoint_relative_error':adj,'duplicate_fallback':'PASS','cut_isolation':'PASS','occlusion_confidence_order':'PASS','known_motion_occlusion':errors}


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--output', type=Path)
    args = p.parse_args()
    result = json.dumps(controls(), indent=2)
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(result+'\n', encoding='utf-8')
    print(result)
