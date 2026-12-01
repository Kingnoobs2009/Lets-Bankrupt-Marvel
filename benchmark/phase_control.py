import json,sys
from pathlib import Path
import numpy as np,cv2
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from neural.phase_inverse import observe,adjoint,reconstruct
rng=np.random.default_rng(5501);cv2.setNumThreads(1);out=Path(sys.argv[1]);out.mkdir(parents=True,exist_ok=True)
y,x=np.mgrid[:192,:192];phases=[(0,0),(0,1),(1,0),(1,1)];rows=[]
# Adjoint identity (the update is mathematically consistent).
a=rng.normal(size=(192,192));b=rng.normal(size=(96,96));assert abs(np.sum(observe(a,(1,0))*b)-np.sum(a*adjoint(b,(1,0))))<1e-8
for i in range(8):
    kx=54+3*i;ky=7+2*i;phi=rng.uniform(0,2*np.pi);high=np.sin(2*np.pi*(kx*x+ky*y)/192+phi);low=np.cos(2*np.pi*(12*x+9*y)/192+phi);gt=(.5+.22*high+.12*low).astype(np.float32)
    obs=[(observe(gt,p)+rng.normal(0,.001,(96,96))).astype(np.float32) for p in phases];bic=np.clip(cv2.resize(obs[0],None,fx=2,fy=2,interpolation=cv2.INTER_CUBIC),0,1);rec=reconstruct(obs,phases);dup=reconstruct([obs[0]]*4,[(0,0)]*4);assert np.allclose(bic,dup)
    for name,p in [('bicubic',bic),('repeat_control',dup),('known_phase_inverse',rec)]:
        err=float(np.mean((gt-p)**2));amp=float(2*np.mean((p-.5)*high));rows.append(dict(pattern=i,cycles_per_hr_px=float(np.hypot(kx,ky)/192),method=name,psnr=float(-10*np.log10(err)),amplitude=amp,amplitude_error=abs(.22-amp)))
summary={m:{k:float(np.mean([r[k] for r in rows if r['method']==m])) for k in ('psnr','amplitude_error')} for m in ['bicubic','repeat_control','known_phase_inverse']}
(out/'phase_control.json').write_text(json.dumps(dict(scope='known phase box-PSF idealized synthetic test; not blind H264 or natural video',controls={'adjoint_identity':'PASS','duplicate_no_diversity':'PASS'},rows=rows,summary=summary),indent=2));print(summary)
