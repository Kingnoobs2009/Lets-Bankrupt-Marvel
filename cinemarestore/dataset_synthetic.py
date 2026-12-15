"""Procedurally generated, provenance-complete HR/LR video pairs.

All patterns, moving shapes and on-screen words are original procedural assets.
No external reference frames, synthetic voice impersonation, or scraped dialogue.
The high-resolution target is generated before controlled degradation.
"""
from __future__ import annotations

import hashlib
import json
import math
import subprocess
import tempfile
from pathlib import Path

import cv2
import numpy as np

SCENARIOS = ('fast_motion','low_light','onscreen_text','shot_cut',
             'mouth_motion','fine_texture','compression')
DEGRADATIONS = {
    'fast_motion': 'gblur=sigma=1.1',
    'low_light': 'gblur=sigma=0.3',
    'onscreen_text': 'gblur=sigma=0.4',
    'shot_cut': 'gblur=sigma=0.6',
    'mouth_motion': 'gblur=sigma=0.7',
    'fine_texture': 'gblur=sigma=0.8',
    'compression': 'gblur=sigma=0.6',
}


def sha256(path):
    h=hashlib.sha256()
    with open(path,'rb') as f:
        for chunk in iter(lambda: f.read(1024*1024),b''):
            h.update(chunk)
    return h.hexdigest()


def _run(cmd, timeout=300):
    p=subprocess.run([str(x) for x in cmd],capture_output=True,text=True,timeout=timeout,check=False)
    if p.returncode or p.stderr.strip():
        raise RuntimeError('ffmpeg failed: '+p.stderr[-1200:])


def render_frame(width, height, index, frames, scenario, seed):
    """Independent, repeatable 24-bit BGR scene with controllable failure cases."""
    y,x=np.mgrid[0:height,0:width]
    t=index/max(1,frames-1)
    phase=seed*.113
    shade=(0.45*x/width + .35*y/height + .20*np.sin((x+y)/40+phase+t*2))*255
    base=np.empty((height,width,3),dtype=np.uint8)
    base[:,:,0]=np.clip(shade*.75+15,0,255).astype('uint8')
    base[:,:,1]=np.clip(shade*.9+25,0,255).astype('uint8')
    base[:,:,2]=np.clip(shade*1.1+20,0,255).astype('uint8')
    if scenario=='low_light':
        base=(base.astype(np.float32)*.27+7).astype(np.uint8)
    if scenario=='shot_cut' and index>=frames//2:
        base[:,:,0], base[:,:,2]=base[:,:,2].copy(),base[:,:,0].copy()
    nlines = 18 if scenario == 'fine_texture' else 7
    for n in range(nlines):
        xx=int((n+.5)*width/(nlines+1))
        cv2.line(base,(xx,0),(min(width-1,xx+int(5*math.sin(phase+n))),height-1),
                 (48+n%4*32,55+n%5*20,50+n%3*50),1,cv2.LINE_AA)
    pace = 1.8 if scenario=='fast_motion' else .5
    center_x=int(width*(.12 + (.67*pace*t)% .75))
    center_y=int(height*(.5+.15*math.sin(2*math.pi*t*2+phase)))
    radius=max(8,height//9)
    cv2.circle(base,(center_x,center_y),radius,(235,210,90),-1,cv2.LINE_AA)
    cv2.circle(base,(center_x-radius//4,center_y-radius//5),max(2,radius//10),(20,30,30),-1)
    cv2.circle(base,(center_x+radius//4,center_y-radius//5),max(2,radius//10),(20,30,30),-1)
    mouth=int(max(2,radius//8) + max(0,math.sin(index*.9))*radius*.23)
    cv2.ellipse(base,(center_x,center_y+radius//4),(radius//3,mouth),0,0,180,(25,25,55),-1)
    bx=int(width*(.68-.14*t))
    cv2.rectangle(base,(bx,int(height*.2)),(min(width-1,bx+width//8),int(height*.65)),
                  (110,210,210),-1)
    cv2.rectangle(base,(bx+6,int(height*.24)),(min(width-1,bx+width//10),int(height*.57)),
                  (20,40,60),2)
    if scenario in ('onscreen_text','mouth_motion'):
        words='ORIGINAL TEXT' if scenario=='onscreen_text' else 'MOUTH MOTION (NO SPEECH)'
        size=max(.38,width/1550)
        yy=int(height*.87)
        cv2.putText(base,words,(int(width*.08),yy),cv2.FONT_HERSHEY_SIMPLEX,
                    size,(0,0,0),max(2,int(size*5)),cv2.LINE_AA)
        cv2.putText(base,words,(int(width*.08),yy),cv2.FONT_HERSHEY_SIMPLEX,
                    size,(255,255,255),max(1,int(size*2)),cv2.LINE_AA)
    return base


def build_pair(out_root, scenario, *, seed=42, width=1280,height=720,fps=12,frames=24):
    """Create FFV1 reference and H.264 degraded input; never overwrite existing pair."""
    if scenario not in SCENARIOS:
        raise ValueError('Unknown scenario')
    if (any(type(n) is not int for n in (width, height, fps, frames, seed)) or
            width<128 or height<128 or max(width,height)>8192 or width%4 or height%4 or not 1<=fps<=60 or frames<6 or
            frames>240 or frames>180*fps or width*height>1920*1080 or seed<0):
        raise ValueError('Invalid synthetic dimensions/length')
    root=Path(out_root).resolve()
    identifier='own-'+scenario+'-'+str(seed)
    target=root/'synthetic'/identifier
    if target.exists() or target.is_symlink():
        raise FileExistsError('Synthetic pair already exists: '+str(target))
    (root/'synthetic').mkdir(parents=True,exist_ok=True)
    with tempfile.TemporaryDirectory(prefix='.building-',dir=root/'synthetic') as td:
        stage=Path(td)
        hr=stage/'reference.mkv'
        cmd=['ffmpeg','-nostdin','-v','error','-y','-f','rawvideo','-pix_fmt','bgr24',
             '-s:v',f'{width}x{height}','-r',str(fps),'-i','pipe:0','-an',
             '-c:v','ffv1','-level','3','-pix_fmt','bgr0','-fflags','+bitexact',str(hr)]
        # A full stderr pipe must never block the encoder while we write frames.
        with tempfile.TemporaryFile() as errors, subprocess.Popen(
            cmd, stdin=subprocess.PIPE, stdout=subprocess.DEVNULL, stderr=errors
        ) as process:
            try:
                with process.stdin as sink:
                    for i in range(frames):
                        frame=render_frame(width,height,i,frames,scenario,seed)
                        sink.write(frame.tobytes())
                if process.wait(timeout=180) or errors.tell():
                    raise BrokenPipeError("FFV1 encoder exited unsuccessfully")
            except BrokenPipeError as exc:
                process.kill()
                process.wait()
                errors.seek(0)
                detail = errors.read().decode("utf-8", "replace")[-1000:]
                raise RuntimeError("FFV1 encode failed: " + detail) from exc
            except BaseException:
                process.kill()
                raise
        lr=stage/'degraded.mp4'
        vfilters=[DEGRADATIONS[scenario],
                  f'scale={width//2}:{height//2}:flags=area',
                  'noise=alls=6:allf=t']
        crf='37' if scenario=='compression' else '29'
        _run(['ffmpeg','-nostdin','-v','error','-filter_threads','1','-i',hr,'-an',
              '-vf',','.join(vfilters),'-c:v','libx264','-preset','veryfast',
              '-threads','1','-crf',crf,'-pix_fmt','yuv420p','-g',str(fps),lr])
        # Distinguish scripted motion from actual labelled human dialogue.
        info={'schema_version':1,'id':identifier,'origin':'procedural_generated',
              'source_id':identifier,'group_id':identifier,'scenario':scenario,
              'coverage_tags':[scenario],'license_id':'PROJECT-OWNED',
              'license_statement':'Original deterministic geometry and captions generated by CinemaRestore',
              'rights_review':'not_required_for_original_procedural_assets',
              'reference':'reference.mkv','input':'degraded.mp4',
              'reference_sha256':sha256(hr),'input_sha256':sha256(lr),
              'reference_size':[width,height],'input_size':[width//2,height//2],
              'frames':frames,'fps':fps,'seed':seed,'split':'train',
              'degradations':{'blur':DEGRADATIONS[scenario], 'downscale':'area',
                              'noise':'ffmpeg:alls=6:allf=t','h264_crf':int(crf)},
              'annotations':{'on_screen_text':scenario in ('onscreen_text','mouth_motion'),
                             'mouth_motion':scenario=='mouth_motion',
                             'contains_real_speech':False,
                             'speech_transcription_available':False},
              'limitations':['Procedural content is not a substitute for consented real speech',
                             'Do not treat synthetic pairs as independent validation on real footage']}
        (stage/'record.json').write_text(json.dumps(info,indent=2),encoding='utf-8')
        stage.rename(target)
        return {'path':str(target),'record':info}
