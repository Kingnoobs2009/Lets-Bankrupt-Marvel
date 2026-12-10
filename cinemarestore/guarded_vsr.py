"""Opt-in FlashVSR+ Base with bounded, reversible source fidelity and motion guards.

External model weights and CUDA are never bundled. A failed gate returns bicubic.
"""
import argparse
import hashlib
import json
import os
import subprocess
import tempfile
from fractions import Fraction
from pathlib import Path

import cv2
import numpy as np


def run(cmd, cwd=None):
    subprocess.run([str(x) for x in cmd], cwd=cwd, check=True)


def metadata(path):
    raw = subprocess.check_output(['ffprobe', '-v', 'error', '-select_streams', 'v:0',
        '-count_frames', '-show_entries',
        'stream=width,height,nb_read_frames,avg_frame_rate,r_frame_rate',
        '-of', 'json', str(path)], text=True)
    s = json.loads(raw)['streams'][0]
    fps = Fraction(s['avg_frame_rate'])
    if fps <= 0 or fps != Fraction(s['r_frame_rate']) or not s.get('nb_read_frames'):
        raise ValueError('CFR video with known frame count required')
    return int(s['width']), int(s['height']), int(s['nb_read_frames']), str(fps)


def digest(path):
    h = hashlib.sha256()
    with open(path, 'rb') as f:
        for buf in iter(lambda: f.read(1024 * 1024), b''):
            h.update(buf)
    return h.hexdigest()


def guarded_frame(low, raw, *, strength=0.55, max_lr_error=12.0, max_edge_ratio=2.2):
    if not (0 <= strength <= 1 and max_lr_error > 0 and max_edge_ratio >= 1):
        raise ValueError('Invalid guard limits')
    h,w=low.shape[:2]
    if raw.shape != (2*h, 2*w, 3):
        raise ValueError('Candidate is not 2x input')
    base = cv2.resize(low, (2*w, 2*h), interpolation=cv2.INTER_CUBIC)
    degraded = cv2.resize(raw,(w,h),interpolation=cv2.INTER_AREA)
    err = float(np.mean(np.abs(degraded.astype('float32')-low.astype('float32'))))
    lap = lambda f: float(np.mean(np.abs(cv2.Laplacian(cv2.cvtColor(f,cv2.COLOR_BGR2GRAY),cv2.CV_32F))))
    edge_ratio = lap(raw)/(lap(base)+0.25)
    if not np.isfinite(err+edge_ratio) or err > max_lr_error or edge_ratio > max_edge_ratio:
        return base, 0.0, 'fidelity_or_sharpening'
    alpha = strength * max(0.,1. - err/max_lr_error)
    blended = np.clip(np.rint(base.astype('float32') + alpha *
                            (raw.astype('float32') - base.astype('float32'))),0,255).astype('uint8')
    return blended, alpha, 'limited_residual'


def protected(guidance, frame, fps):
    if not guidance: return False
    t = frame / float(Fraction(fps))
    for segment in guidance.get('segments', []):
        if float(segment['start']) <= t < float(segment['end']):
            if segment.get('restoration', {}).get('preserve_lips') or segment.get('delivery_cue') == 'energetic':
                return True
    return any(abs(t-float(o.get('time', -1e9))) <= .5 for o in guidance.get('onscreen_text', []))


def video_guard(source, candidate, output, comparison, report, *, guidance=None, strength=.55):
    source,candidate,output,comparison,report = map(lambda x:Path(x).resolve(),
                                                    (source,candidate,output,comparison,report))
    if len({str(x) for x in (source,candidate,output,comparison,report)}) != 5:
        raise ValueError('Input and output paths must be unique')
    if not source.is_file() or not candidate.is_file(): raise FileNotFoundError('Input missing')
    if any(p.exists() for p in (output,comparison,report)):raise FileExistsError('Refusing overwrite')
    w,h,n,fps = metadata(source)
    if metadata(candidate) != (w*2,h*2,n,fps):raise ValueError('Candidate dimensions/FPS/frames differ')
    if w%2 or h%2:raise ValueError('Even input dimensions required')
    source_hash,candidate_hash = digest(source),digest(candidate)
    cap=cv2.VideoCapture(str(source));rawcap=cv2.VideoCapture(str(candidate))
    if not cap.isOpened() or not rawcap.isOpened(): raise RuntimeError('Decoder failed')
    output.parent.mkdir(parents=True,exist_ok=True)
    comparison.parent.mkdir(parents=True,exist_ok=True)
    report.parent.mkdir(parents=True,exist_ok=True)
    counts={'frames':0,'fallback':0,'protected':0,'temporal_fallback':0}
    with tempfile.TemporaryDirectory(prefix='.guarded-',dir=output.parent) as tmp:
        tmp=Path(tmp)
        def writer(path,width):
            return subprocess.Popen(['ffmpeg','-nostdin','-v','error','-y','-f','rawvideo',
                '-pix_fmt','bgr24','-s:v',f'{width}x{2*h}','-r',fps,'-i','pipe:0',
                '-an','-c:v','libx264','-preset','veryfast','-crf','15','-pix_fmt','yuv420p',
                str(path)],stdin=subprocess.PIPE,stdout=subprocess.DEVNULL,stderr=subprocess.PIPE)
        silent,preview=tmp/'safe.mp4',tmp/'preview.mp4'
        enc,cmp=writer(silent,2*w),writer(preview,8*w)
        previous_low=previous_safe=previous_base=None
        try:
            for i in range(n):
                ok,low=cap.read();ok2,raw=rawcap.read()
                if not ok or not ok2:raise RuntimeError('Input ended early')
                safe,alpha,reason=guarded_frame(low,raw,strength=strength)
                base=cv2.resize(low,(2*w,2*h),interpolation=cv2.INTER_CUBIC)
                if protected(guidance,i,fps):
                    safe=base;alpha=0;counts['protected']+=1
                elif previous_low is not None:
                    # Frame-difference excess guards against new flicker.
                    # Optical-flow occlusion and camera movement need independent validation.
                    t_safe=float(np.mean(np.abs(safe.astype('float32')-previous_safe.astype('float32'))))
                    t_base=float(np.mean(np.abs(base.astype('float32')-previous_base.astype('float32'))))
                    if t_safe > t_base + 6.:
                        safe=base;alpha=0;counts['temporal_fallback']+=1
                if alpha==0:counts['fallback']+=1
                nearest=cv2.resize(low,(2*w,2*h),interpolation=cv2.INTER_NEAREST)
                panel=np.concatenate([nearest,base,raw,safe],axis=1)
                for j,label in enumerate(('Original pixels','Bicubic','Neural candidate','Guarded result')):
                    cv2.rectangle(panel,(j*2*w,0),((j+1)*2*w,32),(20,20,20),-1)
                    cv2.putText(panel,label,(j*2*w+8,22),
                        cv2.FONT_HERSHEY_SIMPLEX,.6,(255,255,255),1)
                enc.stdin.write(safe.tobytes());cmp.stdin.write(panel.tobytes())
                previous_low,previous_safe,previous_base=low,safe,base
                counts['frames']+=1
            if cap.read()[0] or rawcap.read()[0]:raise ValueError('Unexpected trailing frames')
            for p in (enc,cmp):
                p.stdin.close();err=p.stderr.read();p.stderr.close()
                if p.wait()!=0:raise RuntimeError('Encoding failed: '+err.decode(errors='replace')[-600:])
        except BaseException:
            for p in (enc,cmp):
                if p.poll() is None:p.kill()
                p.wait()
            raise
        finally:
            cap.release();rawcap.release()
        final,final_preview=tmp/'final.mp4',tmp/'final_preview.mp4'
        for a,b in ((silent,final),(preview,final_preview)):
            run(['ffmpeg','-nostdin','-v','error','-i',a,'-i',source,
                '-map','0:v:0','-map','1:a?','-c:v','copy','-c:a','aac',
                '-b:a','192k','-movflags','+faststart',b])
        if metadata(final)!=(w*2,h*2,n,fps) or metadata(final_preview)!=(w*8,h*2,n,fps):
            raise RuntimeError('Final video validation failed')
        if digest(source)!=source_hash or digest(candidate)!=candidate_hash:
            raise RuntimeError('An input was modified')
        result={'status':'experimental_guarded_output','raw_neural_quality_proven':False,
                'source_sha256':source_hash,'candidate_sha256':candidate_hash,'counts':counts,
                'config':{'strength':strength,'max_lr_error':12,'max_edge_ratio':2.2},
                'warning':'Heuristic guards do not prove accuracy, identity, lip sync, or perceptual quality'}
        record=tmp/'audit.json';record.write_text(json.dumps(result,indent=2))
        published=[]
        try:
            for src,dst in ((final,output),(final_preview,comparison),(record,report)):
                os.link(src,dst);published.append(dst)
        except BaseException:
            for p in published:p.unlink()
            raise
        return result


def main(argv=None):
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('source',type=Path);p.add_argument('output',type=Path)
    p.add_argument('--candidate',type=Path,help='Pre-rendered 2x model video')
    p.add_argument('--python',type=Path,help='Python executable in isolated CUDA env')
    p.add_argument('--upstream',type=Path,help='Official FlashVSR+ repo with Base weights')
    p.add_argument('--comparison',required=True,type=Path)
    p.add_argument('--report',required=True,type=Path)
    p.add_argument('--guidance',type=Path)
    p.add_argument('--strength',type=float,default=.55)
    args=p.parse_args(argv)
    guidance=json.loads(args.guidance.read_text(encoding='utf-8')) if args.guidance else None
    with tempfile.TemporaryDirectory(prefix='.flash-restoration-') as tmp:
        candidate=args.candidate
        if candidate is None:
            if not (args.python and args.upstream):
                p.error('Provide --candidate or --python and --upstream')
            from .external_engines import main as external_engine_main
            candidate=Path(tmp)/'model.mp4'
            external_engine_main(['flashvsr_plus',str(args.source),str(candidate),
                 '--python',str(args.python),'--upstream',str(args.upstream),
                 '--preset','base'])
        report=video_guard(args.source,candidate,args.output,args.comparison,
                           args.report,guidance=guidance,strength=args.strength)
    print(json.dumps(report,indent=2))


if __name__=='__main__': main()
