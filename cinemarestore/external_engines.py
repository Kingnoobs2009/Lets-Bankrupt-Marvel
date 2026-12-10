"""Opt-in external video restoration engines (no bundled model weights)."""
import argparse
import json
import subprocess
import tempfile
from pathlib import Path


def run(cmd, *, cwd=None):
    subprocess.run([str(x) for x in cmd], cwd=cwd, check=True)


def probe(path):
    p = subprocess.run(['ffprobe','-v','error','-select_streams','v:0',
        '-count_frames','-show_entries','stream=width,height,nb_read_frames,avg_frame_rate',
        '-of','json',str(path)], capture_output=True, text=True, check=True)
    return json.loads(p.stdout)['streams'][0]


def dimensions(path):
    x=probe(path)
    return int(x['width']),int(x['height'])


def build_command(engine, input_path, raw_output, python, upstream, *, checkpoint=None, preset='base',
                  batch_size=9, temporal_compression=2, fps=24):
    """Construct documented upstream CLI. All arguments passed as an argv array."""
    py=str(Path(python).resolve()); inp=str(Path(input_path).resolve()); out=str(Path(raw_output).resolve())
    root=Path(upstream).resolve()
    if engine=='seedvr2':
        # Standalone CLI (third-party), not the original ByteDance torchrun entrypoint.
        return [py,str(root/'inference_cli.py'),inp,'--resolution','720','--batch_size',str(batch_size),
                '--temporal_overlap','3','--video_backend','ffmpeg','--output',out]
    if engine=='flashvsr_plus':
        w,h=dimensions(input_path)
        # Caller first pads source to a multiple of 128; 2x target is also 128-divisible.
        if w%128 or h%128: raise ValueError('FlashVSR+ input must be padded to multiples of 128')
        return [py,'-m','inference.run_stream','--input',inp,'--output',out,'--mode',preset,
                '--height',str(h*2),'--width',str(w*2),'--temporal-compression',str(temporal_compression),
                '--decode-every','28']
    if engine=='realbasicvsr':
        if not checkpoint: raise ValueError('RealBasicVSR checkpoint required')
        return [py,str(root/'inference_realbasicvsr.py'),str(root/'configs/realbasicvsr_x4.py'),
                str(Path(checkpoint).resolve()),inp,out,'--max-seq-len','30','--fps',str(fps)]
    raise ValueError('Unknown engine '+engine)


def main(argv=None):
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('engine',choices=['seedvr2','flashvsr_plus','realbasicvsr'])
    p.add_argument('input',type=Path);p.add_argument('output',type=Path)
    p.add_argument('--python',required=True);p.add_argument('--upstream',required=True,type=Path)
    p.add_argument('--checkpoint',type=Path);p.add_argument('--preset',choices=['base','turbo','v1'],default='base')
    p.add_argument('--dry-run',action='store_true');p.add_argument('--batch-size',type=int,default=9)
    args=p.parse_args(argv)
    if not args.input.is_file(): p.error('Input does not exist')
    if not args.upstream.is_dir(): p.error('Upstream directory does not exist')
    if args.output.exists(): p.error('Output already exists (no overwrite)')
    if args.output.suffix.lower()!='.mp4': p.error('Output must be .mp4')
    if args.batch_size<1: p.error('batch size must be positive')
    w,h=dimensions(args.input)
    if w%2 or h%2: p.error('Video dimensions must be even')
    args.output.parent.mkdir(parents=True,exist_ok=True)
    with tempfile.TemporaryDirectory(prefix='.cinema-',dir=args.output.parent) as td:
        tmp=Path(td); source=args.input
        if args.engine=='flashvsr_plus':
            # Pad rather than crop away picture content (640x360 -> 640x384).
            pw=(-w)%128;ph=(-h)%128
            source=tmp/'padded.mp4'
            if not args.dry_run:
                run(['ffmpeg','-nostdin','-v','error','-i',args.input,'-vf',
                    f'pad={w+pw}:{h+ph}:{pw//2}:{ph//2}:black',
                    '-an','-c:v','libx264','-crf','0','-preset','ultrafast',source])
        raw=tmp/'restored.mp4'
        if args.dry_run and args.engine=='flashvsr_plus':
            # Command construction normally probes padded video; use known padded dimensions here.
            cmd=[str(Path(args.python).resolve()),'-m','inference.run_stream',
                 '--input',str(source.resolve()),'--output',str(raw.resolve()),'--mode',args.preset,
                 '--height',str((h+ph)*2),'--width',str((w+pw)*2),'--temporal-compression','2',
                 '--decode-every','28']
        else:
            from fractions import Fraction
            fps=float(Fraction(probe(args.input)['avg_frame_rate']))
            cmd=build_command(args.engine,source,raw,args.python,args.upstream,
                              checkpoint=args.checkpoint,preset=args.preset,batch_size=args.batch_size,fps=fps)
        if args.dry_run:
            print(json.dumps({'engine':args.engine,'command':cmd,'target':[w*2,h*2],
                              'note':'No execution; third-party environments and weights are required'},indent=2));return
        run(cmd,cwd=args.upstream if args.engine=='flashvsr_plus' else None)
        if not raw.is_file(): raise RuntimeError('Engine did not produce expected video')
        final=tmp/'final.mp4'
        filt=[]
        if args.engine=='flashvsr_plus': filt=[f'crop={w*2}:{h*2}:{((-w)%128)//2*2}:{((-h)%128)//2*2}']
        elif args.engine=='realbasicvsr': filt=[f'scale={w*2}:{h*2}:flags=lanczos']
        # Publish source audio explicitly; avoid trusting upstream audio remux behavior.
        cmd=['ffmpeg','-nostdin','-v','error','-i',raw,'-i',args.input,
             '-map','0:v:0','-map','1:a?','-c:v','libx264','-crf','15','-preset','medium',
             '-c:a','aac','-b:a','192k','-movflags','+faststart']
        if filt: cmd+=['-vf',','.join(filt)]
        cmd+=[final]
        run(cmd)
        if dimensions(final)!=(w*2,h*2):raise RuntimeError('Output size validation failed')
        before,after=probe(args.input),probe(final)
        if before.get('nb_read_frames')!=after.get('nb_read_frames') or before.get('avg_frame_rate')!=after.get('avg_frame_rate'):
            raise RuntimeError('Output frame count or FPS mismatch')
        args.output.hardlink_to(final)
        print(json.dumps({'output':str(args.output),'engine':args.engine,'validated':True}))


if __name__=='__main__':main()
