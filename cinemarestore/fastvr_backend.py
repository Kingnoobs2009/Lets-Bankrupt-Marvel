"""Experimental FastVR streaming adapter; model dependencies stay isolated."""
import argparse
import json
import subprocess
import tempfile
from pathlib import Path


def probe(path):
    data=json.loads(subprocess.check_output([
        'ffprobe','-v','error','-select_streams','v:0','-count_frames',
        '-show_entries','stream=width,height,nb_read_frames,avg_frame_rate',
        '-of','json',str(path)],text=True))
    return data['streams'][0]


def main(argv=None):
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('input',type=Path);p.add_argument('output',type=Path)
    p.add_argument('--python',required=True,type=Path)
    p.add_argument('--checkpoint',required=True,type=Path)
    p.add_argument('--low-memory',choices=['auto','on','off'],default='on')
    a=p.parse_args(argv)
    src,dst=a.input.resolve(),a.output.resolve()
    if not src.is_file() or dst.exists() or dst.suffix.lower()!='.mp4':
        p.error('Input must exist and output must be a new MP4')
    if not a.checkpoint.is_dir(): p.error('Checkpoint directory is missing')
    original=probe(src)
    dst.parent.mkdir(parents=True,exist_ok=True)
    with tempfile.TemporaryDirectory(dir=dst.parent) as td:
        work=Path(td)
        subprocess.run([str(a.python.resolve()),'-m','fastvr.infer',
            '--ckpt_path',str(a.checkpoint.resolve()),'--input',str(src),
            '--output_dir',str(work),'--upscale','2','--target_short_edge','720',
            '--streaming','--enable_denoise_tiling','--low_memory',a.low_memory,
            '--save_formats','mp4'],check=True)
        outputs=list(work.rglob('*.mp4'))
        if len(outputs)!=1: raise RuntimeError('Expected a single MP4 from FastVR')
        result=probe(outputs[0])
        if any(int(result[k])!=2*int(original[k]) for k in ('width','height')):
            raise RuntimeError('FastVR output dimensions do not match 2x')
        if any(result.get(k)!=original.get(k) or not original.get(k) for k in ('nb_read_frames','avg_frame_rate')):
            raise RuntimeError('FastVR output frame count or FPS changed')
        dst.hardlink_to(outputs[0])

if __name__=='__main__':main()
