"""Generate a reproducible 360p -> 720p test-pattern export, not movie footage."""
import argparse
import json
from pathlib import Path
import subprocess
import sys

import cv2

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from restore_video import run


def demo(folder):
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    source = folder / 'synthetic-360p.mp4'
    subprocess.run([
        'ffmpeg', '-v', 'error', '-nostdin',
        '-f', 'lavfi', '-i', 'testsrc2=size=1280x720:rate=24:duration=1',
        '-f', 'lavfi', '-i', 'smptebars=size=1280x720:rate=24:duration=1',
        '-f', 'lavfi', '-i', 'sine=frequency=440:duration=2',
        '-filter_complex', '[0:v][1:v]concat=n=2:v=1:a=0,scale=640:360:flags=area,gblur=sigma=0.6,noise=alls=4:allf=t+u:all_seed=47[v]',
        '-map', '[v]', '-map', '2:a', '-c:v', 'libx264', '-crf', '18',
        '-threads', '2', '-c:a', 'aac', str(source)], check=True)
    context = {'cuts': [24], 'segments': [
        {'start_frame': 0, 'end_frame': 24, 'scene_id': 'moving-test-pattern', 'description': 'Synthetic motion'},
        {'start_frame': 24, 'end_frame': 48, 'scene_id': 'color-bars', 'description': 'Synthetic hard cut'}]}
    (folder / 'context.json').write_text(json.dumps(context, indent=2) + '\n')
    cv2.setNumThreads(1)
    for method in ('bicubic', 'scene-fusion'):
        report = run(source, folder / f'{method}-720p.mp4', context=context, method=method)
        print(method, report['frames'], round(report['elapsed_seconds'], 2), flush=True)
    # Labels explicitly disclose synthetic scope and experimental status.
    subprocess.run([
        'ffmpeg', '-v', 'error', '-nostdin', '-i', str(folder / 'bicubic-720p.mp4'),
        '-i', str(folder / 'scene-fusion-720p.mp4'),
        '-filter_complex',
        "[0:v]drawtext=text='BICUBIC - synthetic control':x=20:y=20:fontsize=28:fontcolor=white:box=1:boxcolor=black[a];"
        "[1:v]drawtext=text='SCENE FUSION - experimental':x=20:y=20:fontsize=28:fontcolor=white:box=1:boxcolor=black[b];"
        '[a][b]hstack=inputs=2[v]',
        '-map', '[v]', '-map', '0:a?', '-c:v', 'libx264', '-crf', '18',
        '-threads', '2', '-c:a', 'copy', '-movflags', '+faststart', str(folder / 'CinemaRestore-comparison.mp4')], check=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('folder', type=Path)
    demo(parser.parse_args().folder)
