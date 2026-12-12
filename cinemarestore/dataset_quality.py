"""Bounded video probing, decode verification and explainable quality scores."""
from __future__ import annotations

import hashlib
import json
import math
import subprocess
from dataclasses import asdict, dataclass
from pathlib import Path

import cv2
import numpy as np


def run(cmd, timeout=120):
    p=subprocess.run([str(x) for x in cmd],capture_output=True,timeout=timeout)
    if p.returncode:
        raise ValueError('Media command failed: '+p.stderr[-800:].decode('utf-8','replace'))
    return p.stdout


def video_probe(path):
    raw=run(['ffprobe','-v','error','-show_entries',
             'stream=codec_type,width,height,avg_frame_rate,nb_frames,duration:format=duration',
             '-of','json',str(path)],timeout=15)
    doc=json.loads(raw)
    videos=[s for s in doc.get('streams',[]) if s.get('codec_type')=='video']
    if len(videos)!=1:
        raise ValueError('Expected exactly one video stream')
    stream=videos[0]
    w,h=int(stream['width']),int(stream['height'])
    from fractions import Fraction
    fps=Fraction(stream.get('avg_frame_rate','0/1'))
    duration=float(stream.get('duration') or doc.get('format',{}).get('duration') or 0)
    if not (64<=w<=8192 and 64<=h<=8192 and 0<fps<=120 and 0<duration<=180):
        raise ValueError('Video dimension, duration or FPS outside controlled bounds')
    return {'width':w,'height':h,'fps':str(fps),'duration':round(duration,4),
            'audio':any(s.get('codec_type')=='audio' for s in doc.get('streams',[])),
            'frames_estimate':int(stream.get('nb_frames') or round(duration*float(fps)))}


def hash_file(path):
    h=hashlib.sha256()
    with open(path,'rb') as f:
        for chunk in iter(lambda:f.read(1024*1024),b''):
            h.update(chunk)
    return h.hexdigest()


def preview_frames(path, *, count=12, width=96,height=54):
    # Sampling the initial 6 seconds is intentionally bounded; full decode is separate.
    raw=run(['ffmpeg','-nostdin','-v','error','-threads','1','-i',str(path),
             '-vf',f'fps=2,scale={width}:{height}:flags=area,format=gray',
             '-frames:v',str(count),'-an','-f','rawvideo','-pix_fmt','gray','pipe:1'],timeout=45)
    size=width*height
    if not raw or len(raw)%size:
        raise ValueError('Could not decode sampled video')
    frames=np.frombuffer(raw,dtype='uint8').reshape(-1,height,width)
    if not len(frames):
        raise ValueError('Missing preview frames')
    return frames


def appearance_hash(frame):
    small=cv2.resize(frame,(8,8),interpolation=cv2.INTER_AREA)
    med=float(np.median(small))
    bits=(small>=med).flatten()
    return f'{sum(int(flag)<<(63-i) for i,flag in enumerate(bits)):016x}'


def hamming(a,b):
    return (int(a,16)^int(b,16)).bit_count()


def quality_scan(path, *, min_short_edge=720, verify_full_decode=True):
    meta=video_probe(path)
    if meta['duration']<0.7:
        raise ValueError('Clip too short for temporal training')
    frames=preview_frames(path)
    if verify_full_decode:
        run(['ffmpeg','-nostdin','-v','error','-xerror','-threads','1',
             '-i',str(path),'-an','-f','null','-'],timeout=150)
    pixels=frames.astype(np.float32)
    contrast=float(pixels.std())
    means=pixels.mean(axis=(1,2))
    exposure=float(np.mean((pixels<14)|(pixels>242)))
    edges=np.abs(np.diff(pixels,axis=1)).mean()+np.abs(np.diff(pixels,axis=2)).mean()
    sharpness=float(np.clip(edges/35.0,0,1))
    dynamics=float(np.clip(contrast/52.,0,1))
    resolution=float(np.clip(min(meta['width'],meta['height'])/min_short_edge,0,1))
    deltas=np.abs(np.diff(pixels,axis=0)).mean(axis=(1,2)) if len(frames)>1 else np.array([0.])
    motion=float(np.clip(np.median(deltas)/18,0,1))
    flicker=float(np.mean(np.abs(np.diff(means)))) if len(means)>1 else 0.
    # Quality is only a data selection heuristic, NOT a perceptual video quality metric.
    score=float(np.clip(.4*sharpness+.25*dynamics+.25*resolution+.10*(1-exposure),0,1))
    tags=['motion' if motion>.32 else 'static',
          'low_light' if np.median(means)<65 else 'normal_light']
    if np.max(deltas)>55:
        tags.append('scene_cut_candidate')
    if sharpness>.62:
        tags.append('fine_texture')
    if flicker>18:
        tags.append('flicker_candidate')
    if sharpness<.25:
        tags.append('soft_detail')
    # This conservative flag does not claim that all faces are detected.
    # Audio triggers manual privacy/voice review, even for an open-licensed file.
    manual_review_tags=['audio_or_voice_review'] if meta['audio'] else []
    if sharpness<.16 or dynamics<.17:
        manual_review_tags.append('weak_reference_detail')
    return {'metadata':meta,'sha256':hash_file(path),
            'perceptual_hash':appearance_hash(frames[0]),
            'perceptual_hashes':[appearance_hash(frames[i]) for i in
                sorted(set((0,len(frames)//2,len(frames)-1)))],
            'quality_score':round(score,4),
            'sharpness_score':round(sharpness,4),
            'contrast_score':round(dynamics,4),
            'resolution_score':round(resolution,4),
            'clipped_fraction':round(exposure,4),
            'motion_score':round(motion,4),'lighting_change':round(flicker,3),
            'coverage_tags':tags,
            'manual_review_tags':manual_review_tags,
            'clean_reference_candidate':min(meta['width'],meta['height'])>=min_short_edge
                and sharpness>=.16 and dynamics>=.17 and score>=.43}


def validate_pair(hr,lr):
    ref=video_probe(hr);degraded=video_probe(lr)
    expected=(ref['width']//2,ref['height']//2)
    if (ref['width']%2 or ref['height']%2 or
            (degraded['width'],degraded['height']) != expected or
            ref['fps'] != degraded['fps'] or
            abs(ref['duration']-degraded['duration']) > 1/float(__import__('fractions').Fraction(ref['fps']))):
        raise ValueError('Pair dimensions/FPS/duration mismatch')
    # Count decoded frames rather than trusting container metadata.
    def count(path):
        d=json.loads(run(['ffprobe','-v','error','-count_frames','-select_streams','v:0',
                  '-show_entries','stream=nb_read_frames','-of','json',str(path)],timeout=60))
        return int(d['streams'][0]['nb_read_frames'])
    n_ref,n_deg=count(hr),count(lr)
    if n_ref!=n_deg or n_ref<2:
        raise ValueError('Pair decoded frame count mismatch')
    return {'reference':ref,'input':degraded,'frames':n_ref}
