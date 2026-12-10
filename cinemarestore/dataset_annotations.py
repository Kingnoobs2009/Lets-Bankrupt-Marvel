"""Opt-in weak ASR/OCR annotations for RIGHTS-REVIEWED real media only.

Never interpret transcripts as ground truth without verification, and never
train a dialogue/emotion classifier on energy-only pseudo emotion labels.
"""
from __future__ import annotations

import json
import math
import tempfile
from pathlib import Path

from . import dialogue_guidance
from .dataset_quality import video_probe


def clean_text(s):
    import unicodedata
    if not isinstance(s,str):return ''
    s=unicodedata.normalize('NFC',s)
    # Prevent control-character contamination and huge unreviewed labels.
    return ' '.join(''.join(c for c in s if c.isprintable()).split())[:500]


def validate_weak_labels(segments,onscreen,duration,*,min_asr_confidence=.6,
                         min_ocr_confidence=.65):
    """Flag questionable labels; no unreviewed text is added as supervised truth."""
    result={'segments':[],'onscreen_text':[],'review_required':[],
            'ground_truth':False,'confidence_is_calibrated':False}
    for seg in segments:
        start=float(seg.get('start',-1));end=float(seg.get('end',-1))
        transcript=clean_text(seg.get('text',''))
        if not (0<=start<end<=duration+.10 and transcript):
            result['review_required'].append('invalid_asr_segment')
            continue
        avg_logprob=float(seg.get('avg_logprob',-10))
        no_speech=float(seg.get('no_speech_prob',1))
        # Heuristic quality proxy only. Probabilities not statistically calibrated.
        confidence=float(1/(1+math.exp(-max(-20,min(20,2*(avg_logprob+1))))))
        confidence*=max(0,1-no_speech)
        needs_review=confidence<min_asr_confidence
        result['segments'].append({'start':round(start,3),'end':round(end,3),
              'transcript':transcript,'confidence_proxy':round(confidence,3),
              'review_required':needs_review,'speaker_identity':'unknown'})
        if needs_review:result['review_required'].append('low_asr_confidence')
    for ocr in onscreen:
        when=float(ocr.get('time',-1));confidence=float(ocr.get('confidence',0))
        text=clean_text(ocr.get('text',''))
        if not (0<=when<=duration+.10 and text and 0<=confidence<=1):
            result['review_required'].append('invalid_ocr_item')
            continue
        weak=confidence<min_ocr_confidence
        result['onscreen_text'].append({'time':round(when,3),'text':text,
                                        'box':ocr.get('box'),
                                        'confidence':round(confidence,3),
                                        'review_required':weak})
        if weak:result['review_required'].append('low_ocr_confidence')
    result['review_required']=sorted(set(result['review_required']))
    return result


def annotate_approved_video(video,output,*,language=None,whisper_model='small',
                            ocr_langs=('en',),skip_asr=False,skip_ocr=False):
    """Only call after independent rights+voice/privacy approval. Heavy optional models."""
    info=video_probe(video)
    segments=[];language_detected=None
    if not skip_asr and info['audio']:
        segments,language_detected=dialogue_guidance.speech_segments(video,language,whisper_model)
    ocr=[] if skip_ocr else dialogue_guidance.detect_text(video,2,ocr_langs)
    labels=validate_weak_labels(segments,ocr,info['duration'])
    labels.update({'schema_version':1,'origin':'external_weak_labels',
       'detected_language':language_detected,
       'manual_transcript_review_required':bool(labels['segments'] or labels['onscreen_text']),
       'unsafe_for_supervised_emotion_training':True,
       'note':'Even high-confidence ASR/OCR may be incorrect or contain personal data.'})
    output=Path(output)
    if output.exists():raise FileExistsError('Refusing to overwrite labels')
    output.parent.mkdir(parents=True,exist_ok=True)
    output.write_text(json.dumps(labels,ensure_ascii=False,indent=2),encoding='utf-8')
    return {'path':str(output),'segments':len(labels['segments']),
            'ocr_items':len(labels['onscreen_text']),
            'ground_truth':False,'requires_manual_review':True}
