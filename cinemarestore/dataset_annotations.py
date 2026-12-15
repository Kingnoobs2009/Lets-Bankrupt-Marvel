"""Opt-in weak ASR/OCR annotations for RIGHTS-REVIEWED real media only.

Never interpret transcripts as ground truth without verification, and never
train a dialogue/emotion classifier on energy-only pseudo emotion labels.
"""
from __future__ import annotations

import json
import math
from pathlib import Path

from . import dialogue_guidance
from .dataset_quality import video_probe


def clean_text(s):
    import unicodedata
    if not isinstance(s,str):return ''
    s=unicodedata.normalize('NFC',s)
    # Prevent control-character contamination and huge unreviewed labels.
    # Keep Persian half-spaces (ZWNJ) and word boundaries across ASR lines.
    return ' '.join(''.join(c for c in s if c.isprintable() or c.isspace() or c=='\u200c').split())[:500]


def _ocr_box(box):
    """Keep EasyOCR's four corners when present. Reject non-finite coordinates."""
    if box is None:
        return None
    if not isinstance(box, (list, tuple)) or len(box) != 4:
        raise ValueError("Expected four OCR corners")
    points = []
    for pair in box:
        if not isinstance(pair, (list, tuple)) or len(pair) != 2:
            raise ValueError("Expected two coordinates")
        point = [float(value) for value in pair]
        if not all(math.isfinite(value) for value in point):
            raise ValueError("Non-finite OCR coordinate")
        points.append(point)
    return points


def validate_weak_labels(segments,onscreen,duration,*,min_asr_confidence=.6,
                         min_ocr_confidence=.65):
    """Flag questionable labels; no unreviewed text is added as supervised truth."""
    result={'segments':[],'onscreen_text':[],'review_required':[],
            'ground_truth':False,'confidence_is_calibrated':False}
    for seg in segments:
        try:
            start=float(seg.get('start',-1))
            end=float(seg.get('end',-1))
            avg_logprob=float(seg.get('avg_logprob',-10))
            no_speech=float(seg.get('no_speech_prob',1))
        except (AttributeError, TypeError, ValueError, OverflowError):
            result['review_required'].append('invalid_asr_segment')
            continue
        transcript=clean_text(seg.get('text',''))
        if not (0<=start<end<=duration+.10 and transcript and
                math.isfinite(avg_logprob) and 0<=no_speech<=1):
            result['review_required'].append('invalid_asr_segment')
            continue
        # Heuristic quality proxy only. Probabilities not statistically calibrated.
        confidence=float(1/(1+math.exp(-max(-20,min(20,2*(avg_logprob+1))))))
        confidence*=max(0,1-no_speech)
        needs_review=confidence<min_asr_confidence
        result['segments'].append({'start':round(start,3),'end':round(end,3),
              'transcript':transcript,'confidence_proxy':round(confidence,3),
              'review_required':needs_review,'speaker_identity':'unknown'})
        if needs_review:result['review_required'].append('low_asr_confidence')
    for ocr in onscreen:
        try:
            when=float(ocr.get('time',-1))
            confidence=float(ocr.get('confidence',0))
            box = _ocr_box(ocr.get('box'))
        except (AttributeError, TypeError, ValueError, OverflowError):
            result['review_required'].append('invalid_ocr_item')
            continue
        text=clean_text(ocr.get('text',''))
        if not (0<=when<=duration+.10 and text and 0<=confidence<=1):
            result['review_required'].append('invalid_ocr_item')
            continue
        weak=confidence<min_ocr_confidence
        result['onscreen_text'].append({'time':round(when,3),'text':text,
                                        'box':box,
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
    encoded=json.dumps(labels,ensure_ascii=False,indent=2,allow_nan=False)
    with output.open("x", encoding="utf-8") as file:
        file.write(encoded)
    return {'path':str(output),'segments':len(labels['segments']),
            'ocr_items':len(labels['onscreen_text']),
            'ground_truth':False,'requires_manual_review':True}
