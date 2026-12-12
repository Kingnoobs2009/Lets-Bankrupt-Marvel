"""Optional spoken-dialogue and on-screen text analysis for video restoration.

Produces a machine-readable *advisory* timeline. Does not alter speech or subtitle text.
Optional dependencies: faster-whisper, easyocr, opencv-python-headless, numpy.
"""
import argparse
import json
import math
import re
import subprocess
import tempfile
import wave
from pathlib import Path


def audio_mono16(video,out):
    subprocess.run(['ffmpeg','-nostdin','-y','-v','error','-i',str(video),'-vn','-ac','1',
        '-ar','16000','-c:a','pcm_s16le',str(out)],check=True)


def analyze_energy(wav,start,end):
    with wave.open(str(wav),'rb') as f:
        hz=f.getframerate();f.setpos(min(f.getnframes(),max(0,int(start*hz))))
        n=max(0,min(f.getnframes()-f.tell(),int((end-start)*hz)))
        raw=f.readframes(n)
    import array
    a=array.array('h');a.frombytes(raw)
    if not a:return {'rms':0.0,'peak':0.0}
    # Sample to cap CPU for long utterances
    a=a[::max(1,len(a)//48000)]
    rms=math.sqrt(sum((v/32768)**2 for v in a)/len(a))
    return {'rms':round(rms,5),'peak':round(max(abs(v) for v in a)/32768,5)}


def speech_segments(video,lang,model):
    from faster_whisper import WhisperModel
    speech=WhisperModel(model,device='cpu',compute_type='int8')
    segments,meta=speech.transcribe(str(video),language=lang,word_timestamps=True,vad_filter=True)
    return ([{'start':round(s.start,3),'end':round(s.end,3),'text':s.text.strip(),
              'avg_logprob':round(float(s.avg_logprob),4),
              'no_speech_prob':round(float(s.no_speech_prob),4),
              'words':[{'start':w.start,'end':w.end,'text':w.word,
                        'probability':round(float(getattr(w,'probability',0) or 0),4)}
                       for w in (s.words or [])]}
             for s in segments],meta.language)


def detect_text(video,interval,langs):
    import cv2
    import easyocr
    reader=easyocr.Reader(langs,gpu=False)
    cap=cv2.VideoCapture(str(video));fps=cap.get(cv2.CAP_PROP_FPS)
    length=int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    if not fps or not length:raise RuntimeError('Cannot read video')
    result=[]
    for frame_idx in range(0,length,max(1,int(interval*fps))):
        cap.set(cv2.CAP_PROP_POS_FRAMES,frame_idx)
        ok,frame=cap.read()
        if not ok:continue
        found=reader.readtext(frame)
        for corners,text,confidence in found:
            if confidence<0.5:continue
            result.append({'time':round(frame_idx/fps,3),'text':text,
                           'confidence':round(float(confidence),3),
                           'box':[[round(float(x),1),round(float(y),1)] for x,y in corners]})
    cap.release();return result


def make_guidance(segments,ocr):
    # Intensity is *not* emotion recognition: loudness and speech density are proxies.
    plans=[]
    for seg in segments:
        dur=max(.05,seg['end']-seg['start']); words=len(seg['text'].split())
        loud=seg.get('audio',{}).get('rms',0)
        # Low risk: preserve text strongly and avoid texture invention in dialogue-heavy regions.
        plans.append({'start':seg['start'],'end':seg['end'],
            'transcript':seg['text'],'speech_rate_wps':round(words/dur,2),
            'energy_rms':loud,'delivery_cue':('energetic' if loud>.09 else 'soft' if loud<.025 else 'neutral'),
            'restoration':{'preserve_lips':True,'avoid_text_rewriting':True,
                           'temporal_strength':'high',
                           'detail_strength':'conservative' if words/dur>3.4 or loud>.09 else 'normal'}})
    return {'schema_version':1,'segments':plans,'onscreen_text':ocr,
        'disclaimer':'Delivery cues are acoustic heuristics, not reliable emotion labels. '
                     'Use as advisory metadata; never rewrite dialogue or change scene content.'}


def srt_time(t):
    ms=int(round(max(0,t)*1000));h,ms=divmod(ms,3600000);m,ms=divmod(ms,60000);s,ms=divmod(ms,1000)
    return f'{h:02}:{m:02}:{s:02},{ms:03}'


def write_srt(segments,path):
    chunks=[]
    for i,seg in enumerate(segments,1):
        text=re.sub(r'\s+',' ',seg['text']).strip()
        # Wrap subtitle lines, but never change wording.
        words=text.split();lines=[];line=''
        for word in words:
            if line and len(line)+1+len(word)>42:
                lines.append(line);line=word
            else:line=(line+' '+word).strip()
        if line:lines.append(line)
        chunks.append(f"{i}\n{srt_time(seg['start'])} --> {srt_time(seg['end'])}\n"+'\n'.join(lines)+'\n')
    path.write_text('\n'.join(chunks),encoding='utf-8')


def main(argv=None):
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('video',type=Path);p.add_argument('--output',type=Path,required=True)
    p.add_argument('--language',default=None,help='ASR language, e.g. fa/en')
    p.add_argument('--whisper-model',default='small')
    p.add_argument('--ocr-langs',default='en',help='EasyOCR languages, comma separated')
    p.add_argument('--ocr-interval',type=float,default=2.0)
    p.add_argument('--skip-ocr',action='store_true');p.add_argument('--skip-asr',action='store_true')
    args=p.parse_args(argv)
    if not args.video.is_file():p.error('Video does not exist')
    if args.ocr_interval<=0:p.error('OCR interval must be positive')
    segments=[];lang=None
    if not args.skip_asr:
        segments,lang=speech_segments(args.video,args.language,args.whisper_model)
        try:
            with tempfile.TemporaryDirectory() as td:
                wav=Path(td)/'audio.wav';audio_mono16(args.video,wav)
                for s in segments:s['audio']=analyze_energy(wav,s['start'],s['end'])
        except subprocess.CalledProcessError:
            pass # Silent videos have no audio stream; keep ASR output if available.
    ocr=[] if args.skip_ocr else detect_text(args.video,args.ocr_interval,args.ocr_langs.split(','))
    report=make_guidance(segments,ocr);report['detected_language']=lang
    args.output.parent.mkdir(parents=True,exist_ok=True)
    args.output.write_text(json.dumps(report,ensure_ascii=False,indent=2),encoding='utf-8')
    write_srt(segments,args.output.with_suffix('.srt'))
    print(json.dumps({'json':str(args.output),'srt':str(args.output.with_suffix('.srt')),
                      'segments':len(segments),'ocr_items':len(ocr)}))


if __name__=='__main__':main()
