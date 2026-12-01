"""Inventory and test two extracted CinemaRestore snapshots."""
import argparse,hashlib,json,platform,subprocess,sys
from pathlib import Path
import numpy,PIL,scipy

def digest(path):
    with path.open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
def main():
    p=argparse.ArgumentParser()
    for key in ('v08','v17','reports'):p.add_argument(key,type=Path)
    args=p.parse_args()
    args.reports.mkdir(exist_ok=True,parents=True)
    result={"python":platform.python_version(),"numpy":numpy.__version__,"pillow":PIL.__version__,"scipy":scipy.__version__,
            "ffmpeg":subprocess.check_output(["ffmpeg","-version"],text=True).splitlines()[0],
            "ffprobe":subprocess.check_output(["ffprobe","-version"],text=True).splitlines()[0]}
    for name,root in [('v08',args.v08),('v17',args.v17)]:
        files={str(f.relative_to(root)):digest(f) for f in sorted(root.rglob('*')) if f.is_file() and '__pycache__' not in f.parts}
        test=subprocess.run([sys.executable,'-m','unittest','discover','-s','tests'],cwd=root,text=True,capture_output=True)
        (args.reports/(name+'.log')).write_text(test.stdout+test.stderr)
        result[name]={'file_sha256':files,'tree_sha256':hashlib.sha256(json.dumps(files,sort_keys=True).encode()).hexdigest(),'test_exit':test.returncode}
    (args.reports/'baseline.json').write_text(json.dumps(result,indent=2))
    if any(result[v]['test_exit'] for v in ('v08','v17')):raise SystemExit(1)
if __name__=='__main__':main()
