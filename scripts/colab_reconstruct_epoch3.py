"""Rebuild and verify the fixed epoch-3 checkpoint from its private delta."""
import hashlib
import json
import os
import subprocess
import tarfile
import tempfile
from pathlib import Path

base=Path('/content/multisafe-private')
checkpoints=base/'checkpoints'
source=base/'source'
metadata=checkpoints/'epoch3-metadata.tar'
delta=checkpoints/'epoch3.delta.zlib'
manifest=base/'checkpoint-files.json'

def digest(path):
    with path.open('rb') as stream:
        return hashlib.file_digest(stream,'sha256').hexdigest()

assert os.stat(base).st_mode & 0o077 == 0
assert digest(metadata)=='5c323a3b40e81b36dfe24d8ecd318cb55bc79ef0c20a9766015c576ec76c6413'
assert digest(delta)=='d0252697268fcbb52bb7130ef108be2d4b75e27de30091a038f2637b163e3dbb'
assert digest(manifest)=='ba103378514e5082558dbe33d3b5ef38c882b9f1e675957c93b2c32dc0f32969'
assert digest(source/'scripts/checkpoint_delta.py')=='53fbc15e390ef2fdda93784e2f2a7c7e12877f1f2cbdc4180093058c9389830b'
final=checkpoints/'checkpoint-11250'
if final.exists():
    raise FileExistsError(final)
work=Path(tempfile.mkdtemp(prefix='epoch3-reconstruct-',dir=checkpoints))
with tarfile.open(metadata) as archive:
    names=archive.getnames()
    if any(not (name=='checkpoint-11250' or name.startswith('checkpoint-11250/')) for name in names):
        raise ValueError('Unexpected metadata archive member')
    archive.extractall(work,filter='data')
cp=work/'checkpoint-11250'
cmd=['uv','run','--no-sync','python','-m','scripts.checkpoint_delta','decode',
     '--base',str(checkpoints/'checkpoint-7500/model.safetensors'),
     '--other',str(delta),'--output',str(cp/'model.safetensors'),
     '--base-sha256','c735508c6f42d82b2a069d72b9ce06d8aebd5e83cc414e54c507f32151f519bd',
     '--target-sha256','31f03f14bd5855bbc024397f80996d4735ccc8ed620afd77b7f4250366d50474']
result=subprocess.run(cmd,cwd=source,capture_output=True,text=True,check=True)
print(result.stdout.strip())
files=json.loads(manifest.read_text())
prefix='checkpoint-11250/'
expected={k[len(prefix):]:v for k,v in files.items() if k.startswith(prefix)}
assert {str(p.relative_to(cp)) for p in cp.rglob('*') if p.is_file()}==set(expected)
for name, item in expected.items():
    path=cp/name
    assert path.stat().st_size==item['size'] and digest(path)==item['sha256'], name
os.rename(cp,final)
print('validated epoch-3 files',len(expected))
