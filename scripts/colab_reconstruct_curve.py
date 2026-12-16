"""Reconstruct and verify an epoch-2 or base checkpoint from epoch-1 bytes."""
import hashlib
import json
import os
import subprocess
import tarfile
import tempfile
from pathlib import Path

base=Path('/content/multisafe-curve'); checkpoints=base/'checkpoints'; source=base/'source'
stage=os.environ['CURVE_STAGE']
plans={
 'epoch2':('checkpoint-7500','c735508c6f42d82b2a069d72b9ce06d8aebd5e83cc414e54c507f32151f519bd','sft-files.json'),
 'base':('base-model','65a875ce0bbf228c67c91e2c4f7f5d1501b9bcd0d0398027498c366b4886fb1b','base-files.json'),
}
name,weights,manifest_name=plans[stage]
metadata=checkpoints/f'{stage}-metadata.tar'; delta=checkpoints/f'{stage}.delta.zlib'; manifest=base/manifest_name

def digest(path):
 with path.open('rb') as stream: return hashlib.file_digest(stream,'sha256').hexdigest()

assert os.stat(base).st_mode & 0o077 == 0
for path,env in ((metadata,'CURVE_METADATA_SHA256'),(delta,'CURVE_DELTA_SHA256'),(manifest,'CURVE_MANIFEST_SHA256')):
 expected=os.environ[env]; assert len(expected)==64 and digest(path)==expected,path
if stage=='epoch2':
 assert digest(manifest)=='ba103378514e5082558dbe33d3b5ef38c882b9f1e675957c93b2c32dc0f32969'
 assert digest(metadata)=='4eef46ab8f6af146607d96f35c826e6a304ff9ab213542a406ecccfab4b7453c'
 assert digest(delta)=='cd071ec2d35275447412d3280ca1621fa7608c3f51f1c0c10c55c4901c06f412'
assert digest(source/'scripts/checkpoint_delta.py')=='53fbc15e390ef2fdda93784e2f2a7c7e12877f1f2cbdc4180093058c9389830b'
final=checkpoints/name
if final.exists(): raise FileExistsError(final)
work=Path(tempfile.mkdtemp(prefix=f'{stage}-reconstruct-',dir=checkpoints))
with tarfile.open(metadata) as archive:
 if any(not (n==name or n.startswith(name+'/')) for n in archive.getnames()): raise ValueError('Unexpected metadata member')
 archive.extractall(work,filter='data')
cp=work/name
cmd=['uv','run','--no-sync','python','-m','scripts.checkpoint_delta','decode',
 '--base',str(checkpoints/'checkpoint-3750/model.safetensors'),'--other',str(delta),'--output',str(cp/'model.safetensors'),
 '--base-sha256','9ab7b2ddc094c3a72ab56ded1658ec28c3c3740d4f9e7f41ad93a4c8a207c93f','--target-sha256',weights]
result=subprocess.run(cmd,cwd=source,capture_output=True,text=True,check=True); print(result.stdout.strip())
files=json.loads(manifest.read_text()); prefix=name+'/'
expected={k[len(prefix):]:v for k,v in files.items() if k.startswith(prefix)}
assert expected and {str(p.relative_to(cp)) for p in cp.rglob('*') if p.is_file()}==set(expected)
for path,info in expected.items():
 p=cp/path; assert p.stat().st_size==info['size'] and digest(p)==info['sha256'],path
os.rename(cp,final)
print('stage',stage,'validated files',len(expected))
