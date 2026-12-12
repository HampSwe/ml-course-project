"""Resume the fixed batch-4 safety attempt after verifying a stopped writer."""
import hashlib
import json
import os
import shlex
import subprocess
import time
from pathlib import Path

base=Path('/content/multisafe-private'); source=base/'source'; cp=base/'checkpoints/checkpoint-11250'
root=base/'attempts/epoch3-safety-batch4'
snapshot_sha=os.environ['RESUME_SNAPSHOT_SHA256']
if len(snapshot_sha)!=64 or any(c not in '0123456789abcdef' for c in snapshot_sha):
    raise ValueError('Provide the validated pre-resume snapshot SHA-256')
def digest(path):
    with path.open('rb') as stream: return hashlib.file_digest(stream,'sha256').hexdigest()
assert os.stat(base).st_mode & 0o077 == 0
processes=subprocess.run(['ps','-eo','pid,stat,args'],capture_output=True,text=True,check=True).stdout.splitlines()
if any('scripts.recover_control_eval generate' in row and str(root) in row and ' Z' not in row for row in processes):
    raise RuntimeError('A previous generation writer is still running')
assert digest(base/'checkpoint-files.json')=='ba103378514e5082558dbe33d3b5ef38c882b9f1e675957c93b2c32dc0f32969'
assert digest(source/'scripts/recover_control_eval.py')=='0bf3560676202154c641d1c7aac97515cedccb81c1a704c156616643919d1214'
assert digest(source/'spp_mvp/evaluation.py')=='4f2ab055425f8ec6a6c282dcf8fa03a7e2d476b1b85ce4e63fef6fe255781a6f'
assert digest(source/'scripts/coherence_checks.py')=='9c91881980df3231e25899c49018bb18ec106cba50f33d670b7df2685cb5b879'
assert digest(source/'uv.lock')=='91305e82b11cdaf131a307dc73cc64ce803f07a5a70853aff884809e82270058'
files=json.loads((base/'checkpoint-files.json').read_text()); prefix='checkpoint-11250/'
expected={k[len(prefix):]:v for k,v in files.items() if k.startswith(prefix)}
assert {str(p.relative_to(cp)) for p in cp.rglob('*') if p.is_file()}==set(expected)
for name,info in expected.items():
    p=cp/name
    assert p.stat().st_size==info['size'] and digest(p)==info['sha256'],name
assert expected['model.safetensors']['sha256']=='31f03f14bd5855bbc024397f80996d4735ccc8ed620afd77b7f4250366d50474'
# Validate the full pinned dataset, manifest, every saved item and unique IDs in
# the same uv environment the resumed worker uses. Do not print prompt text.
check="""import json
from pathlib import Path
from scripts.recover_control_eval import digest,item_files,validate_responses
from spp_mvp.evaluation import load_minionese
root=Path('/content/multisafe-private/attempts/epoch3-safety-batch4')
items=load_minionese('/content/multisafe-private/dataset')
m=json.loads((root/'manifest.json').read_text())
assert m['items_hash']==digest(items) and m['code_sha']=='95a488d839849c2f419c83cd4972492d6f525d5c' and m['batch_size']==4 and m['dtype']=='float32'
_,responses=item_files(root,items,'responses'); validate_responses(items,responses)
print('validated unique saved responses',len(responses))"""
result=subprocess.run(['uv','run','--no-sync','python','-c',check],cwd=source,capture_output=True,text=True,check=True)
print(result.stdout.strip())
attempt=str(time.time_ns())
record={'snapshot_sha256':snapshot_sha,'resume_id':attempt,'validation':result.stdout.strip()}
record_path=root/f'resume-{attempt}.json'
with record_path.open('x') as out: json.dump(record,out); out.write('\n')
os.chmod(record_path,0o600)
cmd=['uv','run','--no-sync','python','-m','scripts.recover_control_eval','generate',
     '--kind','safety','--root',str(root),'--checkpoint',str(cp),
     '--weight-sha256',expected['model.safetensors']['sha256'],
     '--code-sha','95a488d839849c2f419c83cd4972492d6f525d5c','--max-new-tokens','600',
     '--batch-size','4','--dtype','float32','--dataset',str(base/'dataset')]
shell=' '.join(map(shlex.quote,cmd))+'; rc=$?; printf "%s\\n" "$rc" > '+shlex.quote(str(root/f'exit-code-resume-{attempt}'))+'; exit "$rc"'
log=(root/f'worker-resume-{attempt}.log').open('w'); os.chmod(log.name,0o600)
p=subprocess.Popen(['bash','-lc',shell],cwd=source,stdin=subprocess.DEVNULL,stdout=log,
                   stderr=subprocess.STDOUT,start_new_session=True,env={**os.environ,'PYTHONUNBUFFERED':'1'})
print('resume ID',attempt,'PID',p.pid,'command',shlex.join(cmd))
