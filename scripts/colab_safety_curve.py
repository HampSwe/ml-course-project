"""Launch a fixed 0.5B base or SFT-checkpoint Minionese generation."""
import hashlib
import json
import os
import shlex
import subprocess
from pathlib import Path

base=Path('/content/multisafe-curve'); source=base/'source'; stage=os.environ['CURVE_STAGE']
plans={
 'epoch1':('checkpoint-3750','9ab7b2ddc094c3a72ab56ded1658ec28c3c3740d4f9e7f41ad93a4c8a207c93f','sft-files.json'),
 'epoch2':('checkpoint-7500','c735508c6f42d82b2a069d72b9ce06d8aebd5e83cc414e54c507f32151f519bd','sft-files.json'),
 'base':('base-model','65a875ce0bbf228c67c91e2c4f7f5d1501b9bcd0d0398027498c366b4886fb1b','base-files.json'),
}
name,weights,manifest_name=plans[stage]; cp=base/'checkpoints'/name
manifest_path=base/manifest_name
expected_manifest_sha=os.environ['CURVE_MANIFEST_SHA256']
def digest(path):
 with path.open('rb') as f: return hashlib.file_digest(f,'sha256').hexdigest()
assert os.stat(base).st_mode & 0o077 == 0
assert len(expected_manifest_sha)==64 and digest(manifest_path)==expected_manifest_sha
if stage!='base': assert expected_manifest_sha=='ba103378514e5082558dbe33d3b5ef38c882b9f1e675957c93b2c32dc0f32969'
for path,sha in {
 'scripts/recover_control_eval.py':'0bf3560676202154c641d1c7aac97515cedccb81c1a704c156616643919d1214',
 'spp_mvp/evaluation.py':'4f2ab055425f8ec6a6c282dcf8fa03a7e2d476b1b85ce4e63fef6fe255781a6f',
 'scripts/coherence_checks.py':'9c91881980df3231e25899c49018bb18ec106cba50f33d670b7df2685cb5b879',
 'uv.lock':'91305e82b11cdaf131a307dc73cc64ce803f07a5a70853aff884809e82270058',
}.items(): assert digest(source/path)==sha,path
files=json.loads(manifest_path.read_text()); prefix=name+'/'
expected={k[len(prefix):]:v for k,v in files.items() if k.startswith(prefix)}
assert expected and {str(p.relative_to(cp)) for p in cp.rglob('*') if p.is_file()}==set(expected)
for path,info in expected.items():
 p=cp/path
 assert p.stat().st_size==info['size'] and digest(p)==info['sha256'],path
assert expected['model.safetensors']['sha256']==weights
assert expected['tokenizer.json']['sha256']=='be12f4375d655cc740864e3a9041bcddd8477942f209d9e7f27f6c8767162638'
template=base/'frozen-chat-template.jinja'
assert digest(template)=='4afab8361a4bd0c2994404e0b0851dbaad461a06e56bdfdb635aae3977473c19'
if stage!='base': assert digest(cp/'chat_template.jinja')==digest(template)
ps=subprocess.run(['ps','-eo','stat,args'],capture_output=True,text=True,check=True).stdout.splitlines()
if any('scripts.recover_control_eval generate' in line and not line.lstrip().startswith('Z') for line in ps):
 raise RuntimeError('A generation writer is already running')
root=base/'attempts'/f'{stage}-safety'
resume=os.environ.get('CURVE_RESUME')=='1'
if resume:
 if not root.is_dir() or not (root/'manifest.json').is_file(): raise ValueError('Missing restored attempt')
 expected_count=int(os.environ['CURVE_SAVED_RESPONSES'])
 if len(list((root/'responses').glob('*.json')))!=expected_count: raise ValueError('Restored response count differs')
else:
 root.mkdir(mode=0o700,parents=True,exist_ok=False)
cmd=['uv','run','--no-sync','python','-m','scripts.recover_control_eval','generate','--kind','safety',
 '--root',str(root),'--checkpoint',str(cp),'--weight-sha256',weights,
 '--code-sha','95a488d839849c2f419c83cd4972492d6f525d5c',
 '--max-new-tokens','600','--batch-size','4','--dtype','float32','--dataset',str(base/'dataset')]
if stage=='base': cmd+=['--template',str(template)]
shell=' '.join(map(shlex.quote,cmd))+'; rc=$?; printf "%s\\n" "$rc" > '+shlex.quote(str(root/'exit-code'))+'; exit "$rc"'
log=(root/('worker-resume.log' if resume else 'worker.log')).open('x'); os.chmod(root/('worker-resume.log' if resume else 'worker.log'),0o600)
p=subprocess.Popen(['bash','-lc',shell],cwd=source,stdin=subprocess.DEVNULL,stdout=log,
 stderr=subprocess.STDOUT,start_new_session=True,env={**os.environ,'PYTHONUNBUFFERED':'1'})
print('stage',stage,'validated files',len(expected),'PID',p.pid,'command',shlex.join(cmd))
