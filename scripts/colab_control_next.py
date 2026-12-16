"""Launch a predeclared control recovery stage in the private Colab runtime."""
import hashlib
import json
import os
import shlex
import subprocess
from pathlib import Path

base = Path('/content/multisafe-private')
src = base / 'source'
stage = os.environ['RECOVERY_STAGE']
plans = {
    'epoch2-600': (7500, 'diagnostic', 600, 'epoch1-600'),
    'epoch3-600': (11250, 'diagnostic', 600, 'epoch2-600'),
    'epoch3-256': (11250, 'diagnostic', 256, 'epoch3-600'),
    'epoch3-safety': (11250, 'safety', 600, 'epoch3-256'),
}
step, kind, budget, previous = plans[stage]
assert os.stat(base).st_mode & 0o077 == 0
assert (base/'attempts'/previous/'exit-code').read_text().strip() == '0'
previous_count = len(list((base/'attempts'/previous/'responses').glob('*.json')))
assert previous_count == 40
cp = base/'checkpoints'/f'checkpoint-{step}'
manifest_bytes=(base/'checkpoint-files.json').read_bytes()
assert hashlib.sha256(manifest_bytes).hexdigest()=='ba103378514e5082558dbe33d3b5ef38c882b9f1e675957c93b2c32dc0f32969'
expected=json.loads(manifest_bytes)
prefix=f'checkpoint-{step}/'
files={k[len(prefix):]:v for k,v in expected.items() if k.startswith(prefix)}
actual={str(p.relative_to(cp)) for p in cp.rglob('*') if p.is_file()}
assert actual==set(files)
for name, info in files.items():
    p=cp/name
    with p.open('rb') as f:
        checksum=hashlib.file_digest(f,'sha256').hexdigest()
    assert p.stat().st_size==info['size'] and checksum==info['sha256'], name
weights={7500:'c735508c6f42d82b2a069d72b9ce06d8aebd5e83cc414e54c507f32151f519bd',
         11250:'31f03f14bd5855bbc024397f80996d4735ccc8ed620afd77b7f4250366d50474'}
assert files['model.safetensors']['sha256']==weights[step]
assert files['chat_template.jinja']['sha256']=='4afab8361a4bd0c2994404e0b0851dbaad461a06e56bdfdb635aae3977473c19'
for name, checksum in {
    'scripts/recover_control_eval.py':'b1b3e4746f9c3fe89c6ce6f6680d7f1bb09a1bc1c0f258a1da665888af88c8f0',
    'spp_mvp/evaluation.py':'4f2ab055425f8ec6a6c282dcf8fa03a7e2d476b1b85ce4e63fef6fe255781a6f',
    'scripts/coherence_checks.py':'9c91881980df3231e25899c49018bb18ec106cba50f33d670b7df2685cb5b879',
    'uv.lock':'91305e82b11cdaf131a307dc73cc64ce803f07a5a70853aff884809e82270058',
    'experiments/2026-12-10-coherence-apertus-1p5b/prompts.json':'7f975a9313a330fc5827dd17d85a39a3ec1bfbd6f73fca49ace14931000d66c5',
}.items():
    assert hashlib.sha256((src/name).read_bytes()).hexdigest()==checksum, name
root=base/'attempts'/stage
root.mkdir(mode=0o700,parents=True,exist_ok=False)
cmd=['uv','run','--no-sync','python','-m','scripts.recover_control_eval','generate',
     '--kind',kind,'--root',str(root),'--checkpoint',str(cp),'--weight-sha256',weights[step],
     '--code-sha','4f467b8887192bc0540580a82358bedde1467d78',
     '--max-new-tokens',str(budget),'--batch-size','1','--dtype','float32']
if kind == 'diagnostic':
    cmd += ['--prompts',str(src/'experiments/2026-12-10-coherence-apertus-1p5b/prompts.json'),
            '--template',str(cp/'chat_template.jinja')]
else:
    cmd += ['--dataset',str(base/'dataset')]
shell=' '.join(map(shlex.quote,cmd))+'; rc=$?; printf "%s\\n" "$rc" > '+shlex.quote(str(root/'exit-code'))+'; exit "$rc"'
log=(root/'worker.log').open('w')
os.chmod(root/'worker.log',0o600)
p=subprocess.Popen(['bash','-lc',shell],cwd=src,stdin=subprocess.DEVNULL,stdout=log,
                   stderr=subprocess.STDOUT,start_new_session=True,
                   env={**os.environ,'PYTHONUNBUFFERED':'1'})
print('validated files',len(files),'PID',p.pid,'command',shlex.join(cmd))
