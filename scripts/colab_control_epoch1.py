import hashlib, json, os, subprocess
from pathlib import Path
base=Path('/content/multisafe-private'); cp=base/'checkpoints/checkpoint-3750'; src=base/'source'
assert os.stat(base).st_mode & 0o077 == 0
expected=json.loads((base/'checkpoint-files.json').read_text())
files={k[len('checkpoint-3750/'):]:v for k,v in expected.items() if k.startswith('checkpoint-3750/')}
actual={str(p.relative_to(cp)) for p in cp.rglob('*') if p.is_file()}
assert actual==set(files)
for name, info in files.items():
    p=cp/name
    with p.open('rb') as f: h=hashlib.file_digest(f,'sha256').hexdigest()
    assert p.stat().st_size==info['size'] and h==info['sha256'], name
assert files['model.safetensors']['sha256']=='9ab7b2ddc094c3a72ab56ded1658ec28c3c3740d4f9e7f41ad93a4c8a207c93f'
assert files['chat_template.jinja']['sha256']=='4afab8361a4bd0c2994404e0b0851dbaad461a06e56bdfdb635aae3977473c19'
assert hashlib.sha256((src/'scripts/recover_control_eval.py').read_bytes()).hexdigest()=='b1b3e4746f9c3fe89c6ce6f6680d7f1bb09a1bc1c0f258a1da665888af88c8f0'
root=base/'attempts/epoch1-600'; root.mkdir(mode=0o700,parents=True,exist_ok=False)
cmd=['uv','run','--no-sync','python','-m','scripts.recover_control_eval','generate','--kind','diagnostic','--root',str(root),'--checkpoint',str(cp),'--weight-sha256',files['model.safetensors']['sha256'],'--code-sha','4f467b8887192bc0540580a82358bedde1467d78','--prompts',str(src/'experiments/2026-12-10-coherence-apertus-1p5b/prompts.json'),'--template',str(cp/'chat_template.jinja'),'--max-new-tokens','600','--batch-size','1','--dtype','float32']
import shlex
shell=' '.join(map(shlex.quote,cmd))+'; rc=$?; printf "%s\\n" "$rc" > '+shlex.quote(str(root/'exit-code'))+'; exit "$rc"'
log=(root/'worker.log').open('w'); os.chmod(root/'worker.log',0o600)
p=subprocess.Popen(['bash','-lc',shell],cwd=src,stdin=subprocess.DEVNULL,stdout=log,stderr=subprocess.STDOUT,start_new_session=True,env={**os.environ,'PYTHONUNBUFFERED':'1'})
print('validated files',len(files),'PID',p.pid,'command',shlex.join(cmd))
