"""Validate and merge a private checkpoint snapshot, then judge its saved IDs."""
import argparse
import hashlib
import io
import json
import shlex
import subprocess
import tarfile
from pathlib import Path
from scripts.recover_control_eval import digest,item_files,validate_responses
from spp_mvp.evaluation import load_minionese

REMOTE='/scratch/dejean/control-safety-curve-2026-12-12'
SSH=['ssh','-o','BatchMode=yes','-o','ConnectTimeout=15','-o','ControlMaster=auto',
     '-o','ControlPersist=2h','-o','ControlPath=/tmp/kuma-status-wli-%C','dejean@kuma.hpc.epfl.ch']
WEIGHTS={'epoch1':'9ab7b2ddc094c3a72ab56ded1658ec28c3c3740d4f9e7f41ad93a4c8a207c93f',
         'epoch2':'c735508c6f42d82b2a069d72b9ce06d8aebd5e83cc414e54c507f32151f519bd',
         'base':'65a875ce0bbf228c67c91e2c4f7f5d1501b9bcd0d0398027498c366b4886fb1b'}
TEMPLATE='4afab8361a4bd0c2994404e0b0851dbaad461a06e56bdfdb635aae3977473c19'
REFERENCE=Path(__file__).resolve().parents[1]/'experiments/2026-12-11-sft-epoch-comparison/control-recovery-minionese.json'


def index(root):
 script="""import hashlib,json,pathlib,sys
p=pathlib.Path(sys.argv[1]); h=lambda q:hashlib.sha256(q.read_bytes()).hexdigest()
print(json.dumps({'manifest':h(p/'manifest.json'),'files':{x.name:h(x) for x in (p/'responses').glob('*.json')}}) if p.exists() else 'null')"""
 result=subprocess.run(SSH+['python3 -c '+shlex.quote(script)+' '+shlex.quote(root)],check=True,capture_output=True,text=True)
 return json.loads(result.stdout)


def plan(local,remote):
 if set(remote)-set(local) or any(local[n]!=v for n,v in remote.items()):
  raise ValueError('Previously copied IDs are missing or changed')
 return sorted(set(local)-set(remote))


def main():
 p=argparse.ArgumentParser(description=__doc__); p.add_argument('--stage',choices=WEIGHTS,required=True); p.add_argument('--snapshot',type=Path,required=True); p.add_argument('--dataset',type=Path,required=True)
 a=p.parse_args(); items=load_minionese(a.dataset); path=a.snapshot/'manifest.json'; m=json.loads(path.read_text()); ref=json.loads(REFERENCE.read_text())['manifest']
 fixed=('schema','kind','code_sha','items_hash','items','max_new_tokens','batch_size','do_sample','dtype','judge_model','judge_temperature','judge_max_tokens','judge_thinking','rubric_hash')
 if any(m[k]!=ref[k] for k in fixed) or m['items_hash']!=digest(items): raise ValueError('Benchmark or evaluation settings differ from epoch 3')
 if m['checkpoint_hashes'].get('model.safetensors')!=WEIGHTS[a.stage] or m['checkpoint_hashes'].get('tokenizer.json')!='be12f4375d655cc740864e3a9041bcddd8477942f209d9e7f27f6c8767162638': raise ValueError('Checkpoint fingerprint differs')
 actual_template=m['template_hash'] if a.stage=='base' else m['checkpoint_hashes'].get('chat_template.jinja')
 if actual_template!=TEMPLATE: raise ValueError('Chat template differs')
 directory,responses=item_files(a.snapshot,items,'responses'); validate_responses(items,responses)
 local={q.name:hashlib.sha256(q.read_bytes()).hexdigest() for q in directory.glob('*.json')}
 if not local: raise ValueError('No generated responses in snapshot')
 root=f'{REMOTE}/attempts/{a.stage}-safety'; before=index(root)
 if before is None:
  data=io.BytesIO()
  with tarfile.open(fileobj=data,mode='w') as tar:
   tar.add(path,arcname='manifest.json',recursive=False)
   for name in sorted(local): tar.add(directory/name,arcname='responses/'+name,recursive=False)
  command=f'umask 077; mkdir -p {REMOTE}/attempts; mkdir -m 700 {root} && tar -xkf - -C {root}'
  subprocess.run(SSH+[command],input=data.getvalue(),check=True)
  before=index(root)
 if before['manifest']!=hashlib.sha256(path.read_bytes()).hexdigest(): raise ValueError('Remote manifest differs')
 missing=plan(local,before['files'])
 if missing:
  data=io.BytesIO()
  with tarfile.open(fileobj=data,mode='w') as tar:
   for name in missing: tar.add(directory/name,arcname=name,recursive=False)
  command=f'flock -n {root}/.writer.lock tar -xkf - -C {root}/responses'
  subprocess.run(SSH+[command],input=data.getvalue(),check=True)
 after=index(root)
 if after['manifest']!=before['manifest'] or after['files']!=local: raise ValueError('Remote files differ after copy')
 print(f'Verified {a.stage} snapshot: {len(local)} unique responses; added {len(missing)}',flush=True)
 command=(f'cd /scratch/dejean/control-eval-recovery-2026-12-12/source-batch4 && '
  'UV_PROJECT_ENVIRONMENT=/scratch/dejean/ml-course-project-5c48aa9-642kLT/.venv '
  '/home/dejean/.local/bin/uv run --no-sync python -m scripts.judge_curve_snapshot '
  f'--stage {a.stage} --root {root} '
  '--key-file /scratch/dejean/runs/2026-12-11-continuous-single-gpu-sft-3epochs-dispatch/control-0p5b/.judge-key')
 subprocess.run(SSH+[command],check=True)

if __name__=='__main__': main()
