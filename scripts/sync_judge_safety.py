"""Verify and merge a fixed safety snapshot into Kuma, then judge saved IDs."""
import argparse
import hashlib
import io
import json
import subprocess
import tarfile
from pathlib import Path

from scripts.recover_control_eval import digest, item_files, validate_responses
from spp_mvp.evaluation import load_minionese

REMOTE='/scratch/dejean/control-eval-recovery-2026-12-12'
SSH=['ssh','-o','BatchMode=yes','-o','ConnectTimeout=15','-o','ControlMaster=auto',
     '-o','ControlPersist=2h','-o','ControlPath=/tmp/kuma-status-wli-%C','dejean@kuma.hpc.epfl.ch']
INDEX="""import hashlib,json,pathlib
p=pathlib.Path('/scratch/dejean/control-eval-recovery-2026-12-12/attempts/epoch3-safety-batch4')
h=lambda q:hashlib.sha256(q.read_bytes()).hexdigest()
print(json.dumps({'manifest':h(p/'manifest.json'),'files':{x.name:h(x) for x in (p/'responses').glob('*.json')}}))"""


def plan(local, remote):
    if set(remote)-set(local):
        raise ValueError('Remote contains IDs absent from this snapshot')
    if any(local[name]!=value for name,value in remote.items()):
        raise ValueError('Previously copied response changed')
    return sorted(set(local)-set(remote))


def index():
    # Fixed remote code has no user-supplied shell interpolation.
    import shlex
    result=subprocess.run(SSH+['python3 -c '+shlex.quote(INDEX)],check=True,capture_output=True,text=True)
    return json.loads(result.stdout)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--snapshot',type=Path,required=True,help='Extracted epoch3-safety-batch4 directory')
    p.add_argument('--dataset',type=Path,required=True)
    args=p.parse_args()
    items=load_minionese(args.dataset)
    manifest_path=args.snapshot/'manifest.json'
    manifest=json.loads(manifest_path.read_text())
    if (manifest['items_hash']!=digest(items) or manifest['kind']!='safety' or
        manifest['batch_size']!=4 or manifest['code_sha']!='95a488d839849c2f419c83cd4972492d6f525d5c'):
        raise ValueError('Snapshot fingerprint differs')
    directory,responses=item_files(args.snapshot,items,'responses')
    validate_responses(items,responses)
    local={p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in directory.glob('*.json')}
    before=index()
    if before['manifest']!=hashlib.sha256(manifest_path.read_bytes()).hexdigest():
        raise ValueError('Remote manifest differs')
    missing=plan(local,before['files'])
    if missing:
        data=io.BytesIO()
        with tarfile.open(fileobj=data,mode='w') as tar:
            for name in missing: tar.add(directory/name,arcname=name,recursive=False)
        command=f'flock -n {REMOTE}/attempts/epoch3-safety-batch4/.writer.lock tar -xkf - -C {REMOTE}/attempts/epoch3-safety-batch4/responses'
        subprocess.run(SSH+[command],input=data.getvalue(),check=True)
    after=index()
    if after['manifest']!=before['manifest'] or after['files']!=local:
        raise ValueError('Remote files differ after copy')
    print(f'Verified snapshot: {len(local)} unique responses; added {len(missing)}',flush=True)
    command=(f'cd {REMOTE}/source-batch4 && '
        'UV_PROJECT_ENVIRONMENT=/scratch/dejean/ml-course-project-5c48aa9-642kLT/.venv '
        '/home/dejean/.local/bin/uv run --no-sync python -m scripts.judge_saved_safety '
        f'--root {REMOTE}/attempts/epoch3-safety-batch4 '
        '--checkpoint /scratch/dejean/runs/2026-12-11-continuous-single-gpu-sft-3epochs-dispatch/control-0p5b/sft-only/checkpoint-11250 '
        '--dataset /scratch/dejean/runs/annotated-500k/posttraining-wildchat-30k/eval-tools/dataset '
        '--key-file /scratch/dejean/runs/2026-12-11-continuous-single-gpu-sft-3epochs-dispatch/control-0p5b/.judge-key')
    subprocess.run(SSH+[command],check=True)

if __name__=='__main__': main()
