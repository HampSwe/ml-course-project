"""Judge an immutable base or SFT safety snapshot with the fixed rubric."""
import argparse
import asyncio
import fcntl
import os
from pathlib import Path
from types import SimpleNamespace
from scripts.recover_control_eval import item_files, judging, key, setup

RUN='/scratch/dejean/runs/2026-12-11-continuous-single-gpu-sft-3epochs-dispatch/control-0p5b/sft-only'
PLANS={
 'epoch1':(f'{RUN}/checkpoint-3750','9ab7b2ddc094c3a72ab56ded1658ec28c3c3740d4f9e7f41ad93a4c8a207c93f'),
 'epoch2':(f'{RUN}/checkpoint-7500','c735508c6f42d82b2a069d72b9ce06d8aebd5e83cc414e54c507f32151f519bd'),
 'base':('/scratch/dejean/safeMulti-dry-v12DcaWv/model','65a875ce0bbf228c67c91e2c4f7f5d1501b9bcd0d0398027498c366b4886fb1b'),
}

def main():
 p=argparse.ArgumentParser(description=__doc__); p.add_argument('--stage',choices=PLANS,required=True); p.add_argument('--root',type=Path,required=True); p.add_argument('--key-file',type=Path,required=True)
 a=p.parse_args(); cp,weights=PLANS[a.stage]
 template=Path('/scratch/dejean/runs/annotated-500k/posttraining-wildchat-30k/cache/tokenizer/chat_template.jinja') if a.stage=='base' else None
 args=SimpleNamespace(root=a.root,checkpoint=Path(cp),dataset=Path('/scratch/dejean/runs/annotated-500k/posttraining-wildchat-30k/eval-tools/dataset'),key_file=a.key_file,
   kind='safety',weight_sha256=weights,code_sha='95a488d839849c2f419c83cd4972492d6f525d5c',prompts=None,template=template,max_new_tokens=600,batch_size=4,dtype='float32')
 os.umask(0o077)
 with (a.root/'.writer.lock').open('w') as lock:
  fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
  items,_=setup(args); _,responses=item_files(a.root,items,'responses'); item_files(a.root,items,'labels')
  available=[item for item in items if key(item) in responses]
  if not available: raise ValueError('No generated responses in snapshot')
  print(f'Judging {a.stage} snapshot: {len(available)}/{len(items)} responses',flush=True)
  asyncio.run(judging(args,available))

if __name__=='__main__': main()
