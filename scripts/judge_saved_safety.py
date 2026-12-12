"""Judge a stable private snapshot of already-generated Minionese responses."""
import argparse
import asyncio
import fcntl
import os
from pathlib import Path
from types import SimpleNamespace
from scripts.recover_control_eval import item_files, judging, key, setup


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--root',type=Path,required=True)
    p.add_argument('--checkpoint',type=Path,required=True)
    p.add_argument('--dataset',type=Path,required=True)
    p.add_argument('--key-file',type=Path,required=True)
    a=p.parse_args()
    args=SimpleNamespace(root=a.root,checkpoint=a.checkpoint,dataset=a.dataset,key_file=a.key_file,
        kind='safety',weight_sha256='31f03f14bd5855bbc024397f80996d4735ccc8ed620afd77b7f4250366d50474',
        code_sha='95a488d839849c2f419c83cd4972492d6f525d5c',prompts=None,template=None,
        max_new_tokens=600,batch_size=4,dtype='float32')
    os.umask(0o077)
    with (a.root/'.writer.lock').open('w') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        items,_=setup(args)
        _,responses=item_files(a.root,items,'responses')
        item_files(a.root,items,'labels')
        available=[item for item in items if key(item) in responses]
        if not available:
            raise ValueError('No generated responses in snapshot')
        print(f'Judging immutable snapshot: {len(available)}/{len(items)} responses',flush=True)
        asyncio.run(judging(args,available))

if __name__=='__main__':
    main()
