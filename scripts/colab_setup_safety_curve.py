"""Verify and unpack the fixed curve inputs, then install the locked T4 environment."""
import hashlib
import os
import subprocess
import tarfile
from pathlib import Path

base=Path('/content/multisafe-curve')
assert base.is_dir() and os.stat(base).st_mode & 0o077 == 0
hashes={
 'code-batch4.tar':'7ebc8d32b691472db89448f62c0e75c6a7c50b184ec09b2e82b4345a82e498c8',
 'dataset.tar':'b3eef2ddd211f5eafc1338e3c78c033794cecaba3ed6a1b8774f7e35a0bc67da',
 'frozen-chat-template.jinja':'4afab8361a4bd0c2994404e0b0851dbaad461a06e56bdfdb635aae3977473c19',
 'sft-files.json':'ba103378514e5082558dbe33d3b5ef38c882b9f1e675957c93b2c32dc0f32969',
 'base-files.json':'58d7aef7d2e6f9de0efbd2784dc9de2bde99c1f415c735bfe5be2c1e476220da',
}
for name,expected in hashes.items():
 p=base/name
 with p.open('rb') as f: actual=hashlib.file_digest(f,'sha256').hexdigest()
 assert actual==expected,name
 os.chmod(p,0o600)
for archive_name,directory in (('code-batch4.tar','source'),('dataset.tar','dataset')):
 target=base/directory; target.mkdir(mode=0o700,exist_ok=True)
 with tarfile.open(base/archive_name) as archive: archive.extractall(target,filter='data')
log=base/'setup.log'
with log.open('x') as stream:
 os.chmod(log,0o600)
 result=subprocess.run(['uv','sync','--locked','--extra','cu128'],cwd=base/'source',stdout=stream,stderr=subprocess.STDOUT)
if result.returncode: raise RuntimeError(f'uv sync failed with exit {result.returncode}; see private setup log')
print('verified input hashes and installed locked cu128 environment')
