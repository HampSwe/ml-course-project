"""Snapshot completed immutable per-item curve outputs to a private archive."""
import os
import tarfile
from pathlib import Path

base=Path('/content/multisafe-curve'); root=base/'attempts'
assert os.stat(base).st_mode & 0o077 == 0
if not root.is_dir(): raise ValueError('No curve attempts to snapshot')
tmp=base/'snapshot.tmp'; target=base/'snapshot.tar'
with tarfile.open(tmp,'w') as archive:
 for path in sorted(root.rglob('*.json')):
  archive.add(path,arcname=str(path.relative_to(base)),recursive=False)
os.chmod(tmp,0o600); os.replace(tmp,target)
print('private snapshot bytes',target.stat().st_size)
