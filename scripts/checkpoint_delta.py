"""Transfer a checkpoint losslessly as a compressed XOR against a verified base."""
import argparse
import hashlib
import os
import tempfile
import zlib
from pathlib import Path

import numpy as np

CHUNK = 1024 * 1024


def run(mode, base, other, output, base_hash, target_hash):
    if output.exists():
        raise FileExistsError(output)
    output.parent.mkdir(parents=True, exist_ok=True)
    base_digest, target_digest = hashlib.sha256(), hashlib.sha256()
    with base.open('rb') as before, other.open('rb') as after, tempfile.NamedTemporaryFile(dir=output.parent, delete=False) as tmp:
        temp = Path(tmp.name)
        if mode == 'encode':
            codec = zlib.compressobj(1)
            while chunk := before.read(CHUNK):
                new = after.read(len(chunk))
                if len(new) != len(chunk):
                    raise ValueError('Checkpoint sizes differ')
                base_digest.update(chunk); target_digest.update(new)
                difference = np.bitwise_xor(np.frombuffer(chunk,dtype='u1'), np.frombuffer(new,dtype='u1')).tobytes()
                tmp.write(codec.compress(difference))
            if after.read(1):
                raise ValueError('Checkpoint sizes differ')
            tmp.write(codec.flush())
        else:
            codec = zlib.decompressobj()
            while compressed := after.read(CHUNK):
                while compressed:
                    difference = codec.decompress(compressed, CHUNK)
                    compressed = codec.unconsumed_tail
                    chunk = before.read(len(difference))
                    if len(chunk) != len(difference):
                        raise ValueError('Delta exceeds base checkpoint')
                    restored = np.bitwise_xor(np.frombuffer(chunk,dtype='u1'), np.frombuffer(difference,dtype='u1')).tobytes()
                    base_digest.update(chunk); target_digest.update(restored)
                    tmp.write(restored)
            if not codec.eof or codec.unused_data or before.read(1):
                raise ValueError('Incomplete delta, trailing data, or checkpoint size mismatch')
        tmp.flush(); os.fsync(tmp.fileno())
    if base_digest.hexdigest() != base_hash or target_digest.hexdigest() != target_hash:
        raise ValueError('Checkpoint checksum mismatch; output not accepted')
    os.link(temp,output)
    temp.unlink()
    print(f'{mode}: {output.stat().st_size} bytes; base and target SHA-256 verified',flush=True)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('mode',choices=('encode','decode'))
    parser.add_argument('--base',type=Path,required=True)
    parser.add_argument('--other',type=Path,required=True,help='target for encode, compressed delta for decode')
    parser.add_argument('--output',type=Path,required=True)
    parser.add_argument('--base-sha256',required=True)
    parser.add_argument('--target-sha256',required=True)
    args=parser.parse_args()
    os.umask(0o077)
    run(args.mode,args.base,args.other,args.output,args.base_sha256,args.target_sha256)


if __name__ == '__main__':
    main()
