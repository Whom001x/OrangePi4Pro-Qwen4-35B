#!/usr/bin/env python3
"""Make optional, read-only LM8 lookup results for the CPU SDOT path. No model writes."""
import argparse
import json
import os
from pathlib import Path
import struct
import tempfile

def header(f):
    size, = struct.unpack('<Q', f.read(8))
    if not 0 < size <= 16 << 20:
        raise ValueError('invalid safetensors header')
    return 8 + size, json.loads(f.read(size))

def f32(x):
    return struct.unpack('<f', struct.pack('<f', x))[0]

def lut(model):
    with (model / 'luts.safetensors').open('rb') as f:
        pos, h = header(f)
        item = h['lm8']
        assert item['dtype'] == 'F32' and item['shape'] == [256]
        f.seek(pos + item['data_offsets'][0])
        values = struct.unpack('<256f', f.read(1024))
    inv = f32(127.0 / max(map(abs, values)))
    return bytes(max(-127, min(127, round(f32(v * inv)))) & 255 for v in values)

def prepare(model, dest):
    table = lut(model)
    dest.mkdir(parents=True, exist_ok=True)
    total = count = 0
    for meta in sorted(model.glob('layer_??_meta.json')):
        name = meta.name[:8]
        src = model / (name + '_packed.safetensors')
        linears = json.loads(meta.read_text())['linears']
        with src.open('rb') as f:
            st = os.fstat(f.fileno())
            base, h = header(f)
            entries = []
            for key, lin in linears.items():
                if lin['fmt'] != 'lm8':
                    continue
                info = h['lin.' + key + '.codes']
                start, end = info['data_offsets']
                m, n = lin['shape']
                if end - start != m * n or info['dtype'] != 'U8':
                    raise ValueError(key)
                entries.append((base + start, end - start))
            if not entries:
                continue
            entries.sort()
            # Check the model file identity and exact 256-byte integer LUT at load time.
            hdr = struct.pack('<8sQQQQQ', b'LAMQLM81', st.st_dev, st.st_ino,
                              st.st_size, st.st_mtime_ns, len(entries)) + table
            hdr += b''.join(struct.pack('<QQ', pos, length) for pos, length in entries)
            if len(hdr) > 4096:
                raise ValueError('too many entries')
            with tempfile.NamedTemporaryFile(dir=dest, delete=False) as tmp:
                try:
                    tmp.write(hdr.ljust(4096, b'\0'))
                    for pos, length in entries:
                        f.seek(pos)
                        left = length
                        while left:
                            block = f.read(min(left, 1 << 20))
                            if not block:
                                raise EOFError(src)
                            tmp.write(block.translate(table))
                            left -= len(block)
                        total += length
                        count += 1
                    tmp.flush()
                    os.fsync(tmp.fileno())
                    if src.stat().st_mtime_ns != st.st_mtime_ns:
                        raise ValueError('model changed during conversion')
                    os.replace(tmp.name, dest / (name + '.q8'))
                finally:
                    Path(tmp.name).unlink(missing_ok=True)
    print(f'LM8 cache {count} tensors, {total / 2**20:.1f} MiB in {dest}')

if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('model', type=Path)
    parser.add_argument('--dest', type=Path)
    args = parser.parse_args()
    prepare(args.model, args.dest or args.model / '.lamq-lm8-v1')
