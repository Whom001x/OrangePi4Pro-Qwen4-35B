#!/usr/bin/env python3
"""Build optional byte-exact, four-row LM5/LM6 cache, without modifying the source tensors."""
from pathlib import Path
import argparse
import ctypes as c
import json
import os
import struct
import tempfile
from prepare_lm8 import header

def prepare(model, dest):
    lib=c.CDLL(str(Path(__file__).resolve().parent/'build'/'pack_panel.so'))
    pack=lib.pack_panel
    pack.argtypes=[c.c_int,c.c_void_p,c.c_void_p,c.c_int,c.c_int]
    pack.restype=c.c_int
    dest.mkdir(parents=True,exist_ok=True)
    total=count=0
    for meta in [model/'head_meta.json',*sorted(model.glob('layer_??_meta.json'))]:
        name=meta.stem.removesuffix('_meta')
        src=model/(name+'_packed.safetensors')
        md=json.loads(meta.read_text())
        if name=='head':
            keys=[('b'+str(b['bucket']),5,b['rows'],md['shape'][1]) for b in md['buckets'] if b['fmt']=='lm5']
        else:
            keys=[('lin.'+key,6,*b['shape']) for key,b in md['linears'].items() if b['fmt']=='lm6']
        entries=[]
        with src.open('rb') as f:
            st=os.fstat(f.fileno())
            base,h=header(f)
            for k,bits,m,n in keys:
                item=h[k+'.codes']
                a,b=item['data_offsets']
                if m%4 or n%64 or b-a!=m*n*bits//8 or base+b>st.st_size or a<0:raise ValueError(k)
                entries.append((base+a,b-a,bits,m,n))
            if not entries:continue
            entries.sort()
            tags=b''.join(struct.pack('<I',n*8+bits) for _,_,bits,_,n in entries)
            if len(tags)>256:raise ValueError(name)
            hdr=struct.pack('<8sQQQQQ',b'LAMQPNL1',st.st_dev,st.st_ino,st.st_size,st.st_mtime_ns,len(entries))
            hdr+=tags.ljust(256,b'\0')+b''.join(struct.pack('<QQ',a,size) for a,size,*_ in entries)
            with tempfile.NamedTemporaryFile(dir=dest,delete=False) as out:
                try:
                    out.write(hdr.ljust(4096,b'\0'))
                    for pos,size,bits,m,n in entries:
                        f.seek(pos)
                        pitch=n*bits//8
                        step=max(4,((2<<20)//pitch)&~3)
                        buf=bytearray(step*pitch)
                        dst=bytearray(len(buf))
                        for row in range(0,m,step):
                            rows=min(step,m-row)
                            size_now=rows*pitch
                            if f.readinto(memoryview(buf)[:size_now])!=size_now:raise EOFError(src)
                            if pack(bits,c.addressof(c.c_char.from_buffer(buf)),c.addressof(c.c_char.from_buffer(dst)),rows,n):
                                raise ValueError('roundtrip failed '+str(pos))
                            out.write(memoryview(dst)[:size_now])
                        total+=size
                        count+=1
                    out.flush()
                    os.fsync(out.fileno())
                    now=src.stat()
                    if (now.st_dev,now.st_ino,now.st_size,now.st_mtime_ns)!=(st.st_dev,st.st_ino,st.st_size,st.st_mtime_ns):
                        raise ValueError('source changed during conversion')
                    os.replace(out.name,dest/(name+'.panel'))
                finally:
                    Path(out.name).unlink(missing_ok=True)
        if name=='head' or name.endswith('9'):print(name,total,'bytes validated',flush=True)
    print(f'Panel cache {count} tensors, {total/2**20:.2f} MiB in {dest}')

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('model',type=Path)
    p.add_argument('--dest',type=Path)
    a=p.parse_args()
    prepare(a.model,a.dest or a.model/'.lamq-panel-v1')
