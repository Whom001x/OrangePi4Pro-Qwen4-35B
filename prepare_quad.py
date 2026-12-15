"""Byte-exact 4-row SDOT panels derived from a validated LM8 cache."""
import os,json,struct,tempfile,argparse
from pathlib import Path
import numpy as np
from prepare_lm8 import header,lut

def prepare(model,dest):
    model=Path(model)
    dest.mkdir(parents=True,exist_ok=True)
    table=lut(model)
    count=total=0
    for md in sorted(model.glob("layer_??_meta.json")):
        name=md.name[:8]
        weights=model/(name+"_packed.safetensors")
        src=model/".lamq-lm8-v1"/(name+".q8")
        meta=json.loads(md.read_text())['linears']
        with weights.open("rb") as f:
            key=os.fstat(f.fileno())
            base,h=header(f)
        with src.open('rb') as f:
            st=os.fstat(f.fileno())
            hdr=f.read(4096)
            mg,dev,ino,size,mt,num=struct.unpack_from('<8sQQQQQ',hdr)
            assert 0<num<=64 and (mg,dev,ino,size,mt,hdr[48:304])==(b'LAMQLM81',key.st_dev,key.st_ino,key.st_size,key.st_mtime_ns,table)
            cursor=4096
            index={}
            for j in range(num):
                off,length=struct.unpack_from('<QQ',hdr,304+16*j)
                assert cursor+length<=st.st_size
                index[off,length]=cursor
                cursor+=length
            assert cursor==st.st_size
            entries=[]
            for k,v in meta.items():
                if v['fmt']!='lm8' or k in ('mlp.shared_expert.gate_proj','mlp.shared_expert.up_proj'):continue
                m,n=v['shape']
                a,b=h['lin.'+k+'.codes']['data_offsets']
                assert m*n==b-a and m%4==0 and n%64==0
                entries.append((index[base+a,b-a],b-a,m,n))
            entries.sort()
            if not entries:continue
            header_bytes=struct.pack('<8sQQQQQ',b'LAMQPNL1',st.st_dev,st.st_ino,st.st_size,st.st_mtime_ns,len(entries))
            tags=b''.join(struct.pack('<I',n*8+8) for a,size,m,n in entries)
            header_bytes+=tags.ljust(256,b'\0')+b''.join(struct.pack('<QQ',a,size) for a,size,m,n in entries)
            with tempfile.NamedTemporaryFile(dir=dest,delete=False) as tmp:
                try:
                    tmp.write(header_bytes.ljust(4096,b'\0'))
                    for offset,size,m,n in entries:
                        f.seek(offset)
                        stride=max(4,((1<<20)//n)&~3)
                        for r in range(0,m,stride):
                            rows=min(stride,m-r)
                            q=np.frombuffer(f.read(rows*n),dtype='u1').reshape(rows//4,4,n//4,4)
                            quad=np.ascontiguousarray(q.transpose(0,2,1,3))
                            if not np.array_equal(quad.transpose(0,2,1,3),q):raise RuntimeError(name)
                            tmp.write(memoryview(quad).cast('B'))
                        count+=1
                        total+=size
                    tmp.flush()
                    os.fsync(tmp.fileno())
                    fresh=src.stat()
                    assert (fresh.st_ino,fresh.st_mtime_ns,fresh.st_size)==(st.st_ino,st.st_mtime_ns,st.st_size)
                    os.replace(tmp.name,dest/(name+'.quad'))
                finally:Path(tmp.name).unlink(missing_ok=True)
    print(f"{count} LM8 projections, {total} bytes verified, {dest}",flush=True)
if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('model',type=Path)
    p.add_argument('dest',type=Path)
    a=p.parse_args()
    prepare(a.model,a.dest)
