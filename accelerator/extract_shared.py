"""Prepare a paired gate/up projection from validated, model-specific byte caches."""
import struct,json,hashlib,os
from pathlib import Path
import argparse
parser=argparse.ArgumentParser(description=__doc__)
parser.add_argument("model",type=Path)
parser.add_argument("out",type=Path)
args=parser.parse_args()
src=args.model
out=args.out
out.mkdir(parents=True,exist_ok=True)
def header(f):
 n=struct.unpack('<Q',f.read(8))[0];return 8+n,json.loads(f.read(n))
def fetch(f,base,h,k):
 a,b=h[k]['data_offsets'];f.seek(base+a);x=f.read(b-a);assert len(x)==b-a;return x
def digest(b):return hashlib.sha256(b).hexdigest()
records={}
for i in range(40):
 name='layer_%02d'%i
 f=src/(name+'_packed.safetensors')
 stat=f.stat()
 with f.open('rb') as r, (src/'.lamq-lm8-v1'/(name+'.q8')).open('rb') as c:
  base,h=header(r)
  head=c.read(4096)
  magic,dev,ino,size,mtime,n=struct.unpack_from('<8s5Q',head)
  assert (magic,dev,ino,size,mtime)==(b'LAMQLM81',stat.st_dev,stat.st_ino,stat.st_size,stat.st_mtime_ns)
  lut=head[48:304]
  idx={};pos=4096
  for j in range(n):
   a,b=struct.unpack_from('<QQ',head,304+j*16);idx[(a,b)]=pos;pos+=b
  gu=[]
  for part in ['gate','up']:
   k='lin.mlp.shared_expert.'+part+'_proj.'
   raw=fetch(r,base,h,k+'codes')
   s=fetch(r,base,h,k+'s_in')
   if gu:assert signs==s
   signs=s
   a=h[k+'codes']['data_offsets'][0];b=len(raw)
   c.seek(idx[base+a,b])
   q=c.read(b)
   assert b==1048576 and q==raw.translate(lut)
   gu.append(q)
  data=b''.join(gu)
  # Pair FNV-1a signatures also checked by the runtime.
  (out/(name+'.q8')).write_bytes(data)
  records[i]=dict(sha256=digest(data),signs=digest(signs))
(out/'source.json').write_text(json.dumps(records))
print('40 layers, gate and up have identical input signs, bytes verified')
