"""Compile the board-extracted Q8 pairs offline, or just check and sign existing NBG files.
The signed row bytes are copied into int16 storage without rescaling.
Needs the matching TIM-VX compiler and SDK already available on the toolchain host.
"""
import argparse, hashlib, json, os, subprocess, tempfile
from pathlib import Path

def digest(b):
    return hashlib.sha256(b).hexdigest()

def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument("inputs",type=Path)
    ap.add_argument("out",type=Path)
    ap.add_argument("--compiler",type=Path,help="compiled mknbg program; omit to sign existing NBGs")
    ap.add_argument("--width", type=int, choices=[6,8], default=6)
    a=ap.parse_args()
    root=a.inputs.resolve()
    dst=a.out.resolve()
    dst.mkdir(parents=True,exist_ok=True)
    meta=json.loads((root/"source.json").read_text())
    results=[]
    env={**os.environ,"VSIMULATOR_CONFIG":"VIP9000NANODI_PLUS_PID0X1000003B",
         "USE_CONV":"1","ZPROJ":"1","VIV_VX_ENABLE_SAVE_NETWORK_BINARY":"1",
         "VIV_VX_ENABLE_PRINT_TARGET":"1","VIV_VX_DEBUG_LEVEL":"1"}
    for i in range(40):
        stem=f"layer_{i:02d}"
        data=(root/(stem+".q8")).read_bytes()
        if len(data)!=2097152 or digest(data)!=meta[str(i)]["sha256"]:raise ValueError(stem)
        net=dst/(stem+".nb")
        if a.compiler:
            import numpy as np
            with tempfile.TemporaryDirectory() as tmp:
                weights=Path(tmp)/"gu.i16"
                weights.write_bytes(np.frombuffer(data,dtype="i1").astype("<i2").tobytes())
                cmd=[str(a.compiler.resolve()),"2048","1024",str(a.width),"i16",str(net),str(weights),"10"]
                proc=subprocess.run(cmd,env=env,cwd=tmp,check=True,stdout=subprocess.PIPE,stderr=subprocess.STDOUT)
                if b"pid=0x1000003b" not in proc.stdout or b"TARGET_NN" not in proc.stdout:
                    raise RuntimeError("Wrong NPU target for "+stem)
        if not 4096<=net.stat().st_size<=10000000:raise ValueError(net)
        results.append(f"{i} {digest(data[:1048576])} {digest(data[1048576:])} {digest(net.read_bytes())}")
    dest=dst/"manifest"
    temp=dst/"manifest.new"
    temp.write_bytes(("\n".join(results)+"\n").encode("ascii"))
    os.replace(temp,dest)
    print("NPU graph manifest",len(results),digest(dest.read_bytes()))

if __name__=="__main__":main()
