"""Compile and replay the frozen Figure 15 MXRot scheduling model."""
import argparse
import json
import os
import shutil
import subprocess
import tempfile
from pathlib import Path

ROOT=Path(__file__).resolve().parent


def replay(binary, shape, record=False):
    args=[*shape,0,0,0,0,31,10**12,int(record),1,1024]
    return json.loads(subprocess.check_output([str(binary),*map(str,args)]))


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("shape",nargs="*",type=int,metavar="DIM")
    p.add_argument("--verify",action="store_true",help="Compare three short cases against archived RTL")
    p.add_argument("--verify-model",action="store_true",help="Compare five additional regression shapes")
    p.add_argument("--record",action="store_true",help="Include transaction sequence")
    p.add_argument("--compiler",default="g++")
    args=p.parse_args()
    if args.verify or args.verify_model:
        if args.shape: p.error("omit dimensions when verifying")
    elif len(args.shape)!=3 or min(args.shape)<=0:
        p.error("provide positive M N K or use --verify")
    compiler=shutil.which(args.compiler)
    if compiler is None: p.error(f"C++ compiler not found: {args.compiler}")
    with tempfile.TemporaryDirectory(prefix="mxrot-fig15-") as tmp:
        binary=Path(tmp)/("replay.exe" if os.name=="nt" else "replay")
        subprocess.run([compiler,"-O3","-std=c++11","-DFIT_ONLY=0","-DLOAN_CAP=224",
                        "-DMID_CAP=1024",str(ROOT/"src/mxrot_fig15.cpp"),"-o",str(binary)],check=True)
        if args.verify or args.verify_model:
            if args.verify:
                ref=json.loads((ROOT/"reference/rtl_validation.json").read_text())
                for label, pair in ref.items():
                    row=pair["after"]
                    result=replay(binary,row["shape"])
                    actual=(result["total_cycles"]+1,result["read_requests"],result["write_requests"])
                    expected=(row["cycles"],row["reads"],row["writes"])
                    if actual!=expected: raise RuntimeError(f"{label}: {actual} != {expected}")
                    print(f"{label}: RTL aligned: {actual[0]} cycles, {actual[1]} reads, {actual[2]} writes")
            if args.verify_model:
                source=json.loads((ROOT/"reference/model_validation.json").read_text())
                for label, pair in source.items():
                    expected=pair["after"]
                    value=replay(binary,list(map(int,label.split("x"))))
                    fields=("total_cycles","read_requests","write_requests")
                    if any(value[f]!=expected[f] for f in fields): raise RuntimeError(f"Mismatch: {label}")
                    print(f"{label}: archived replay counters match")
        else:
            print(json.dumps(replay(binary,args.shape,args.record),indent=2))


if __name__=="__main__":
    main()
