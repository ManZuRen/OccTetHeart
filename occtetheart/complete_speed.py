"""Complete a paired speed study, preserving the original cases and finished arms."""
import argparse
from datetime import datetime
import json
import os
from pathlib import Path
import subprocess
import sys


def plan(out):
    p=json.loads((out/"protocol.json").read_text())
    base={"projection_occ":"cuda_combined200","occupancy":"combined200"}[p["study"]]
    arms=[prefix+"_"+base for prefix in ("fused","tile","graph","both")]
    if p["methods"] not in (arms[:2],arms):
        raise ValueError(f"Not a supported speed protocol: {p['methods']}")
    cmd=[sys.executable,"-m","occtetheart.benchmark_occupancy","--resume","--out",str(out),
         "--study",p["study"],"--arms",*arms]
    if len(p["methods"])==2:
        cmd.append("--extend-speed")
    for key in ("snapshot_every","threads","eval_device","projection_weight","inn_lr","seed"):
        cmd.extend(["--"+key.replace("_","-"),str(p[key])])
    if p["visualize"]:
        cmd.append("--visualize")
    missing=[]
    for name,folder in p["cases"].items():
        if Path(folder).name!=name:
            raise ValueError(f"Inconsistent case path: {folder}")
        cmd.extend(["--case-dir",folder])
        for arm in arms:
            if not (out/"runs"/name/arm/"benchmark_done.json").is_file():
                missing.append((name,arm))
    return p,cmd,missing


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("out",nargs="?",type=Path)
    args=parser.parse_args()
    if args.out:
        out=args.out.resolve()
    else:
        root=Path(os.environ["ROOT"])/"outputs"
        folders=sorted(path.parent for path in root.glob("occ_cuda_speed_*/protocol.json"))
        if not folders:
            parser.error("No joint speed study found. Pass its output directory explicitly.")
        out=folders[-1].resolve()
    protocol,cmd,missing=plan(out)
    print(f"[output] {out}\n[original] {protocol['methods']}\n[missing] {len(missing)} {missing}",flush=True)
    if not missing:
        print("[ok] All four arms already finished")
        return
    if (out/"failures.csv").exists():
        print((out/"failures.csv").read_text()[-2000:],flush=True)
    log=out/("graph_preflight_"+datetime.now().strftime("%Y%m%d_%H%M%S")+".log")
    print(f"[preflight] {log}",flush=True)
    with log.open("w") as f:
        rc=subprocess.run([sys.executable,"-u","-m","tests.check_graph_nvp"],stdout=f,stderr=subprocess.STDOUT).returncode
    print(log.read_text(),flush=True)
    if rc:
        sys.exit(f"Graph preflight failed, prior results unchanged. See {log}")
    os.environ["OCC_SAMPLE_EVERY"]=protocol["sample_every"]
    subprocess.run(cmd,check=True)
    print((out/"aggregate.csv").read_text())


if __name__=="__main__":
    main()
