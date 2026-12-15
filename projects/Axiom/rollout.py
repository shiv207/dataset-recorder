"""Launch isolated Isaac trials from the training interpreter."""
import argparse,json,subprocess,statistics,hashlib
from .audit import P,ROOT
from axiom.mesh_run import ASSET
from axiom.transfer_analysis import analyze


def run(model,seed,n,objects,domain,fault=False,budget=100,rephrase=False):
    path=P/"models"/model/"best.pt"
    digest=hashlib.sha256(path.read_bytes()).hexdigest()
    name=f"{model}-{seed}-{n}-{objects}-{domain}-{digest[:8]}"
    if fault:
        name+="-short"
    if budget!=100:
        name+=f"-ticks{budget}"
    if rephrase:
        name+="-rephrased"
    report=P/"runs"/(name+".json")
    if not report.exists():
        cmd=[ROOT/"scripts/isaac.cmd","axiom.evaluate","--wam","--checkpoint",path,
             "--asset",ASSET,"--data",ROOT/".axiom-cache/datasets/paired-v1","--policy-device","cuda",
             "--control","chunk","--random-home","--camera-mount","fiducial","--faint-markers",
             "--objects",str(objects),"--budget",str(budget),"--seed",str(seed),"--trials",str(n),"--report",report]
        if domain!="plain":
            cmd+=["--domain",domain]
        if fault:
            cmd+=["--short-seal"]
        if rephrase:
            cmd+=["--rephrase"]
        print(name,flush=True)
        with report.with_suffix(".log").open("w") as log:
            subprocess.run(cmd,cwd=ROOT,stdout=log,stderr=subprocess.STDOUT,check=True)
    rows=json.loads(report.read_bytes())["rollouts"]
    valid=[r for r in rows if "peak_mib" in r]
    summary=analyze(rows)
    if valid:
        summary.update(peak_mib=max(r["peak_mib"] for r in valid),
                       first_ms=statistics.median(r["initial_inference_ms"] for r in valid),
                       median_ms=statistics.median(r["median_inference_ms"] for r in valid),
                       retries=sum(r["retry"] for r in valid),
                       recovered=sum(r["success"] and r["retry"] for r in valid))
    print(summary,flush=True)
    return rows,summary


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("model")
    p.add_argument("--seed",type=int,default=7100000)
    p.add_argument("--n",type=int,default=10)
    p.add_argument("--objects",type=int,default=1)
    p.add_argument("--domain",default="plain")
    p.add_argument("--fault",action="store_true")
    p.add_argument("--budget",type=int,default=100)
    p.add_argument("--rephrase",action="store_true")
    a=p.parse_args()
    run(a.model,a.seed,a.n,a.objects,a.domain,a.fault,a.budget,a.rephrase)
