"""Matched end-to-end WAM and action-only Isaac evaluation."""
from axiom.transfer import compare,save
from .audit import P
from .rollout import run


def main():
    results={}
    for label,seed,n,count,domain in [
        ("single",7200000,100,1,"plain"),("shifted",7210000,20,2,"test")]:
        runs={}
        results[label]={}
        for model in ("real","control"):
            rows,summary=run(model,seed,n,count,domain)
            results[label][model]=summary
            runs[model]={"rollouts":rows}
            save(P/"runs"/"comparison.json",results)
        results[label]["paired"]=compare(runs["control"],runs["real"])
        save(P/"runs"/"comparison.json",results)


if __name__=="__main__":
    main()
