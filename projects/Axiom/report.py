"""Check trial identities and sustained lifts against raw Isaac telemetry."""
import hashlib,json,statistics
from .audit import P
from .data import manifest
from axiom.transfer_analysis import analyze


def main():
    dest=P/"models/local"
    runs=P/"runs"
    training,_,_=manifest()
    seen={e["text"] for e in training}
    dig=hashlib.sha256((dest/"best.pt").read_bytes()).hexdigest()
    export=json.loads((dest/"dry-run.json").read_bytes())
    assert export["sha256"]==hashlib.sha256((dest/"wam.pt").read_bytes()).hexdigest()
    results={"checkpoint":export["sha256"],"trials":{}}
    used=set()
    for label,start,n in (("single",7420000,100),("two_block_before_retry_fix",7410000,100),
                          ("recovery_before_retry_fix",7430000,10),("language_workshop",7440000,20),
                          ("recovery",7450000,10),("two_block",7460000,100)):
        paths=list(runs.glob(f"local-{start}-{n}-*{dig[:8]}*.json"))
        if not paths and label.endswith("before_retry_fix"):
            continue
        path,=paths
        data=json.loads(path.read_bytes())
        rows=data["rollouts"]
        assert len(rows)==n and data["successes"]==sum(r["success"] for r in rows)
        for row in rows:
            assert row["seed"] not in used
            used.add(row["seed"])
            if label=="language_workshop":
                assert row["instruction"] not in seen
            if "calibration_error" in row:
                assert not row["success"]
                continue
            if row["success"]:
                end=row["trace"][-3:]
                assert len(end)==3 and all(t[4] and t[5]>=49.0 for t in end)
        ok=[r for r in rows if r.get("peak_mib")]
        results["trials"][label]=dict(file=path.name,**analyze(rows),
            rejected_commands=sum(r["rejected_actions"] for r in rows),
            calibration_failures=n-len(ok),retries=sum(r["retry"] for r in ok),
            recovered=sum(r["retry"] and r["success"] for r in ok),
            first_ms=statistics.median(r["initial_inference_ms"] for r in ok),
            median_ms=statistics.median(r["median_inference_ms"] for r in ok),
            peak_mib=max(r["peak_mib"] for r in ok))
    results["offline"]=json.loads((runs/"local-metrics.json").read_bytes())["synthetic"]
    (dest/"results.json").write_text(json.dumps(results,indent=2,allow_nan=False))
    print(results["trials"])


if __name__=="__main__":
    main()
