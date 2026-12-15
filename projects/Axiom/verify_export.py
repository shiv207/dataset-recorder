"""Verify exported WAM rollout telemetry and optionally encode the first workshop trials."""
import argparse
import hashlib
import json
import statistics
from axiom.transfer_analysis import analyze
from .audit import P


def verify(report,expected,used):
    data=json.loads(report.read_bytes())
    rows=data["rollouts"]
    assert len(rows)==expected==data["trials"]
    for row in rows:
        assert row["seed"] not in used
        used.add(row["seed"])
        if "calibration_error" in row:
            assert not row["success"]
            continue
        trace=row["trace"]
        assert len(trace)==row["steps"]
        held=0
        verified=False
        for step,_,_,suction,attached,height_mm in trace:
            held=held+1 if attached and height_mm>=49 else 0
            verified |= held>=3
        assert verified==row["success"],row["seed"]
    summary=analyze(rows)
    assert summary["successes"]==data["successes"]
    valid=[r for r in rows if "peak_mib" in r]
    summary.update(report=report.name,calibration_failures=len(rows)-len(valid),
                   retries=sum(r["retry"] for r in valid),
                   recovered=sum(r["success"] and r["retry"] for r in valid),
                   rejected_commands=sum(r["rejected_actions"] for r in rows),
                   first_ms=statistics.median(r["initial_inference_ms"] for r in valid),
                   median_ms=statistics.median(r["median_inference_ms"] for r in valid),
                   peak_mib=max(r["peak_mib"] for r in valid))
    return summary


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--video",action="store_true")
    args=p.parse_args()
    root=P/"runs"
    model=P/"models/local/wam.pt"
    digest=hashlib.sha256(model.read_bytes()).hexdigest()
    assert digest==json.loads((model.parent/"dry-run.json").read_bytes())["sha256"]
    used=set()
    workshop=root/"export-7601000.json"
    stats=dict(sha256=digest,two_blocks=verify(root/"export-7600000.json",100,used),
               workshop=verify(workshop,20,used))
    result=json.dumps(stats,indent=2)
    (root/"export-results.json").write_text(result)
    print(result)
    if args.video:
        from axiom.showcase import export
        export(root,json.loads(workshop.read_bytes())["rollouts"][:3],
               frames_name=workshop.with_suffix(".frames").name,output_name="export-pickups.mp4")
