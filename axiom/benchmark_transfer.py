"""Paired evaluation on fresh layouts with the same camera calibration for both models."""
import argparse
import hashlib
import json
from .transfer import BASE, CACHE, evaluate, compare, review, save
from .transfer_analysis import analyze


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model")
    parser.add_argument("--run", type=int, default=1)
    args = parser.parse_args()
    root = CACHE / "transfer-v3"
    selected = root / (args.model or json.loads((root/"selection.json").read_bytes())["checkpoint"])
    output = root / f"benchmark-{args.run}"
    output.mkdir(exist_ok=True)
    plan = {p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in (BASE,selected)}
    manifest = output / "manifest.json"
    if manifest.exists() and json.loads(manifest.read_bytes()) != plan:
        parser.error("Use a new run number with changed models")
    save(manifest, plan)
    comparison = {}
    for domain, offset, count, objects in [("test",0,100,2), (None,300,40,2), ("workshop",500,40,3)]:
        suite = domain or "original"
        reports = {}
        for name, model in [("selected", selected), ("base", BASE)]:
            reports[name] = evaluate(output, f"{suite}-{args.run}-{name}", model, domain,
                                     5000000+args.run*1000+offset, count, objects, faint=True)
        result = compare(reports["base"],reports["selected"])
        result["details"] = {k: analyze(v["rollouts"]) for k,v in reports.items()}
        comparison[suite] = result
        save(output / "comparison.json", comparison)
    save(output / "review.json",review(comparison))


if __name__ == "__main__":
    main()
