"""Independent verification of full-lift limiting and RGB exposure bracketing."""
import argparse
from .transfer import CACHE, evaluate, compare, save


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--paired", action="store_true")
    args = parser.parse_args()
    root = CACHE/"transfer-v3"
    folder = root/"lift-check"
    folder.mkdir(exist_ok=True)
    model = folder/"limited.pt"
    if not model.exists():
        import torch
        from .train import save_atomic
        state = torch.load(root/"ascent.pt",map_location="cpu",weights_only=True)
        state["full_lift"] = True
        save_atomic(model,state)
    results = {}
    for name, domain, seed, count, objects in [
            ("single","test",5300000,100,1), ("dim","dim",5301000,100,4),
            ("test-2-selected","test",5302000,100,2),
            ("original",None,5303000,40,2), ("workshop-2-selected","workshop",5304000,40,3)]:
        current = evaluate(folder,name,model,domain,seed,count,objects=objects,faint=True,bracket=True)
        if args.paired and name in ("single","test-2-selected"):
            previous = evaluate(folder,name+"-previous",root/"ascent.pt",domain,seed,count,
                                objects=objects,faint=True)
            results[name]=compare(previous,current)
            save(folder/"paired.json",results)


if __name__ == "__main__":
    main()
