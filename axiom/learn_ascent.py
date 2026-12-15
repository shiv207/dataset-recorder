"""Train a bounded lift-speed decision on completed Isaac pickup rewards."""
import torch
from .transfer import CACHE, evaluate, initial, update, save
from .train import save_atomic


def main():
    root = CACHE / "transfer-v3"
    state = torch.load(root/"best.pt", map_location="cpu", weights_only=True)
    state["ascent_policy"] = initial()
    start = root/"explore.pt"
    if not start.exists():
        save_atomic(start,state)
    result = evaluate(root,"explore",start,"train",4700000,100, faint=True)
    learned = update(state["ascent_policy"], result["rollouts"])
    state["ascent_policy"] = learned
    state["seen_simulation_seeds"] = sorted(set(state["seen_simulation_seeds"]) | set(learned["seeds"]))
    candidate = root/"ascent.pt"
    if not candidate.exists():
        save_atomic(candidate,state)
    save(root/"ascent.json",learned)
    visual = evaluate(root,"validation-visual",root/"best.pt","validation",4600000,40,faint=True)
    trial = evaluate(root,"validation-ascent",candidate,"validation",4600000,40,faint=True)
    selected = "ascent.pt" if trial["successes"] > visual["successes"] else "best.pt"
    save(root/"selection.json", dict(checkpoint=selected,visual=visual["successes"],
                                     ascent=trial["successes"],trials=40))


if __name__ == "__main__":
    main()
