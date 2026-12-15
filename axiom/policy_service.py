"""Local policy sidecar for Isaac Sim's separate Python environment."""

import argparse
from base64 import b64decode
import json
import sys
import time

import numpy as np
import torch

from .policy import Policy


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    args = parser.parse_args()
    torch.set_num_threads(4)
    policy = Policy(args.checkpoint, args.device)
    target = None
    print(json.dumps({"ready": True, "remember_target": policy.target_decoder is not None,
                      "seen_simulation_seeds": policy.seen_simulation_seeds}), flush=True)
    for line in sys.stdin:
        request = json.loads(line)
        rgb = np.frombuffer(b64decode(request.pop("rgb")), dtype=np.uint8).reshape(request.pop("shape"))
        started = time.perf_counter()
        if policy.target_decoder is not None:
            if target is None or request.get("previous") is None:
                target = None
                initial, step = request["pose"], 0
            prediction = policy.predict_chunks(rgb, target, initial, step, **request)
            step += 1
            target = prediction["remembered_target"]
        else:
            prediction = policy.predict(rgb, **request)
        print(json.dumps({**prediction, "inference_ms": 1000*(time.perf_counter()-started)},
                         allow_nan=False), flush=True)


if __name__ == "__main__":
    main()
