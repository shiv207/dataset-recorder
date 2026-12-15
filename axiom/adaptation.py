"""Contextual bandit for one visual and contact decision per pickup."""
import numpy as np

# Background correction strength and change to the estimated contact height (metres).
ACTIONS = ((0., 0.), (1., 0.), (1., -.0018), (0., -.0018))


def ascent(image, target, pose, policy, draw=None):
    """Choose a vertical step cap during the initial ascent, in metres per policy tick."""
    x,y,z = target
    state = np.clip([1., (z+.092)/.008, (np.hypot(x-pose[0], y-pose[1])-.15)/.1,
                     (float(image[::8,::8].mean())-150)/70], -2., 2.)
    values = np.asarray(policy["weights"]) @ state
    action = int(values.argmax())
    if draw is not None:
        rng = np.random.default_rng(draw)
        if rng.random() < policy["epsilon"]:
            action = int(rng.integers(4))
    cap = (.022, .009, .007, .0055)[action]
    return dict(action=action, state=state.tolist(), values=values.tolist(), cap=cap)


def choose(image, policy, draw=None):
    pixels = image[::4, ::4].reshape(-1, 3).astype(float)
    center = np.median(pixels, axis=0)
    level = center.mean()
    state = np.array([1., (level-160)/80, (center.max()-center.min())/55,
                      (pixels.std()-40)/35]).clip(-2, 2)
    values = np.asarray(policy["weights"]) @ state
    action = int(values.argmax())
    if draw is not None:
        rng = np.random.default_rng(draw)
        if rng.random() < policy["epsilon"]:
            action = int(rng.integers(len(ACTIONS)))
    mix, dz = ACTIONS[action]
    if mix:
        rgb = image.astype(np.float32)
        # Correct the dominant tabletop without bleaching saturated objects.
        distance = np.linalg.norm(rgb-center, axis=2, keepdims=True)
        background = np.exp(-.5*(distance/52)**2)
        corrected = rgb + background*(165-center)
        image = np.clip(corrected, 0, 255).astype(np.uint8)
    return image, dz, dict(state=state.tolist(), action=action, values=values.tolist())


def initial():
    return dict(weights=np.zeros((len(ACTIONS), 4)).tolist(), epsilon=1., rounds=0,
                gram=[(np.eye(4)*3).tolist() for _ in ACTIONS], returns=np.zeros((len(ACTIONS), 4)).tolist(),
                counts=[0]*len(ACTIONS), seeds=[])


def update(policy, trials):
    gram = np.array(policy["gram"])
    returns = np.array(policy["returns"])
    counts = np.array(policy["counts"])
    seen = set(policy["seeds"])
    if not trials or any(r["environment"]["domain"] != "train" or r["seed"] in seen for r in trials):
        raise ValueError("Expected fresh training rollouts only")
    for row in trials:
        if "calibration_error" in row:
            continue
        decision = row["adaptation"]
        action = decision["action"]
        x = np.array(decision["state"])
        reward = float(row["success"]) + .1*row["attached"] - .35*bool(row["rejected_actions"])
        reward -= .25*(not row["target_identified"])
        gram[action] += np.outer(x, x)
        returns[action] += (reward - .8)*x
        counts[action] += 1
    if counts.sum() == sum(policy["counts"]):
        raise ValueError("No calibrated training trials")
    weights = [np.linalg.solve(g, b).tolist() for g, b in zip(gram, returns)]
    return dict(weights=weights, epsilon=max(.25, policy["epsilon"]*.65), rounds=policy["rounds"]+1,
                gram=gram.tolist(), returns=returns.tolist(), counts=counts.tolist(),
                seeds=sorted(seen | {row["seed"] for row in trials}))

