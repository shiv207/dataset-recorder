"""One-step Gaussian policy gradient on completed simulation pickups."""
import json
from pathlib import Path
import sys
import numpy as np

SIGMA_MM = np.array([3., 3., 1.5])


def features(goal):
    x, y, z = goal
    return np.array([1., (x - .23)/.05, y/.11, (z+.094)/.012]).clip(-1, 1)


def propose(goal, seed, explore, policy):
    state = features(goal)
    if explore:
        noise = np.random.default_rng([seed, 8733]).normal(size=3)
        delta = noise * SIGMA_MM
    else:
        noise = np.zeros(3)
        delta = np.asarray(policy["weights_mm"]) @ state
    delta = np.clip(delta, -2*SIGMA_MM, 2*SIGMA_MM)
    return (np.asarray(goal) + delta/1000).tolist(), dict(
        state=state.tolist(), noise=noise.tolist(), correction_mm=delta.tolist(), exploration=explore)


def fit(rows):
    if len(rows) < 2 or not all(row["residual"]["exploration"] for row in rows):
        raise ValueError("Expected independent exploratory trials")
    def reward(row):
        distance = row["min_suction_xy_error_m"]
        penalty = .5 if distance is None else .25 * min(distance / .01, 2.)
        return float(row["success"]) + .2 * float(row["attached"]) - penalty - .25 * bool(row["rejected_actions"])

    rewards = np.array([reward(row) for row in rows])
    state = np.array([r["residual"]["state"] for r in rows])
    noise = np.array([r["residual"]["noise"] for r in rows])
    advantages = (rewards - rewards.mean()) * len(rows)/(len(rows)-1)
    gradient = (noise * advantages[:, None]).T @ state / len(rows)
    # Conservative update in standardized action units, with a 1.5 mm trust region.
    weights = SIGMA_MM[:, None] * gradient * 2
    weights /= np.maximum(1., np.abs(weights).sum(axis=1, keepdims=True)/1.5)
    return dict(weights_mm=weights.tolist(), mean_reward=float(rewards.mean()),
                seeds=[row["seed"] for row in rows])


if __name__ == "__main__":
    source, output = map(Path, sys.argv[1:])
    result = fit(json.loads(source.read_bytes())["rollouts"])
    output.write_text(json.dumps(result, indent=2), encoding="utf-8")
