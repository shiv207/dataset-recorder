"""Seeded Isaac rendering and manipulation conditions for transfer experiments."""
from dataclasses import replace
import numpy as np

PALETTES = {
    "train": [(0.08,.12,.17), (.55,.35,.19), (.44,.45,.39), (.16,.22,.18)],
    "validation": [(.15,.09,.08), (.55,.48,.35), (.14,.18,.25)],
    "test": [(.045,.065,.08), (.62,.52,.44), (.17,.26,.31), (.28,.16,.19)],
    "workshop": [(.13,.14,.16), (.37,.23,.14), (.44,.49,.51)],
    "dim": [(.10,.14,.19),(.30,.28,.24),(.48,.38,.29),(.22,.27,.24)]
}


def difficult_lighting(rows):
    """Collect one lighting example per failed training layout."""
    failures = {}
    for row in rows:
        env = row.get("environment") or {}
        if env.get("domain") != "train":
            raise ValueError("Lighting replay accepts training scenes only")
        if not row["success"]:
            failures[row["seed"]] = {k: env[k] for k in
                                    ("ambient", "key", "rotation", "tint", "exposure", "noise")}
    return failures


def sample(spec, seed, domain, replay=None):
    rng = np.random.default_rng([seed, 329])
    test = domain == "test"
    palette = PALETTES[domain]
    index = seed % len(palette)
    def vary(block):
        return replace(block, mass=float(rng.uniform(.025,.075)), friction=float(rng.uniform(.36,.95)),
                       efficiency=float(rng.uniform(.34,.8)))
    spec = vary(spec)
    spec = replace(spec, distractors=tuple(vary(b) for b in spec.distractors),
                   light=float(rng.uniform(430, 1650)), camera_dx=float(rng.uniform(-.012,.012)),
                   camera_dy=float(rng.uniform(-.012,.012)), camera_yaw=float(rng.uniform(-.085,.085)))
    settings = dict(domain=domain, palette=index, table=palette[index],
                    key=float(rng.uniform(200,1450)), rotation=rng.uniform([-60,-40,-180],[60,40,180]).tolist(),
                    tint=rng.uniform(.8,1,3).tolist(), exposure=float(rng.uniform(.72,1.18)),
                    noise=float(rng.uniform(1,6 if test else 4)),
                    saturation=float(rng.uniform(.72,1.12)), angle=90 if test else int(rng.choice([0,45])),
                    spacing=.032 if test else .043, camera=[spec.camera_dx,spec.camera_dy,spec.camera_yaw],
                    ambient=spec.light)
    if domain == "workshop":
        settings.update(angle=15, spacing=.025, noise=float(rng.uniform(3,7)))
    if domain == "dim":
        settings.update(angle=-35, spacing=.029, exposure=float(rng.uniform(.55,.84)),
                        noise=float(rng.uniform(3,7)))
    if replay:
        if domain != "train" or seed in replay:
            raise ValueError("Replay requires fresh training seeds")
        if seed % 3 == 0:
            source = sorted(replay)[int(rng.integers(len(replay)))]
            settings.update(replay[source], lighting_source_seed=source)
            spec = replace(spec, light=settings["ambient"])
    return spec, settings


def camera_effects(rgb, settings, seed):
    rng = np.random.default_rng([seed, 71])
    image = rgb.astype(np.float32)*settings["exposure"]
    image += rng.normal(0, settings["noise"], rgb.shape)
    return np.clip(image, 0, 255).astype(np.uint8)


def saturated(image):
    return float((image.max(axis=2) >= 252).mean()) > .05

