"""Magician flange kinematics in the JESTER pose frame, in metres and radians."""

import math

REAR = 0.135
FRONT = 0.147
FLANGE = 0.070
CUP_DROP = 0.060
CUP_RADIUS = 0.010
JOINT_LIMITS = tuple(
    tuple(map(math.radians, limits))
    for limits in ((-88, 88), (2, 83), (-8, 88), (-88, 88))
)


def wrap(angle):
    return (angle + math.pi) % math.tau - math.pi


def fk(q):
    base, rear, front, tool = q
    radius = FLANGE + REAR * math.sin(rear) + FRONT * math.cos(front)
    return (
        radius * math.cos(base),
        radius * math.sin(base),
        REAR * math.cos(rear) - FRONT * math.sin(front),
        wrap(base + tool),
    )


def ik(pose, reference=None):
    """Return a limit-valid solution, or raise ValueError for an unreachable pose."""
    x, y, z, yaw = pose
    if not all(map(math.isfinite, pose)) or math.hypot(x, y) < 1e-8:
        raise ValueError(f"Invalid or singular flange pose {pose}")
    base = math.atan2(y, x)
    radius = math.hypot(x, y) - FLANGE
    cosine = (radius**2 + z**2 - REAR**2 - FRONT**2) / (2 * REAR * FRONT)
    if abs(cosine) >= 1 - 1e-9:
        raise ValueError(f"Unreachable or singular flange pose {pose}")
    bend = math.acos(cosine)
    candidates = []
    for relative in (-bend, bend):
        theta = math.atan2(z, radius) - math.atan2(
            FRONT * math.sin(relative), REAR + FRONT * cosine
        )
        q = (base, wrap(math.pi / 2 - theta), wrap(-theta - relative), wrap(yaw - base))
        if all(lo - 1e-9 <= angle <= hi + 1e-9 for angle, (lo, hi) in zip(q, JOINT_LIMITS)):
            candidates.append(q)
    if not candidates:
        raise ValueError(f"Joint limits exclude flange pose {pose}")
    if reference is None:
        return candidates[0]
    return min(candidates, key=lambda q: sum(wrap(a - b) ** 2 for a, b in zip(q, reference)))


def sim_joints(q):
    """Convert hardware angles to the four driven serial articulation coordinates."""
    base, rear, front, tool = q
    return base, rear, front - rear, tool


def hardware_joints(q):
    base, rear, relative, tool = q
    return base, rear, rear + relative, tool
