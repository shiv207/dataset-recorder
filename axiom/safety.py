"""Independent proposal checks using measured, explicitly supplied hardware limits."""

from dataclasses import dataclass
import math

from .kinematics import FRONT, REAR, ik, wrap


@dataclass(frozen=True)
class Box:
    lower: tuple[float, float, float]
    upper: tuple[float, float, float]

    def contains(self, xyz, margin=0.):
        return all(lo - margin <= x <= hi + margin for x, lo, hi in zip(xyz, self.lower, self.upper))

    def intersects_segment(self, start, end, margin):
        first, last = 0., 1.
        for a, b, lo, hi in zip(start, end, self.lower, self.upper):
            drift = b - a
            if abs(drift) < 1e-12:
                if not lo - margin <= a <= hi + margin:
                    return False
                continue
            t0, t1 = sorted(((lo-margin-a)/drift, (hi+margin-a)/drift))
            first, last = max(first, t0), min(last, t1)
            if first > last:
                return False
        return True


@dataclass(frozen=True)
class Limits:
    workspace: Box
    table_z: float
    cup_drop: float
    table_clearance: float
    contact_clearance: float
    speed_m_s: float
    acceleration_m_s2: float
    yaw_speed_rad_s: float
    yaw_acceleration_rad_s2: float
    max_feedback_age_s: float
    link_margin_m: float
    grasp_probability: float
    keepouts: tuple[Box, ...]

    @classmethod
    def from_dict(cls, settings):
        def box(values):
            lower, upper = tuple(values["lower"]), tuple(values["upper"])
            if (len(lower) != 3 or len(upper) != 3 or not all(map(math.isfinite, (*lower, *upper)))
                    or not all(a < b for a, b in zip(lower, upper))):
                raise ValueError("Invalid calibrated workspace or keep-out bounds")
            return Box(lower, upper)

        cfg = dict(settings)
        cfg["workspace"] = box(cfg["workspace"])
        cfg["keepouts"] = tuple(box(values) for values in cfg["keepouts"])
        bounds = cls(**cfg)
        fields = (bounds.cup_drop, bounds.table_clearance, bounds.speed_m_s, bounds.acceleration_m_s2,
                  bounds.yaw_speed_rad_s, bounds.yaw_acceleration_rad_s2, bounds.max_feedback_age_s,
                  bounds.link_margin_m)
        if (not all(math.isfinite(x) and x > 0 for x in fields) or not math.isfinite(bounds.table_z)
                or not 0 <= bounds.contact_clearance <= bounds.table_clearance
                or not 0 < bounds.grasp_probability < 1):
            raise ValueError("Invalid motion, feedback or tool limits")
        return bounds


@dataclass(frozen=True)
class Interlocks:
    operator_armed: bool
    visitors_clear: bool
    emergency_stopped: bool
    feedback_age_s: float


def validate(limits, interlocks, pose, joints, delta, previous_velocity, duration_s, *,
             suction_now, suction_next, feasibility):
    """Return an approved Cartesian target and next command velocity or raise ValueError."""
    if (not interlocks.operator_armed or not interlocks.visitors_clear or interlocks.emergency_stopped
            or not 0 <= interlocks.feedback_age_s <= limits.max_feedback_age_s):
        raise ValueError("Interlock or feedback watchdog rejected the proposal")
    if (joints is None or not math.isfinite(duration_s) or duration_s <= 0
            or not all(map(math.isfinite, (*pose, *joints, *delta, *previous_velocity, feasibility)))):
        raise ValueError("Invalid or incomplete motion state")
    if suction_next and not suction_now and feasibility < limits.grasp_probability:
        raise ValueError("Suction probability below the calibrated threshold")
    velocity = tuple(step/duration_s for step in delta)
    if (math.hypot(*velocity[:3]) > limits.speed_m_s
            or abs(velocity[3]) > limits.yaw_speed_rad_s):
        raise ValueError("Velocity limit")
    if (math.dist(velocity[:3], previous_velocity[:3]) / duration_s > limits.acceleration_m_s2
            or abs(velocity[3]-previous_velocity[3]) / duration_s > limits.yaw_acceleration_rad_s2):
        raise ValueError("Acceleration limit")
    target = tuple(a+b for a, b in zip(pose[:3], delta[:3])) + (wrap(pose[3]+delta[3]),)
    clearance = limits.contact_clearance if suction_next else limits.table_clearance
    floor = limits.table_z + limits.cup_drop + clearance
    points = max(2, math.ceil(math.hypot(*delta[:3]) / .002), math.ceil(abs(delta[3]) / .02))
    q = joints
    for index in range(points + 1):
        ratio = index / points
        point = tuple(a + ratio*b for a, b in zip(pose[:3], delta[:3])) + (wrap(pose[3] + ratio*delta[3]),)
        if not limits.workspace.contains(point[:3]) or point[2] < floor:
            raise ValueError("Workspace boundary or table clearance")
        q = ik(point, reference=q)
        base, rear, front, _ = q
        shoulder = (0., 0., 0.)
        elbow = (math.cos(base)*REAR*math.sin(rear), math.sin(base)*REAR*math.sin(rear), REAR*math.cos(rear))
        wrist = (elbow[0]+math.cos(base)*FRONT*math.cos(front),
                 elbow[1]+math.sin(base)*FRONT*math.cos(front), elbow[2]-FRONT*math.sin(front))
        tip = point[0], point[1], point[2]-limits.cup_drop
        links = (shoulder, elbow, wrist, point[:3], tip)
        if any(obstacle.intersects_segment(a, b, limits.link_margin_m)
               for obstacle in limits.keepouts for a, b in zip(links, links[1:])):
            raise ValueError("Calibrated keep-out collision")
    return target, velocity
