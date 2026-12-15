"""Generate a mesh-free Dobot Magician URDF from dimensions and telemetry."""

from pathlib import Path
from xml.etree import ElementTree as ET

from .kinematics import CUP_DROP, CUP_RADIUS, FLANGE, FRONT, JOINT_LIMITS, REAR


def write_urdf(path: Path):
    robot = ET.Element("robot", name="DobotMagician")

    def link(name, mass, origin, shape=None, size=None, color="0.55 0.6 0.68 1"):
        node = ET.SubElement(robot, "link", name=name)
        inertia = ET.SubElement(node, "inertial")
        ET.SubElement(inertia, "origin", xyz=origin)
        ET.SubElement(inertia, "mass", value=str(mass))
        if shape == "box":
            x, y, z = map(float, size["size"].split())
            moments = (mass * (y*y + z*z)/12, mass * (x*x + z*z)/12, mass * (x*x + y*y)/12)
        elif shape == "cylinder":
            r, h = float(size["radius"]), float(size["length"])
            moments = (mass * (3*r*r + h*h)/12,) * 2 + (mass*r*r/2,)
        else:
            moments = (2e-6,) * 3
        ET.SubElement(inertia, "inertia", ixx=str(moments[0]), iyy=str(moments[1]),
                      izz=str(moments[2]), ixy="0", ixz="0", iyz="0")
        if shape is None:
            return
        for kind in ("visual", "collision"):
            geometry = ET.SubElement(node, kind)
            ET.SubElement(geometry, "origin", xyz=origin)
            ET.SubElement(ET.SubElement(geometry, "geometry"), shape, **size)
            if kind == "visual":
                material = ET.SubElement(geometry, "material", name=name + "_material")
                ET.SubElement(material, "color", rgba=color)

    def joint(name, parent, child, xyz, axis, bounds, mimic=None):
        node = ET.SubElement(robot, "joint", name=name, type="revolute")
        ET.SubElement(node, "parent", link=parent)
        ET.SubElement(node, "child", link=child)
        ET.SubElement(node, "origin", xyz=xyz)
        ET.SubElement(node, "axis", xyz=axis)
        ET.SubElement(node, "limit", effort="20", velocity="4",
                      lower=str(bounds[0]), upper=str(bounds[1]))
        if mimic:
            ET.SubElement(node, "mimic", joint=mimic, multiplier="-1", offset="0")

    link("base", 2.35, "0 0 -0.080", "box", {"size": "0.158 0.158 0.100"})
    link("turret", .25, "0 0 -0.01", "cylinder", {"radius": "0.036", "length": "0.05"})
    link("rear", .32, f"0 0 {REAR / 2}", "box", {"size": f"0.027 0.039 {REAR}"})
    link("forearm", .30, f"{FRONT / 2} 0 0", "box", {"size": f"{FRONT} 0.039 0.025"})
    link("compensator", .015, "0 0 0")
    link("wrist", .10, f"{FLANGE / 2} 0 0", "box", {"size": f"{FLANGE} 0.036 0.026"})
    link("cup", .060, f"0 0 {-CUP_DROP / 2}", "cylinder",
         {"radius": str(CUP_RADIUS), "length": str(CUP_DROP)}, "0.18 0.18 0.19 1")
    joint("j1", "base", "turret", "0 0 0", "0 0 1", JOINT_LIMITS[0])
    joint("j2", "turret", "rear", "0 0 0", "0 1 0", JOINT_LIMITS[1])
    j2, j3 = JOINT_LIMITS[1:3]
    relative = (j3[0] - j2[1], j3[1] - j2[0])
    joint("j3_relative", "rear", "forearm", f"0 0 {REAR}", "0 1 0", relative)
    joint("level_front", "forearm", "compensator", f"{FRONT} 0 0", "0 1 0",
          (-relative[1], -relative[0]), "j3_relative")
    joint("level_rear", "compensator", "wrist", "0 0 0", "0 1 0", (-j2[1], -j2[0]), "j2")
    joint("j4", "wrist", "cup", f"{FLANGE} 0 0", "0 0 1", JOINT_LIMITS[3])
    path.parent.mkdir(parents=True, exist_ok=True)
    ET.indent(robot)
    ET.ElementTree(robot).write(path, encoding="utf-8", xml_declaration=True)
