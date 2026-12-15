"""Build a local Magician mesh layer over the tested Isaac articulation."""
from xml.etree import ElementTree as ET
import numpy as np
from .isaac import CACHE

SOURCE = CACHE / "source/dobot_magician_urdf/model/meshes/dae"
LINKS = dict(base="Base", turret="Link1", rear="Link2", forearm="Link3",
             wrist="Link4", cup="SuctionCup")


def parts(name):
    root = ET.parse(SOURCE / f"magician{name}.dae").getroot()
    for element in root.iter():
        element.tag = element.tag.split("}")[-1]
    meshes = {g.get("id"): g.find("mesh") for g in root.findall(".//geometry")}
    def walk(node, parent):
        matrix = parent @ np.fromstring(node.findtext("matrix"), sep=" ").reshape(4, 4)
        for instance in node.findall("instance_geometry"):
            mesh = meshes[instance.get("url")[1:]]
            source = mesh.find("vertices/input").get("source")[1:]
            xyz = np.fromstring(mesh.findtext(f"source[@id='{source}']/float_array"), sep=" ").reshape(-1, 3)
            points = xyz @ matrix[:3, :3].T + matrix[:3, 3]
            for group in mesh.findall("triangles"):
                stride = max(int(i.get("offset")) for i in group.findall("input")) + 1
                indices = np.fromstring(group.findtext("p"), sep=" ", dtype=np.int32)
                faces = indices.reshape(-1, stride)[:, int(group.find("input[@semantic='VERTEX']").get("offset"))]
                yield points, faces, group.get("material", "")
        for child in node.findall("node"):
            yield from walk(child, matrix)
    for node in root.findall(".//visual_scene/node"):
        yield from walk(node, np.eye(4))


def install_visuals(path):
    from .kinematics import REAR, FRONT, FLANGE, CUP_DROP
    robot = ET.parse(path)
    rear_angle, front_angle = np.deg2rad([20, 27])
    elbow = REAR * np.array([np.sin(rear_angle), 0, np.cos(rear_angle)])
    wrist = elbow + FRONT * np.array([np.cos(front_angle), 0, -np.sin(front_angle)])
    origins = dict(forearm=elbow, wrist=wrist, cup=np.array([.23673, -.000097, -.005477]))
    for link, name in LINKS.items():
        node = robot.find(f"link[@name='{link}']")
        node.remove(node.find("visual"))
        angle = dict(rear=rear_angle, forearm=front_angle).get(link, 0)
        c, s = np.cos(angle), np.sin(angle)
        rotation = np.array([[c,0,s],[0,1,0],[-s,0,c]])
        for i, (points, faces, material) in enumerate(parts(name)):
            xyz = (points - origins.get(link, 0)) @ rotation
            if link == "cup":
                xyz[:,2] -= CUP_DROP
            if link == "wrist":
                xyz[:,0] *= FLANGE / .060
            filename = f"{link}_{i}.obj"
            with (path.parent / filename).open("w") as stream:
                np.savetxt(stream, xyz, fmt="v %.8f %.8f %.8f")
                np.savetxt(stream, faces.reshape(-1,3)+1, fmt="f %d %d %d")
            visual = ET.SubElement(node, "visual")
            ET.SubElement(ET.SubElement(visual, "geometry"), "mesh", filename=filename)
            shade = "0.75" if material.startswith("White") else "0.055"
            mat = ET.SubElement(visual, "material", name=f"{link}_{i}")
            ET.SubElement(mat, "color", rgba=f"{shade} {shade} {shade} 1")
        if node.find("visual") is None:
            raise ValueError(link)
    robot.write(path, encoding="utf-8", xml_declaration=True)

