"""Build and import AXIOM's primitive Dobot digital twin using Isaac Sim 6.1."""

import argparse
from pathlib import Path

from .dobot_asset import write_urdf
from .isaac import CACHE, launch

ASSET_DIR = CACHE / "assets" / "dobot"
DRIVEN = ("j1", "j2", "j3_relative", "j4")


def convert(output, meshes=False):
    from isaacsim.asset.importer.urdf.impl import URDFImporter, URDFImporterConfig
    from pxr import Usd, UsdPhysics

    path = output / "dobot_magician.urdf"
    write_urdf(path)
    if meshes:
        from .mesh_twin import install_visuals
        install_visuals(path)
    config = URDFImporterConfig()
    config.urdf_path = str(path)
    config.usd_path = str(output)
    config.fix_base = True
    config.allow_self_collision = False
    config.merge_fixed_joints = False
    config.run_asset_transformer = False
    config.run_multi_physics_conversion = False
    config.joint_target_type = "position"
    config.joint_drive_type = "force"
    config.override_joint_stiffness = 90.0
    config.override_joint_damping = 4.0
    result = URDFImporter(config).import_urdf()
    if not result:
        raise RuntimeError(f"Isaac Sim URDF conversion failed for {path}")
    stage = Usd.Stage.Open(str(result))
    joints = {p.GetName(): p for p in stage.Traverse() if p.IsA(UsdPhysics.RevoluteJoint)}
    if set(joints) != set(DRIVEN) | {"level_front", "level_rear"}:
        raise RuntimeError(f"Unexpected revolute joints: {list(joints)}")
    for name in ("level_front", "level_rear"):
        prim = joints[name]
        if not prim.HasAPI("NewtonMimicAPI"):
            raise RuntimeError(f"Importer lost the constraint on {name}")
        if prim.HasAPI(UsdPhysics.DriveAPI, "angular"):
            prim.RemoveAPI(UsdPhysics.DriveAPI, "angular")
    stage.GetRootLayer().Save()
    print(f"AXIOM USD {result}", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=ASSET_DIR)
    parser.add_argument("--meshes", action="store_true")
    args, _ = parser.parse_known_args()
    app = launch()
    try:
        convert(args.output.resolve(), args.meshes)
    except BaseException:
        import traceback
        traceback.print_exc()
        app.close(exit_code=1)
        raise
    app.close()


if __name__ == "__main__":
    main()
