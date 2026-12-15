"""One CPU PhysX tabletop with a driven Dobot and a native RTX overhead camera."""

from dataclasses import dataclass
import math

import numpy as np
import omni.timeline
import omni.usd
from isaacsim.core.experimental.prims import Articulation, RigidPrim
from isaacsim.core.simulation_manager import SimulationManager
from isaacsim.robot.surface_gripper import GripperView
from pxr import Gf, PhysxSchema, Sdf, UsdGeom, UsdLux, UsdPhysics, UsdShade
import usd.schema.isaac.robot_schema as schema

from .import_dobot import DRIVEN
from .kinematics import CUP_DROP, CUP_RADIUS, fk, hardware_joints, ik, sim_joints, wrap
from .workspace import CAMERA_X, CAMERA_Z, DROP_REGIONS, DROP_REGION_WIDTH, TABLE_Z

HOME = (0.217, -0.145, 0.055, 0.0)
COLORS = {"red": (.81, .045, .045), "blue": (.045, .18, .83), "green": (.045, .68, .13),
          "yellow": (.86, .71, .048)}
BLOCK = "/World/Block"
PRESSURE_PA = 35_000
CONTACT_GAP = 0.008


class NoFreeLayout(ValueError):
    """The sampled objects do not fit with the required separation."""


@dataclass(frozen=True)
class BlockSpec:
    x: float
    y: float
    yaw: float
    size: float
    mass: float
    color: str
    friction: float
    efficiency: float

    @property
    def holding_force(self):
        return self.efficiency * PRESSURE_PA * math.pi * CUP_RADIUS**2


@dataclass(frozen=True)
class SceneSpec(BlockSpec):
    light: float
    table_tone: float
    camera_dx: float
    camera_dy: float
    camera_yaw: float
    distractors: tuple[BlockSpec, ...] = ()
    relation: str | None = None

    def retarget(self, index):
        blocks = [BlockSpec(**{k: getattr(self, k) for k in BlockSpec.__annotations__}),
                  *self.distractors]
        target = blocks.pop(index)
        return SceneSpec(**vars(target), light=self.light, table_tone=self.table_tone,
                         camera_dx=self.camera_dx, camera_dy=self.camera_dy, camera_yaw=self.camera_yaw,
                         distractors=tuple(blocks))

    @classmethod
    def sample(cls, seed, count=1, relation=None):
        rng = np.random.default_rng(seed)
        target = BlockSpec(rng.uniform(.197, .272), rng.uniform(-.095, .095), rng.uniform(-math.pi, math.pi),
                           rng.uniform(.030, .046), rng.uniform(.022, .055), str(rng.choice(list(COLORS))),
                           rng.uniform(.45, .9), rng.uniform(.32, .75))
        camera_and_light = (rng.uniform(850, 1300), rng.uniform(.18, .30), rng.uniform(-.006, .006),
                            rng.uniform(-.006, .006), rng.uniform(-.035, .035))
        objects = [target]
        available = [color for color in COLORS if color != target.color]
        for color in rng.permutation(available)[:count-1]:
            for _ in range(160):
                candidate = BlockSpec(rng.uniform(.197, .272), rng.uniform(-.095, .095),
                                      rng.uniform(-math.pi, math.pi), rng.uniform(.030, .042),
                                      rng.uniform(.022, .055), str(color), rng.uniform(.45, .9), rng.uniform(.32, .75))
                if all(math.hypot(candidate.x-other.x, candidate.y-other.y) >= (candidate.size+other.size)/math.sqrt(2) + .007
                       for other in objects):
                    objects.append(candidate)
                    break
            else:
                raise NoFreeLayout(f"Scene seed {seed} cannot fit {count} separated blocks")
        if relation is not None:
            selectors = {"leftmost": lambda b: -b.y, "rightmost": lambda b: b.y,
                         "closest": lambda b: math.hypot(b.x, b.y), "farthest": lambda b: -math.hypot(b.x, b.y)}
            target = min(objects, key=selectors[relation])
            objects.remove(target)
        else:
            objects.pop(0)
        return cls(target.x, target.y, target.yaw, target.size, target.mass, target.color,
                   target.friction, target.efficiency, *camera_and_light, tuple(objects), relation)


def box(stage, path, center, size, color):
    cube = UsdGeom.Cube.Define(stage, path)
    cube.CreateSizeAttr(1.0)
    cube.AddTranslateOp().Set(Gf.Vec3d(*center))
    cube.AddOrientOp()
    cube.AddScaleOp().Set(Gf.Vec3d(*size))
    cube.CreateDisplayColorAttr([Gf.Vec3f(*color)])
    UsdPhysics.CollisionAPI.Apply(cube.GetPrim())
    collision = PhysxSchema.PhysxCollisionAPI.Apply(cube.GetPrim())
    collision.CreateContactOffsetAttr(.001)
    collision.CreateRestOffsetAttr(0.0)
    return cube


def yaw_quat(yaw):
    return Gf.Quatf(math.cos(yaw / 2), 0, 0, math.sin(yaw / 2))


def author_gripper(stage, cup_path):
    gripper_path = cup_path.AppendChild("Vacuum")
    attachment = gripper_path.AppendChild("Attachment")
    joint = UsdPhysics.Joint.Define(stage, attachment)
    joint.CreateBody0Rel().SetTargets([cup_path])
    joint.CreateExcludeFromArticulationAttr(True)
    joint.CreateLocalPos0Attr(Gf.Vec3f(0, 0, -(CUP_DROP - .001)))
    joint.CreateLocalRot0Attr(Gf.Quatf(0, 1, 0, 0))
    for axis in ("transX", "transY", "transZ", "rotX", "rotY", "rotZ"):
        limit = UsdPhysics.LimitAPI.Apply(joint.GetPrim(), axis)
        limit.CreateLowAttr(1.0)
        limit.CreateHighAttr(-1.0)
    schema.ApplyAttachmentPointAPI(joint.GetPrim())
    for attribute, value in ((schema.Attributes.FORWARD_AXIS, "Z"),
                             (schema.Attributes.CLEARANCE_OFFSET, .002)):
        joint.GetPrim().CreateAttribute(attribute.name, attribute.type).Set(value)
    gripper = schema.CreateSurfaceGripper(stage, gripper_path.pathString)
    gripper.GetRelationship(schema.Relations.ATTACHMENT_POINTS.name).SetTargets([attachment])
    gripper.GetAttribute(schema.Attributes.MAX_GRIP_DISTANCE.name).Set(CONTACT_GAP)
    gripper.GetAttribute(schema.Attributes.RETRY_INTERVAL.name).Set(.12)
    return gripper_path.pathString


class Tabletop:
    def __init__(self, app, asset, resolution, physics_hz=120, fps=10, camera=True,
                 camera_markers=False, placement_regions=False, object_count=1):
        if physics_hz <= 0 or fps <= 0 or physics_hz % fps:
            raise ValueError("Physics rate must be a positive multiple of recording rate")
        self.app, self.fps, self.substeps = app, fps, physics_hz // fps
        self.release_steps = min(self.substeps, round(.05 * physics_hz))
        self.timeline = omni.timeline.get_timeline_interface()
        stage = omni.usd.get_context().get_stage()
        UsdGeom.SetStageMetersPerUnit(stage, 1.0)
        UsdGeom.SetStageUpAxis(stage, UsdGeom.Tokens.z)
        UsdPhysics.Scene.Define(stage, "/World/PhysicsScene")
        SimulationManager.setup_simulation(dt=1/physics_hz, device="cpu")
        SimulationManager.enable_gpu_dynamics(False)
        self.table = box(stage, "/World/Table", (.14, 0, TABLE_Z - .025), (.55, .52, .05), (.24,)*3)
        if placement_regions:
            half = DROP_REGION_WIDTH / 2
            for name, (x, y) in DROP_REGIONS.items():
                for index, (dx, dy, w, h) in enumerate(((half, 0, .002, DROP_REGION_WIDTH),
                                                        (-half, 0, .002, DROP_REGION_WIDTH),
                                                        (0, half, DROP_REGION_WIDTH, .002),
                                                        (0, -half, DROP_REGION_WIDTH, .002))):
                    edge = UsdGeom.Cube.Define(stage, f"/World/Region_{name}_{index}")
                    edge.CreateSizeAttr(1.0)
                    edge.AddTranslateOp().Set(Gf.Vec3d(x+dx, y+dy, TABLE_Z+.0005))
                    edge.AddScaleOp().Set(Gf.Vec3d(w, h, .001))
                    edge.CreateDisplayColorAttr([Gf.Vec3f(.84, .84, .84)])
        if camera_markers:
            from .calibration import MARKERS, MARKER_COLORS

            for index, ((x, y), color) in enumerate(zip(MARKERS, MARKER_COLORS)):
                mark = UsdGeom.Cube.Define(stage, f"/World/CalibrationMark{index}")
                mark.CreateSizeAttr(1.0)
                mark.AddTranslateOp().Set(Gf.Vec3d(x, y, TABLE_Z + .0005))
                mark.AddScaleOp().Set(Gf.Vec3d(.016, .016, .001))
                mark.CreateDisplayColorAttr([Gf.Vec3f(*color)])
        self.objects = []
        for index in range(object_count):
            path = BLOCK if index == 0 else f"{BLOCK}{index}"
            cube = box(stage, path, (.22, index * .058, TABLE_Z + .02), (.04,)*3, COLORS["red"])
            UsdPhysics.RigidBodyAPI.Apply(cube.GetPrim())
            mass = UsdPhysics.MassAPI.Apply(cube.GetPrim()).CreateMassAttr(.04)
            material = UsdShade.Material.Define(stage, f"/World/ContactMaterial{index}")
            physics = UsdPhysics.MaterialAPI.Apply(material.GetPrim())
            friction = physics.CreateStaticFrictionAttr(.6), physics.CreateDynamicFrictionAttr(.5)
            UsdShade.MaterialBindingAPI.Apply(cube.GetPrim()).Bind(material, materialPurpose="physics")
            self.objects.append((cube, mass, friction))
        # Keep the support surface independent of randomized block properties at every count.
        surface = UsdShade.Material.Define(stage, "/World/TableMaterial")
        physics = UsdPhysics.MaterialAPI.Apply(surface.GetPrim())
        physics.CreateStaticFrictionAttr(.6)
        physics.CreateDynamicFrictionAttr(.54)
        UsdShade.MaterialBindingAPI.Apply(self.table.GetPrim()).Bind(surface, materialPurpose="physics")

        robot = stage.DefinePrim("/World/Dobot", "Xform")
        robot.GetReferences().AddReference(asset.as_posix())
        cup_path = robot.GetPath().AppendPath("Geometry/base/turret/rear/forearm/compensator/wrist/cup")
        gripper_path = author_gripper(stage, cup_path)
        self.lamp = UsdLux.DomeLight.Define(stage, "/World/Ambient").CreateIntensityAttr(1000)
        sun = UsdLux.DistantLight.Define(stage, "/World/Key")
        self.sun_power = sun.CreateIntensityAttr(600)
        self.sun_color = sun.CreateColorAttr(Gf.Vec3f(1))
        sun.CreateAngleAttr(18)
        self.sun_rotation = UsdGeom.Xformable(sun).AddRotateXYZOp()
        self.sun_rotation.Set(Gf.Vec3f(25, -30, -15))
        self.environment = None
        self.stripes = []
        self.camera = None
        if camera:
            from isaacsim.core.rendering_manager import RenderingManager
            from isaacsim.sensors.experimental.rtx import CameraSensor, RtxCamera
            import omni.replicator.core as rep

            rep.orchestrator.set_capture_on_play(False)
            self.capture_frame = rep.orchestrator.step
            self.render_frame = RenderingManager.render
            self.cam = RtxCamera("/World/Overhead", tick_rate=0.0, translations=[CAMERA_X, 0, CAMERA_Z])
            # The wrapper multiplies focal length by ten when authoring the USD camera.
            self.cam.camera.set_focal_lengths(3.8)
            self.cam.camera.set_clipping_ranges(.015, 3.0)
            self.camera = CameraSensor(self.cam, resolution=(resolution, resolution), annotators=["rgb"])
        self.robot = Articulation(str(robot.GetPath()))
        self.cup_body = RigidPrim(cup_path.pathString, reset_xform_op_properties=False)
        self.block_bodies = [RigidPrim(str(cube.GetPath()), reset_xform_op_properties=False)
                             for cube, _, _ in self.objects]
        self.block_body = self.block_bodies[0]
        self.gripper = GripperView(gripper_path)
        self.gripper_prim = stage.GetPrimAtPath(gripper_path)
        self.commanded_suction = False
        self.close_requested = False
        self.spec = None

    def apply_environment(self, settings):
        self.sun_power.Set(settings["key"])
        self.sun_color.Set(Gf.Vec3f(*settings["tint"]))
        self.sun_rotation.Set(Gf.Vec3f(*settings["rotation"]))
        color = Gf.Vec3f(*settings["table"])
        self.table.GetDisplayColorAttr().Set([color])
        if not self.stripes:
            stage = omni.usd.get_context().get_stage()
            if settings["domain"] == "workshop":
                # Visual clutter beyond the sampled block and TCP region.
                for i, y in enumerate((-.078, 0., .078)):
                    tray = UsdGeom.Cube.Define(stage, f"/World/Tray{i}")
                    tray.CreateSizeAttr(1.)
                    tray.AddTranslateOp().Set(Gf.Vec3d(.388, y, TABLE_Z+.005))
                    tray.AddScaleOp().Set(Gf.Vec3d(.05, .072, .01))
                    tray.CreateDisplayColorAttr([Gf.Vec3f(.055,.065,.075)])
                    for j in range(3):
                        disk = UsdGeom.Cylinder.Define(stage, f"/World/Tray{i}Part{j}")
                        disk.CreateHeightAttr(.009)
                        disk.CreateRadiusAttr(.009)
                        disk.AddTranslateOp().Set(Gf.Vec3d(.381, y+.021*(j-1), TABLE_Z+.0145))
                        disk.CreateDisplayColorAttr([Gf.Vec3f(.57,.43,.22)])
            for i in range(11):
                stripe = UsdGeom.Cube.Define(stage, f"/World/Inlay{i}")
                stripe.CreateSizeAttr(1.)
                self.stripes.append((stripe.AddTranslateOp(), stripe.AddRotateZOp(), stripe.AddScaleOp(),
                                     stripe.CreateDisplayColorAttr()))
        angle = math.radians(settings["angle"])
        for i, (position, rotation, scale, shade) in enumerate(self.stripes):
            offset = (i-5)*settings["spacing"]
            position.Set(Gf.Vec3d(.23-offset*math.sin(angle), offset*math.cos(angle), TABLE_Z+.0001))
            rotation.Set(float(settings["angle"]))
            scale.Set(Gf.Vec3d(.44,.004 if i%2 else .009,.0001))
            shade.Set([color * .67])

    def reset(self, spec, home=HOME):
        self.timeline.stop()
        self.app.update()
        self.spec = spec
        if len(self.objects) != 1 + len(spec.distractors):
            raise ValueError("Scene object count does not match the tabletop")
        for block, (cube, mass, friction) in zip((spec, *spec.distractors), self.objects):
            ops = cube.GetOrderedXformOps()
            ops[0].Set(Gf.Vec3d(block.x, block.y, TABLE_Z + block.size / 2 + .0001))
            ops[1].Set(yaw_quat(block.yaw))
            ops[2].Set(Gf.Vec3d(*((block.size,)*3)))
            cube.GetDisplayColorAttr().Set([Gf.Vec3f(*COLORS[block.color])])
            mass.Set(block.mass)
            friction[0].Set(block.friction)
            friction[1].Set(.9*block.friction)
        self.table.GetDisplayColorAttr().Set([Gf.Vec3f(*((spec.table_tone,)*3))])
        self.lamp.Set(spec.light)
        if self.environment:
            self.apply_environment(self.environment)
            for block, (cube, _, _) in zip((spec, *spec.distractors), self.objects):
                rgb = np.array(COLORS[block.color])
                rgb = np.clip(rgb.mean() + self.environment["saturation"]*(rgb-rgb.mean()), 0., 1.)
                cube.GetDisplayColorAttr().Set([Gf.Vec3f(*rgb.tolist())])
        self._force_limits(spec)
        if self.camera:
            angle = spec.camera_yaw / 2
            self.cam.set_world_poses(positions=[CAMERA_X + spec.camera_dx, spec.camera_dy, CAMERA_Z],
                                     orientations=[math.cos(angle), 0, 0, math.sin(angle)])
        self.timeline.play()
        self.app.update()
        names = self.robot.dof_names
        self.driven = [names.index(name) for name in DRIVEN]
        q = sim_joints(ik(home))
        # Set the initial state once at reset. Within an episode, only drives move the arm.
        initial = {**dict(zip(DRIVEN, q)), "level_front": -q[2], "level_rear": -q[1]}
        self.robot.set_dof_positions([initial[name] for name in names])
        self.robot.set_dof_velocities(0.0)
        self.robot.set_dof_position_targets(list(q), dof_indices=self.driven)
        self.gripper.apply_gripper_action([-1.0])
        self.commanded_suction = False
        self.close_requested = False
        SimulationManager.step(steps=24)

    def observation(self):
        q = hardware_joints(self.robot.get_dof_positions(dof_indices=self.driven).numpy()[0].tolist())
        position, orientation = self.cup_body.get_world_poses()
        w, x, y, z = orientation.numpy()[0].tolist()
        yaw = math.atan2(2 * (w*z + x*y), 1 - 2 * (y*y + z*z))
        return (*position.numpy()[0].tolist(), yaw), q

    def block_xyz(self):
        return self.block_body.get_world_poses()[0].numpy()[0]

    def attached(self):
        return BLOCK in self.gripper.get_gripped_objects()[0]

    def _force_limits(self, spec):
        for attr, force in ((schema.Attributes.COAXIAL_FORCE_LIMIT, spec.holding_force),
                            (schema.Attributes.SHEAR_FORCE_LIMIT, spec.holding_force * spec.friction)):
            self.gripper_prim.GetAttribute(attr.name).Set(force)

    def suction_contact(self, index=0):
        cup_position, cup_rot = self.cup_body.get_world_poses()
        block_position, block_rot = self.block_bodies[index].get_world_poses()
        qc = Gf.Quatd(*_gf_quat_args(cup_rot.numpy()[0]))
        qb = Gf.Quatd(*_gf_quat_args(block_rot.numpy()[0]))
        cup_down = qc.Transform(Gf.Vec3d(0, 0, -1))
        lip = Gf.Vec3d(*map(float, cup_position.numpy()[0])) + CUP_DROP * cup_down
        block_center = Gf.Vec3d(*map(float, block_position.numpy()[0]))
        local = qb.GetInverse().Transform(lip - block_center)
        block_up = qb.Transform(Gf.Vec3d(0, 0, 1))
        half = ((self.spec, *self.spec.distractors)[index]).size / 2
        return (max(abs(local[0]), abs(local[1])) + CUP_RADIUS <= half
                and -.0015 <= local[2] - half <= CONTACT_GAP
                and Gf.Dot(-cup_down, block_up) >= math.cos(math.radians(12)))

    def command(self, target, suction):
        self.robot.set_dof_position_targets(list(sim_joints(ik(target))), dof_indices=self.driven)
        remaining = self.substeps
        if not suction:
            if self.commanded_suction:
                SimulationManager.step(steps=self.release_steps)
                remaining -= self.release_steps
                self.gripper.apply_gripper_action([-1.0])
            self.close_requested = False
        elif not self.close_requested:
            for index, block in enumerate((self.spec, *self.spec.distractors)):
                if block.holding_force >= 1.6 * block.mass * (9.81 + 1.5) and self.suction_contact(index):
                    self._force_limits(block)
                    self.gripper.apply_gripper_action([1.0])
                    self.close_requested = True
                    break
        self.commanded_suction = suction
        SimulationManager.step(steps=remaining)

    def check_breakaway(self):
        """Apply a measured downward overload to a lifted block in a diagnostic trial."""
        for _ in range(18):
            self.block_body.apply_forces([0., 0., -40.])
            SimulationManager.step()
            if not self.attached():
                return True
        return False

    def rgb(self):
        summary = None
        self.capture_frame(rt_subframes=1, delta_time=0.0, pause_timeline=False)
        for _ in range(12):
            data, info = self.camera.get_data("rgb")
            if data is not None:
                rgb = data.numpy()[..., :3].copy()
                summary = (rgb.shape, int(rgb.min()), int(rgb.max()), info)
                if rgb.ndim == 3 and rgb.max() > rgb.min():
                    return rgb
            self.render_frame()
        raise RuntimeError(f"Isaac RTX camera returned no usable frame. Last payload: {summary}")

    def check_kinematics(self, targets):
        start, _ = self.observation()
        errors = []
        for target in targets:
            for amount in np.linspace(.1, 1, 10):
                self.command(tuple(a + amount*(b-a) for a, b in zip(start, target)), False)
            for _ in range(12):
                self.command(target, False)
            actual, q = self.observation()
            expected = fk(q)
            model_error = math.dist(actual[:3], expected[:3])
            target_error = math.dist(actual[:3], target[:3])
            print(f"FK {model_error*1000:.2f} mm, drive {target_error*1000:.2f} mm, "
                  f"yaw {math.degrees(abs(wrap(actual[3]-target[3]))):.2f} deg: {actual}", flush=True)
            errors.append((model_error, target_error))
            start = actual
        if max(max(entry) for entry in errors) > .005:
            raise RuntimeError("Digital twin exceeds 5 mm Cartesian tolerance")


def _gf_quat_args(wxyz):
    return float(wxyz[0]), Gf.Vec3d(*map(float, wxyz[1:]))
