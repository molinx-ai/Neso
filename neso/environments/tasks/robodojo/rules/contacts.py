"""PhysX contact reporting for the exact reset-bound objects and robot links.

No position targets, policy text, expert trajectory or historical score enters
this reader. Reporters leave contact stabilization and collision geometry alone.
"""

import numpy as np

from .utils import array


def install_contact_reporting(env):
    """Enable reports before actor initialization, including CPU scene reloads.

    CPU RoboDojo creates rigid objects during reload, after the first stage
    setup. Isaac Lab also disables CPU contact processing by default; its
    ContactSensor enables it, while the Core RigidContactView does not.
    """
    from isaacsim.core.utils.stage import get_current_stage
    from pxr import PhysxSchema, Usd, UsdPhysics

    def prepare(root):
        for prim in Usd.PrimRange(root):
            if prim.HasAPI(UsdPhysics.RigidBodyAPI):
                api = PhysxSchema.PhysxContactReportAPI.Apply(prim)
                api.CreateThresholdAttr().Set(0.)

    create_object = env.scene_manager.create_scene_object

    def create(*args, **kwargs):
        obj = create_object(*args, **kwargs)
        if obj is not None:
            prepare(get_current_stage().GetPrimAtPath(obj.prim_path))
        return obj

    setup_scene = env._post_setup_scene

    def setup(sim):
        setup_scene(sim)
        import carb

        carb.settings.get_settings().set_bool("/physics/disableContactProcessing", False)
        # Robot links are loaded before the initial simulation starts.
        prepare(get_current_stage().GetPseudoRoot())

    env.scene_manager.create_scene_object = create
    env._post_setup_scene = setup


class Contacts:
    def __init__(self, objects, robot_roots, destinations, *, env_idx=0, peer_support=False):
        import carb
        from isaacsim.core.api.sensors import RigidContactView
        from isaacsim.core.utils.stage import get_current_stage
        from pxr import PhysxSchema, Usd, UsdPhysics

        stage = get_current_stage()
        # Match Isaac Lab ContactSensor's reporting switch. This changes
        # reporting, not collision detection or solver stabilization.
        settings = carb.settings.get_settings()
        settings.set_bool("/physics/disableContactProcessing", False)
        if settings.get_as_bool("/physics/disableContactProcessing"):
            raise RuntimeError("Native CPU contact processing is disabled")
        self.robot_paths = {}
        for side, root in robot_roots.items():
            prim = stage.GetPrimAtPath(root)
            paths = [str(p.GetPath()) for p in Usd.PrimRange(prim)
                     if p.HasAPI(UsdPhysics.RigidBodyAPI)]
            if not paths:
                raise ValueError(f"Robot has no physics links: {root}")
            self.robot_paths[side] = paths
        def bodies(obj):
            root = stage.GetPrimAtPath(obj.prim_path)
            rigid = [str(p.GetPath()) for p in Usd.PrimRange(root) if p.HasAPI(UsdPhysics.RigidBodyAPI)]
            # Articulations contain multiple rigid links; static targets such
            # as mouse mats and drawer tops contain only collision shapes.
            paths = rigid or [str(p.GetPath()) for p in Usd.PrimRange(root) if p.HasAPI(UsdPhysics.CollisionAPI)]
            if not paths:
                raise ValueError(f"Destination has no native collision bodies: {obj.prim_path}")
            return tuple(paths)

        self.destination_paths = {label: bodies(obj) for label, obj in destinations.items()}
        self.object_paths = {label: bodies(obj) for label, obj in objects.items()} if peer_support else {}
        self.filters = list(dict.fromkeys(
            [p for paths in self.robot_paths.values() for p in paths]
            + [p for paths in self.destination_paths.values() for p in paths]
            + [p for paths in self.object_paths.values() for p in paths]
        ))
        for path in [o.prim_path for o in objects.values()] + self.filters:
            prim = stage.GetPrimAtPath(path)
            if prim.HasAPI(UsdPhysics.RigidBodyAPI) and not prim.HasAPI(PhysxSchema.PhysxContactReportAPI):
                raise ValueError(f"Contact reporter was not prepared before native actor initialization: {path}")
        self.views = {}
        for label, obj in objects.items():
            view = RigidContactView(
                prim_paths_expr=obj.prim_path,
                filter_paths_expr=self.filters,
                name=f"slime_contact_{env_idx}_{label}",
                prepare_contact_sensors=False,
                disable_stablization=False,
                max_contact_count=4096,
            )
            view.initialize()
            self.views[label] = view

    def read(self, label, dt):
        view = self.views[label]
        force = array(view.get_contact_force_matrix(dt=dt))
        if force.shape != (1, len(self.filters), 3):
            raise ValueError(f"Unexpected PhysX contact matrix shape: {force.shape}")
        net = array(view.get_net_contact_forces(dt=dt))
        if net.shape != (1, 3):
            raise ValueError("Missing native contact force feedback")
        return dict(zip(self.filters, force[0], strict=True)), net[0]


def contact_flags(forces, net_force, finger_paths, robot_paths, target_path, *, holding_fingers=None):
    """Keep contact identities and direction; net force alone is insufficient."""
    threshold = 1e-4
    fingers = [float(np.linalg.norm(forces[path])) > threshold for path in finger_paths]
    robot_contact = any(np.linalg.norm(forces[path]) > threshold for path in robot_paths)
    finger_force = np.sum([forces[path] for path in (holding_fingers or finger_paths)], axis=0)
    # Source table, goal, palm and arm contacts cannot prove finger loading.
    # Both arms' actual fingers may jointly support a legitimate grasp.
    external = float(np.linalg.norm(net_force - finger_force))
    if target_path is None:
        # Unlabelled scene surface. Callers must additionally verify the
        # object's bottom height against its reset support plane.
        target = net_force - np.sum([forces[path] for path in robot_paths], axis=0)
    else:
        paths = (target_path,) if isinstance(target_path, str) else target_path
        target = np.sum([forces[path] for path in paths], axis=0)
    supported = bool(target[2] > threshold
                     and target[2] >= .5 * float(np.linalg.norm(target)))
    return dict(fingers=fingers, released=not robot_contact,
                external_contact=external > threshold, supported=supported)
