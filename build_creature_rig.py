"""Standalone multi-skeleton FK/IK Blender rig builder for DayZ .xob creatures and characters.

Usage:
    python build_creature_rig.py inspect <skeleton.xob> [--write-profile profile.json] [--json]
    blender -b --factory-startup --python-exit-code 1 --python build_creature_rig.py -- build \
        --xob <skeleton.xob> --out <rig.blend> [--profile auto|none|profile.json] [--controls fk|ik|both|none]
"""
import argparse
import json
import math
import os
from pathlib import Path
import sys

HERE = str(Path(__file__).resolve().parent)
if HERE not in sys.path:
    sys.path.insert(0, HERE)

from xob_reader import read_xob_skeleton  # noqa: E402

try:
    import bpy
    from mathutils import Matrix, Quaternion, Vector
    HAS_BPY = True
except ImportError:
    HAS_BPY = False

HELPER_TOKENS = (
    "roll", "extra", "helper", "pin_", "lookat", "_dummy", "finger",
    "handring", "handpinky", "handmiddle", "handindex", "handthumb",
    "udder", "balls", "crotch", "tongue", "eye", "lid", "lip", "grin", "brow", "leaf",
)
SKIP_CHAIN_TOKENS = ("roll", "extra", "helper", "leaf")


# --- DayZ <-> Blender Axis Conjugation (S = swap Y and Z) -------------------------------------

def g2b_vec(v):
    """DayZ (x right, y up, z forward) -> Blender (x right, y forward, z up)."""
    return (float(v[0]), float(v[2]), float(v[1]))


def g2b_quat(q_xyzw):
    """DayZ unit quaternion (x, y, z, w) -> Blender quaternion (w, x, y, z)."""
    q = (float(q_xyzw[3]), -float(q_xyzw[0]), -float(q_xyzw[2]), -float(q_xyzw[1]))
    n = math.sqrt(sum(c * c for c in q))
    return tuple(c / n for c in q) if n > 1e-12 else (1.0, 0.0, 0.0, 0.0)


# --- Auto-Detected Skeleton Profiles ----------------------------------------------------------

def _chain_between(joints, top_name, tip_name):
    by_name = {j.name: i for i, j in enumerate(joints)}
    if top_name not in by_name or tip_name not in by_name:
        return None
    cur = by_name[tip_name]
    rev = []
    while cur >= 0:
        rev.append(joints[cur].name)
        if joints[cur].name == top_name:
            break
        cur = joints[cur].parent
    else:
        return None
    chain = list(reversed(rev))
    filtered = [chain[0]] + [
        b for b in chain[1:-1] if not any(tok in b.lower() for tok in SKIP_CHAIN_TOKENS)
    ] + [chain[-1]]
    return filtered if len(filtered) >= 3 else None


def detect_profile(joints):
    """Auto-detect archetype, root bone, IK chains, and FK control bones from any .xob."""
    cmap = {j.name.casefold(): j.name for j in joints}

    def pick(*candidates):
        for c in candidates:
            if c.casefold() in cmap:
                return cmap[c.casefold()]
        return None

    specs = []
    archetype = "generic"
    if pick("LeftUpLeg") and pick("RightUpLeg") and pick("LeftArm") and pick("RightArm"):
        archetype = "biped"
        specs = [
            ("IK_LLeg", ("LeftUpLeg",), ("LeftFoot",), [0.0, 1.0, 0.0]),
            ("IK_RLeg", ("RightUpLeg",), ("RightFoot",), [0.0, 1.0, 0.0]),
            ("IK_LArm", ("LeftArm",), ("LeftHand",), [0.0, -1.0, 0.0]),
            ("IK_RArm", ("RightArm",), ("RightHand",), [0.0, -1.0, 0.0]),
        ]
    elif pick("LFLeg1") and pick("RFLeg1") and pick("LBLeg1") and pick("RBLeg1"):
        archetype = "quadruped_legacy"
        specs = [
            ("IK_LF", ("LFLeg1",), ("LFLegAnkle", "LFLeg3", "LFLeg2"), [0.0, -1.0, 0.0]),
            ("IK_RF", ("RFLeg1",), ("RFLegAnkle", "RFLeg3", "RFLeg2"), [0.0, -1.0, 0.0]),
            ("IK_LB", ("LBLeg1",), ("LBLegAnkle", "LBLeg3", "LBLeg2"), [0.0, 1.0, 0.0]),
            ("IK_RB", ("RBLeg1",), ("RBLegAnkle", "RBLeg3", "RBLeg2"), [0.0, 1.0, 0.0]),
        ]
    elif pick("FrontLLeg1") and pick("FrontRLeg1") and pick("BackLLeg1") and pick("BackRLeg1"):
        archetype = "quadruped_deer"
        specs = [
            ("IK_LF", ("FrontLLeg1",), ("FrontLLegAnkle", "FrontLLeg3"), [0.0, -1.0, 0.0]),
            ("IK_RF", ("FrontRLeg1",), ("FrontRLegAnkle", "FrontRLeg3"), [0.0, -1.0, 0.0]),
            ("IK_LB", ("BackLLeg1",), ("BackLLegAnkle", "BackLLeg3"), [0.0, 1.0, 0.0]),
            ("IK_RB", ("BackRLeg1",), ("BackRLegAnkle", "BackRLeg3"), [0.0, 1.0, 0.0]),
        ]
    elif pick("LeftFrontLeg") and pick("RightFrontLeg") and pick("LeftBackLeg") and pick("RightBackLeg"):
        archetype = "quadruped_canis"
        specs = [
            ("IK_LF", ("LeftFrontLeg",), ("LeftFrontLegAnkle", "LeftFrontLegFoot", "LeftFrontLegHoof"), [0.0, -1.0, 0.0]),
            ("IK_RF", ("RightFrontLeg",), ("RightFrontLegAnkle", "RightFrontLegFoot", "RightFrontLegHoof"), [0.0, -1.0, 0.0]),
            ("IK_LB", ("LeftBackLeg",), ("LeftBackLegAnkle", "LeftBackLegFoot", "LeftBackLegHoof"), [0.0, 1.0, 0.0]),
            ("IK_RB", ("RightBackLeg",), ("RightBackLegAnkle", "RightBackLegFoot", "RightBackLegHoof"), [0.0, 1.0, 0.0]),
        ]
    elif pick("LLeg1") and pick("RLeg1") and pick("LArm1") and pick("RArm1"):
        archetype = "avian"
        specs = [
            ("IK_LLeg", ("LLeg1",), ("LLegAnkle", "LLeg3"), [0.0, -1.0, 0.0]),
            ("IK_RLeg", ("RLeg1",), ("RLegAnkle", "RLeg3"), [0.0, -1.0, 0.0]),
        ]

    ik_chains = []
    for cname, tops, tips, pole in specs:
        top, tip = pick(*tops), pick(*tips)
        if not (top and tip):
            continue
        bones = _chain_between(joints, top, tip)
        if bones:
            ik_chains.append({"name": cname, "bones": bones, "pole_dir": pole})

    root = pick("Pelvis") or next((j.name for j in joints[1:] if j.name != "EntityPosition"), joints[0].name)
    fk_controls = [
        j.name for j in joints
        if j.name not in ("Scene_Root", "EntityPosition")
        and not any(tok in j.name.lower() for tok in HELPER_TOKENS)
    ]
    return {"archetype": archetype, "root": root, "ik_chains": ik_chains, "fk_controls": fk_controls}


def load_profile(joints, spec):
    if spec is None or str(spec).lower() == "auto":
        return detect_profile(joints)
    if str(spec).lower() == "none":
        return {"archetype": "none", "root": "Pelvis", "ik_chains": [], "fk_controls": []}
    with open(spec, "r", encoding="utf-8") as fh:
        custom = json.load(fh)
    base = detect_profile(joints)
    base.update(custom)
    return base


# --- Blender Armature & Non-Destructive FK/IK Controls ----------------------------------------

def _ensure_collection(name, hide=False):
    col = bpy.data.collections.get(name)
    if col is None:
        col = bpy.data.collections.new(name)
        bpy.context.scene.collection.children.link(col)
    if hide:
        col.hide_viewport = True
    return col


def _joint_world_matrices_bl(joints):
    mats = [None] * len(joints)

    def solve(i):
        if mats[i] is None:
            j = joints[i]
            loc = Matrix.LocRotScale(Vector(g2b_vec(j.translation)), Quaternion(g2b_quat(j.rotation)), Vector((1, 1, 1)))
            mats[i] = loc if j.parent < 0 else solve(j.parent) @ loc
        return mats[i]

    for i in range(len(joints)):
        solve(i)
    return mats


def build_armature(joints, name, xob_path, profile):
    bpy.ops.wm.read_factory_settings(use_empty=True)
    scene = bpy.context.scene
    scene.unit_settings.system = "METRIC"
    scene.unit_settings.scale_length = 1.0
    scene.render.fps = 30
    scene.render.fps_base = 1.0
    scene.frame_start = 0
    scene.frame_end = 30

    world_bl = _joint_world_matrices_bl(joints)
    children = [[] for _ in joints]
    for i, j in enumerate(joints):
        if j.parent >= 0 and j.name != "EntityPosition":
            children[j.parent].append(i)

    arm_data = bpy.data.armatures.new(name)
    arm_data.display_type = "OCTAHEDRAL"
    arm_obj = bpy.data.objects.new(name, arm_data)
    arm_obj.show_in_front = True
    _ensure_collection("Rig").objects.link(arm_obj)

    bpy.context.view_layer.objects.active = arm_obj
    bpy.ops.object.mode_set(mode="EDIT")
    ebs = arm_data.edit_bones
    lengths = [0.08] * len(joints)
    for i, m in enumerate(world_bl):
        kids = [c for c in children[i] if (world_bl[c].translation - m.translation).length > 0.015]
        if kids:
            avg = sum((world_bl[c].translation - m.translation).length for c in kids) / len(kids)
            lengths[i] = max(0.03, min(0.22, avg * 0.75))
        elif joints[i].parent >= 0:
            lengths[i] = max(0.03, min(0.16, lengths[joints[i].parent] * 0.65))
        eb = ebs.new(joints[i].name)
        eb.head = Vector((0.0, 0.0, 0.0))
        eb.tail = Vector((0.0, lengths[i], 0.0))
        eb.matrix = m
        eb.use_connect = False
    for i, j in enumerate(joints):
        if j.parent >= 0:
            ebs[j.name].parent = ebs[joints[j.parent].name]
    bpy.ops.object.mode_set(mode="OBJECT")

    for pb in arm_obj.pose.bones:
        pb.rotation_mode = "QUATERNION"
        pb.matrix_basis = Matrix.Identity(4)

    arm_obj["dayz_xob_path"] = os.path.abspath(xob_path)
    arm_obj["dayz_joint_order"] = json.dumps([j.name for j in joints])
    arm_obj["dayz_joint_parents"] = json.dumps({
        j.name: (joints[j.parent].name if j.parent >= 0 else None) for j in joints
    })
    arm_obj["dayz_profile"] = json.dumps(profile)
    return arm_obj


def add_controls(rig, joints, profile, mode="both"):
    """Attach connected non-deforming IK helper chains and/or additive Object-Mode FK rings."""
    if mode == "none":
        return []

    zs = [rig.data.bones[j.name].head_local.z for j in joints if j.name != "EntityPosition"]
    height = max(0.25, (max(zs) - min(zs)) if zs else 0.5)
    cscale = max(0.03, height * 0.08)

    col_ctl = _ensure_collection("Controls")
    col_anc = _ensure_collection("_Anchors", hide=True)
    created = []
    chains = [c for c in profile.get("ik_chains", []) if len(c.get("bones", [])) >= 3]

    if mode in ("ik", "both") and chains:
        bpy.context.view_layer.objects.active = rig
        bpy.ops.object.mode_set(mode="EDIT")
        ebs = rig.data.edit_bones
        valid_chains = []
        for ch in chains:
            bones = ch["bones"]
            if any(b not in ebs for b in bones):
                continue
            prev_seg = None
            for i in range(len(bones) - 1):
                seg = ebs.new(f"_IK_seg_{ch['name']}_{i}")
                seg.head = ebs[bones[i]].head.copy()
                seg.tail = ebs[bones[i + 1]].head.copy()
                if (seg.tail - seg.head).length < 1e-4:
                    seg.tail = seg.head + Vector((0.0, 0.0, -0.02))
                seg.use_deform = False
                seg.parent = ebs[bones[0]].parent if i == 0 else prev_seg
                seg.use_connect = i > 0
                prev_seg = seg

                fol = ebs.new(f"_IK_follow_{bones[i]}")
                fol.head = Vector((0.0, 0.0, 0.0))
                fol.tail = Vector((0.0, ebs[bones[i]].length, 0.0))
                fol.matrix = ebs[bones[i]].matrix.copy()
                fol.parent = seg
                fol.use_connect = False
                fol.use_deform = False
            valid_chains.append(ch)
        bpy.ops.object.mode_set(mode="OBJECT")

        for b in rig.data.bones:
            if b.name.startswith("_IK_"):
                b.hide = True

        bpy.context.view_layer.update()
        eval_rig = rig.evaluated_get(bpy.context.evaluated_depsgraph_get())

        for ch in valid_chains:
            cname, bones = ch["name"], ch["bones"]
            k = len(bones) - 1
            tip_world = rig.matrix_world @ eval_rig.pose.bones[bones[-1]].head
            ctrl_ik = bpy.data.objects.new(f"CTRL_{cname}", None)
            ctrl_ik.empty_display_type = "CUBE"
            ctrl_ik.empty_display_size = cscale * 0.9
            ctrl_ik.show_in_front = True
            ctrl_ik.matrix_world = Matrix.Translation(tip_world)
            ctrl_ik["ik"] = 1.0
            ctrl_ik.id_properties_ui("ik").update(min=0.0, max=1.0, description="0: FK; 1: IK")
            col_ctl.objects.link(ctrl_ik)
            created.append(ctrl_ik.name)

            ik = rig.pose.bones[f"_IK_seg_{cname}_{k - 1}"].constraints.new("IK")
            ik.name = f"DZ_IK_{cname}"
            ik.target = ctrl_ik
            ik.use_tail = True
            ik.chain_count = k
            ik.use_stretch = False
            ik.iterations = 128

            if k == 2:
                mid_rest = rig.matrix_world @ eval_rig.pose.bones[bones[1]].head
                pdir = Vector(ch.get("pole_dir", [0.0, 1.0, 0.0]))
                pdir = pdir.normalized() if pdir.length > 1e-6 else Vector((0.0, 1.0, 0.0))
                ctrl_pole = bpy.data.objects.new(f"CTRL_POLE_{cname}", None)
                ctrl_pole.empty_display_type = "PLAIN_AXES"
                ctrl_pole.empty_display_size = cscale * 0.65
                ctrl_pole.show_in_front = True
                ctrl_pole.matrix_world = Matrix.Translation(mid_rest + pdir * max(0.15, height * 0.45))
                col_ctl.objects.link(ctrl_pole)
                created.append(ctrl_pole.name)
                ik.pole_target = ctrl_pole

                best_ang, best_err = 0.0, float("inf")
                seg1_name = f"_IK_seg_{cname}_1"
                for deg in range(-180, 180, 5):
                    ik.pole_angle = math.radians(deg)
                    bpy.context.view_layer.update()
                    ev_p = rig.evaluated_get(bpy.context.evaluated_depsgraph_get())
                    err = ((rig.matrix_world @ ev_p.pose.bones[seg1_name].head) - mid_rest).length_squared
                    if err < best_err:
                        best_err, best_ang = err, ik.pole_angle
                center = math.degrees(best_ang)
                for step in range(-10, 11):
                    ang = math.radians(center + step * 0.5)
                    ik.pole_angle = ang
                    bpy.context.view_layer.update()
                    ev_p = rig.evaluated_get(bpy.context.evaluated_depsgraph_get())
                    err = ((rig.matrix_world @ ev_p.pose.bones[seg1_name].head) - mid_rest).length_squared
                    if err < best_err:
                        best_err, best_ang = err, ang
                ik.pole_angle = best_ang

            for b_name in bones[:-1]:
                pb = rig.pose.bones[b_name]
                con = pb.constraints.new("COPY_TRANSFORMS")
                con.name = "DZ_IK_Follow"
                con.target = rig
                con.subtarget = f"_IK_follow_{b_name}"
                con.target_space = "POSE"
                con.owner_space = "POSE"
                drv = con.driver_add("influence").driver
                drv.type = "AVERAGE"
                var = drv.variables.new()
                var.name = "ik"
                var.type = "SINGLE_PROP"
                var.targets[0].id = ctrl_ik
                var.targets[0].data_path = '["ik"]'

    if mode in ("fk", "both"):
        root_name = profile.get("root", "Pelvis")
        for b_name in profile.get("fk_controls", []):
            pb = rig.pose.bones.get(b_name)
            if pb is None:
                continue
            anc = bpy.data.objects.new(f"ANC_{b_name}", None)
            col_anc.objects.link(anc)
            anc.parent = rig
            bone_world = rig.matrix_world @ pb.bone.matrix_local
            if pb.parent is not None:
                anc.parent_type = "BONE"
                anc.parent_bone = pb.parent.name
                par_tail = rig.matrix_world @ pb.parent.bone.matrix_local @ Matrix.Translation((0.0, pb.parent.bone.length, 0.0))
                anc.matrix_parent_inverse = par_tail.inverted() @ bone_world
            else:
                anc.parent_type = "OBJECT"
                anc.matrix_parent_inverse = rig.matrix_world.inverted() @ bone_world

            ctrl = bpy.data.objects.new(f"CTRL_FK_{b_name}", None)
            col_ctl.objects.link(ctrl)
            ctrl.parent = anc
            ctrl.matrix_basis = Matrix.Identity(4)
            ctrl.rotation_mode = "QUATERNION"
            ctrl.show_in_front = True
            low = b_name.lower()
            ctrl.empty_display_type = "SPHERE" if any(k in low for k in ("head", "jaw", "ear")) else "CIRCLE"
            ctrl.empty_display_size = cscale * (1.6 if b_name == root_name else 1.0)
            ctrl.lock_scale = (True, True, True)
            if b_name != root_name:
                ctrl.lock_location = (True, True, True)

            con = pb.constraints.new("COPY_TRANSFORMS")
            con.name = "DZ_FK_Offset"
            con.target = ctrl
            con.target_space = "LOCAL"
            con.owner_space = "LOCAL"
            con.mix_mode = "AFTER_FULL"
            created.append(ctrl.name)

    return created


def main(argv=None):
    if "--" in sys.argv:
        argv = sys.argv[sys.argv.index("--") + 1:]
    elif argv is None:
        argv = sys.argv[1:]

    ap = argparse.ArgumentParser(prog="build_creature_rig.py")
    sub = ap.add_subparsers(dest="cmd", required=True)

    p_ins = sub.add_parser("inspect", help="Inspect any .xob skeleton and auto-detected rig profile")
    p_ins.add_argument("xob")
    p_ins.add_argument("--write-profile")
    p_ins.add_argument("--json", action="store_true")

    p_bld = sub.add_parser("build", help="Build a Blender FK/IK rig .blend from any .xob")
    p_bld.add_argument("--xob", required=True)
    p_bld.add_argument("--out", required=True)
    p_bld.add_argument("--profile", default="auto")
    p_bld.add_argument("--controls", choices=("fk", "ik", "both", "none"), default="both")

    args = ap.parse_args(argv)
    if args.cmd == "inspect":
        joints = read_xob_skeleton(args.xob)
        profile = detect_profile(joints)
        info = {"xob": args.xob, "bones": len(joints), **profile}
        if args.write_profile:
            os.makedirs(os.path.dirname(os.path.abspath(args.write_profile)), exist_ok=True)
            with open(args.write_profile, "w", encoding="utf-8") as fh:
                json.dump(profile, fh, indent=2)
        if args.json:
            print(json.dumps(info, indent=2))
        else:
            print(f"{Path(args.xob).name}: {len(joints)} bones, archetype={profile['archetype']}, root={profile['root']}")
            for ch in profile["ik_chains"]:
                print(f"  IK {ch['name']:8s}: {' -> '.join(ch['bones'])} (pole={ch['pole_dir']})")
            print(f"  FK controls ({len(profile['fk_controls'])})")
        return

    if not HAS_BPY:
        raise SystemExit("`build` must be run inside Blender: blender -b --factory-startup --python build_creature_rig.py -- build ...")

    joints = read_xob_skeleton(args.xob)
    profile = load_profile(joints, args.profile)
    rig = build_armature(joints, Path(args.xob).stem, args.xob, profile)
    add_controls(rig, joints, profile, mode=args.controls)
    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    bpy.ops.wm.save_as_mainfile(filepath=os.path.abspath(args.out))
    print(f"Built {args.out}: {len(joints)} bones, archetype={profile['archetype']}, controls={args.controls}")


if __name__ == "__main__":
    main()
