"""Export any rig built with build_creature_rig.py through an unmodified DayZ Animation Studio (dayz_anim_studio).

Usage:
    blender -b --factory-startup --python-exit-code 1 --python export_creature_via_kit.py -- \
        --blend <rig.blend> --kit <path_to_studio_root> --out <out_dir> \
        [--name ClipName] [--start 0] [--end 30] [--fps 30] [--txa-only]
"""
import argparse
import json
import os
from pathlib import Path
import sys

import bpy
from mathutils import Matrix

HERE = str(Path(__file__).resolve().parent)
if HERE not in sys.path:
    sys.path.insert(0, HERE)


def _locate_kit(explicit):
    if explicit:
        candidates = [Path(explicit)]
    else:
        here_p = Path(HERE)
        roots = [here_p, here_p.parent]
        candidates = list(roots)
        for root in roots:
            candidates.extend(p for p in sorted(root.iterdir()) if p.is_dir())
    for path in candidates:
        if (path / "dayz_anim_studio").is_dir():
            return str(path.resolve())
    raise SystemExit("Could not locate a directory containing dayz_anim_studio; pass --kit <path>.")


def _find_rig(name=None):
    if name:
        ob = bpy.data.objects.get(name)
        if ob and ob.type == "ARMATURE":
            return ob
        raise SystemExit(f"Armature {name!r} not found")
    arms = [o for o in bpy.data.objects if o.type == "ARMATURE"]
    for a in arms:
        if "dayz_joint_order" in a or "dayz_xob_path" in a:
            return a
    if arms:
        return arms[0]
    raise SystemExit("No armature found in .blend scene")


def _joint_hierarchy(rig, xob_override=None):
    if xob_override or ("dayz_joint_order" not in rig and "dayz_xob_path" in rig):
        from xob_reader import read_xob_skeleton
        joints = read_xob_skeleton(xob_override or rig["dayz_xob_path"])
        return [j.name for j in joints], {
            j.name: (joints[j.parent].name if j.parent >= 0 else None) for j in joints
        }
    order = json.loads(rig["dayz_joint_order"])
    parents = json.loads(rig["dayz_joint_parents"])
    return order, parents


def main(argv=None):
    if "--" in sys.argv:
        argv = sys.argv[sys.argv.index("--") + 1:]
    elif argv is None:
        argv = sys.argv[1:]

    ap = argparse.ArgumentParser(prog="export_creature_via_kit.py")
    ap.add_argument("--blend", required=True)
    ap.add_argument("--kit")
    ap.add_argument("--out", required=True)
    ap.add_argument("--name")
    ap.add_argument("--xob")
    ap.add_argument("--armature")
    ap.add_argument("--start", type=int)
    ap.add_argument("--end", type=int)
    ap.add_argument("--fps", type=int)
    ap.add_argument("--txa-only", action="store_true")
    args = ap.parse_args(argv)

    kit_root = _locate_kit(args.kit)
    if kit_root not in sys.path:
        sys.path.insert(0, kit_root)

    from dayz_anim_studio import exporter, set6, txa

    bpy.ops.wm.open_mainfile(filepath=os.path.abspath(args.blend))
    scene = bpy.context.scene
    rig = _find_rig(args.armature)
    if not exporter.unit_armature(rig.matrix_world):
        raise ValueError("Keep armature scale (1, 1, 1) with orthogonal unit axes.")

    order, parents = _joint_hierarchy(rig, args.xob)
    start = scene.frame_start if args.start is None else args.start
    end = max(start + 1, scene.frame_end) if args.end is None else args.end
    if end <= start:
        raise ValueError(f"Need at least 2 frames to export (got {start}..{end}).")
    frame_count = end - start + 1
    fps = int(round(args.fps or (scene.render.fps / scene.render.fps_base)))
    clip_name = args.name or Path(args.blend).stem

    nodes = {b: txa.Node() for b in order}
    root_name = next((b for b in order if parents.get(b) is None), order[0])
    for b in order:
        p = parents.get(b)
        if p is not None and p in nodes:
            nodes[p].children[b] = nodes[b]

    events = []
    act = rig.animation_data.action if rig.animation_data else None
    if act:
        for pm in sorted(act.pose_markers, key=lambda m: m.frame):
            if start <= pm.frame <= end:
                parts = pm.name.split("|")
                ev_name = parts[0]
                ev_arg = parts[1] if len(parts) > 1 else ""
                try:
                    ev_id = int(parts[2]) if len(parts) > 2 else -1
                except ValueError:
                    ev_id = -1
                events.append((int(pm.frame - start), ev_name, ev_arg, ev_id))

    motion = txa.Animation(clip_name, fps, frame_count, {root_name: nodes[root_name]}, events)
    prev_q = {}
    initial_mat = None

    for idx, frame in enumerate(range(start, end + 1)):
        scene.frame_set(frame)
        bpy.context.view_layer.update()
        if initial_mat is None:
            initial_mat = rig.matrix_world.copy()
        else:
            exporter.check_placement(initial_mat, rig.matrix_world, frame)

        eval_rig = rig.evaluated_get(bpy.context.evaluated_depsgraph_get())
        ev_mats = {pb.name: pb.matrix.copy() for pb in eval_rig.pose.bones}
        for b in order:
            p = parents.get(b)
            local = ev_mats[p].inverted() @ ev_mats[b] if p and p in ev_mats else ev_mats[b]
            t, q, s = local.decompose()
            if b in prev_q and q.dot(prev_q[b]) < 0.0:
                q.negate()
            prev_q[b] = q.copy()
            nodes[b].keys.append(txa.Key(idx, idx, tuple(t), tuple(q), tuple(s)))

    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    txa_path = out_dir / f"{clip_name}.txa"
    txa_path.write_text(txa.dumps(motion), encoding="utf-8")
    print(f"Wrote TXA: {txa_path} ({frame_count} frames @ {fps} fps, {len(order)} bones, {len(events)} events)")

    if not args.txa_only and not events:
        binary = set6.encode(motion)
        report = set6.verify(binary, motion)
        anm_path = out_dir / f"{clip_name}.anm"
        anm_path.write_bytes(binary)
        print(f"Wrote ANM: {anm_path} | kit verify: {json.dumps(report)}")
    elif not args.txa_only and events:
        print("Skipped direct .anm encode because pose_markers/events require DayZ Workbench TXA compilation.")


if __name__ == "__main__":
    main()
