"""Rebuild clean, distortion-free 22-bone rigs & realistic boxing animations
for Blue (PlayerBodybuilder.obj) and
Red (AIFighterRealSteel.obj) using Blender.

Key fixes over the earlier broken build_fighter_rigs.py:
1. Applies object transforms BEFORE bone binding so mesh vertices and armature
   bones share the exact same Blender Z-up metric coordinate space.
2. Uses exact measured joint positions for Blue (A-pose -> realistic boxing guard
   and moves) and Red (pre-posed Atom guard -> natural boxing motions).
3. Uses anatomically gated skin weights so arms never pull ribs/hips and heads
   never pull shoulders.
4. Splits Blue into BlueBody + BlueHead (same armature) so True-FPP can hide
   ONLY BlueHead while showing Blue's real muscular shoulders, arms, torso,
   and original red boxing gloves.
5. Uses clean world-space axis rotations (no Pelvis upside-down flips) and
   renders pose verification sheets in scratch/ for visual inspection.
"""
import math
import os
import sys
import bpy
import numpy as np
from mathutils import Euler, Matrix, Vector, Quaternion

FPS = 30
TARGET_HEIGHT = 1.84

BONE_PARENT = {
    "Pelvis": None,
    "Spine": "Pelvis",
    "Spine1": "Spine",
    "Spine2": "Spine1",
    "Neck": "Spine2",
    "Head": "Neck",
    "Clavicle.L": "Spine2",
    "UpperArm.L": "Clavicle.L",
    "Forearm.L": "UpperArm.L",
    "Hand.L": "Forearm.L",
    "Clavicle.R": "Spine2",
    "UpperArm.R": "Clavicle.R",
    "Forearm.R": "UpperArm.R",
    "Hand.R": "Forearm.R",
    "Thigh.L": "Pelvis",
    "Calf.L": "Thigh.L",
    "Foot.L": "Calf.L",
    "Toe.L": "Foot.L",
    "Thigh.R": "Pelvis",
    "Calf.R": "Thigh.R",
    "Foot.R": "Calf.R",
    "Toe.R": "Foot.R",
}

BLUE_JOINTS = {
    "Pelvis":     ((0.00,  0.00, 0.94), (0.00,  0.00, 1.07)),
    "Spine":      ((0.00,  0.00, 1.07), (0.00,  0.00, 1.21)),
    "Spine1":     ((0.00,  0.00, 1.21), (0.00,  0.00, 1.36)),
    "Spine2":     ((0.00,  0.00, 1.36), (0.00,  0.00, 1.50)),
    "Neck":       ((0.00,  0.01, 1.50), (0.00,  0.01, 1.59)),
    "Head":       ((0.00,  0.01, 1.59), (0.00,  0.01, 1.84)),
    "Clavicle.L": ((0.06,  0.04, 1.43), (0.25,  0.08, 1.44)),
    "UpperArm.L": ((0.25,  0.08, 1.44), (0.40,  0.02, 1.14)),
    "Forearm.L":  ((0.40,  0.02, 1.14), (0.37, -0.10, 1.02)),
    "Hand.L":     ((0.37, -0.10, 1.02), (0.36, -0.11, 0.76)),
    "Clavicle.R": ((-0.06, 0.04, 1.43), (-0.25, 0.08, 1.44)),
    "UpperArm.R": ((-0.25, 0.08, 1.44), (-0.40, 0.02, 1.14)),
    "Forearm.R":  ((-0.40, 0.02, 1.14), (-0.37,-0.10, 1.02)),
    "Hand.R":     ((-0.37,-0.10, 1.02), (-0.36,-0.11, 0.76)),
    "Thigh.L":    ((0.14,  0.00, 0.90), (0.21,  0.05, 0.50)),
    "Calf.L":     ((0.21,  0.05, 0.50), (0.25,  0.06, 0.10)),
    "Foot.L":     ((0.25,  0.06, 0.10), (0.25, -0.13, 0.03)),
    "Toe.L":      ((0.25, -0.13, 0.03), (0.25, -0.22, 0.02)),
    "Thigh.R":    ((-0.14, 0.00, 0.90), (-0.21, 0.05, 0.50)),
    "Calf.R":     ((-0.21, 0.05, 0.50), (-0.25, 0.06, 0.10)),
    "Foot.R":     ((-0.25, 0.06, 0.10), (-0.25,-0.13, 0.03)),
    "Toe.R":      ((-0.25,-0.13, 0.03), (-0.25,-0.22, 0.02)),
}

# Atom is already modeled in a raised orthodox guard pose.
RED_JOINTS = {
    "Pelvis":     ((0.03,  0.10, 0.96), (0.02,  0.07, 1.09)),
    "Spine":      ((0.02,  0.07, 1.09), (0.01,  0.04, 1.22)),
    "Spine1":     ((0.01,  0.04, 1.22), (0.00,  0.02, 1.36)),
    "Spine2":     ((0.00,  0.02, 1.36), (0.01,  0.02, 1.50)),
    "Neck":       ((0.01,  0.02, 1.50), (0.02,  0.03, 1.58)),
    "Head":       ((0.02,  0.03, 1.58), (0.02,  0.03, 1.82)),
    "Clavicle.L": ((0.06, -0.01, 1.42), (0.29, -0.08, 1.43)),
    "UpperArm.L": ((0.29, -0.08, 1.43), (0.37, -0.17, 1.17)),
    "Forearm.L":  ((0.37, -0.17, 1.17), (0.27, -0.32, 1.35)),
    "Hand.L":     ((0.27, -0.32, 1.35), (0.22, -0.44, 1.43)),
    "Clavicle.R": ((-0.06, 0.03, 1.42), (-0.30, 0.08, 1.42)),
    "UpperArm.R": ((-0.30, 0.08, 1.42), (-0.37, 0.18, 1.17)),
    "Forearm.R":  ((-0.37, 0.18, 1.17), (-0.27, 0.10, 1.36)),
    "Hand.R":     ((-0.27, 0.10, 1.36), (-0.23,-0.06, 1.43)),
    "Thigh.L":    ((0.14,  0.04, 0.91), (0.19, -0.11, 0.52)),
    "Calf.L":     ((0.19, -0.11, 0.52), (0.23, -0.21, 0.12)),
    "Foot.L":     ((0.23, -0.21, 0.12), (0.23, -0.36, 0.04)),
    "Toe.L":      ((0.23, -0.36, 0.04), (0.23, -0.44, 0.02)),
    "Thigh.R":    ((-0.11, 0.15, 0.91), (-0.13, 0.23, 0.52)),
    "Calf.R":     ((-0.13, 0.23, 0.52), (-0.16, 0.38, 0.12)),
    "Foot.R":     ((-0.16, 0.38, 0.12), (-0.17, 0.23, 0.04)),
    "Toe.R":      ((-0.17, 0.23, 0.04), (-0.17, 0.15, 0.02)),
}


def clear_scene():
    bpy.ops.wm.read_factory_settings(use_empty=True)


def normalize_mesh_upright(ob, target_h=TARGET_HEIGHT):
    bpy.context.view_layer.objects.active = ob
    bpy.ops.object.transform_apply(location=True, rotation=True, scale=True)
    pts = [ob.matrix_world @ v.co for v in ob.data.vertices]
    mn_z = min(p.z for p in pts)
    mx_z = max(p.z for p in pts)
    h = max(mx_z - mn_z, 1e-4)
    s = target_h / h
    cx = 0.5 * (min(p.x for p in pts) + max(p.x for p in pts))
    cy = 0.5 * (min(p.y for p in pts) + max(p.y for p in pts))
    for v in ob.data.vertices:
        v.co = Vector(((v.co.x - cx) * s, (v.co.y - cy) * s, (v.co.z - mn_z) * s))
    ob.data.update()


def make_blue_glove_texture(src_tex_path, dst_tex_path):
    """Recolor the red boxing gloves in Blue's texture to vibrant royal blue."""
    img = Image.open(src_tex_path).convert("RGB")
    arr = np.array(img, dtype=np.int16)
    r, g, b = arr[:, :, 0], arr[:, :, 1], arr[:, :, 2]
    # Target saturated red/crimson leather pixels (the gloves & red cuff accents)
    mask = (r > 95) & (r > g * 1.45) & (r > b * 1.45)
    new_arr = arr.copy()
    new_arr[mask, 0] = np.clip(b[mask] * 0.75 + 12, 0, 255)
    new_arr[mask, 1] = np.clip(g[mask] * 1.05 + 32, 0, 255)
    new_arr[mask, 2] = np.clip(r[mask] * 1.08 + 20, 0, 255)
    os.makedirs(os.path.dirname(dst_tex_path), exist_ok=True)
    Image.fromarray(new_arr.astype(np.uint8)).save(dst_tex_path, quality=95)
    return dst_tex_path


def build_armature(name, joints):
    arm_data = bpy.data.armatures.new(name + "_Data")
    arm = bpy.data.objects.new(name, arm_data)
    bpy.context.scene.collection.objects.link(arm)
    bpy.context.view_layer.objects.active = arm
    arm.select_set(True)
    bpy.ops.object.mode_set(mode="EDIT")
    eb = arm_data.edit_bones
    for bname, (head, tail) in joints.items():
        b = eb.new(bname)
        b.head = Vector(head)
        b.tail = Vector(tail)
        parent = BONE_PARENT[bname]
        if parent:
            b.parent = eb[parent]
            b.use_connect = False
    bpy.ops.object.mode_set(mode="OBJECT")
    return arm


def point_seg_dist(pts, a, b):
    ab = b - a
    d2 = float(np.dot(ab, ab))
    if d2 < 1e-10:
        return np.linalg.norm(pts - a, axis=1)
    t = np.clip(((pts - a) @ ab) / d2, 0.0, 1.0)
    return np.linalg.norm(pts - (a + t[:, None] * ab), axis=1)


def bind_clean_weights(ob, arm, is_blue):
    mesh = ob.data
    n = len(mesh.vertices)
    co = np.empty(n * 3, dtype=np.float32)
    mesh.vertices.foreach_get("co", co)
    co = co.reshape(n, 3)

    bone_names = [b.name for b in arm.data.bones]
    dists = np.empty((n, len(bone_names)), dtype=np.float32)
    for i, b in enumerate(arm.data.bones):
        dists[:, i] = point_seg_dist(
            co, np.array(b.head_local, dtype=np.float32), np.array(b.tail_local, dtype=np.float32)
        )

    # Gate anatomical regions so arms never deform ribs and torso never pulls forearms.
    x = co[:, 0]
    y = co[:, 1]
    z = co[:, 2]
    idx = {name: i for i, name in enumerate(bone_names)}

    if is_blue:
        is_arm_l = (
            ((x > 0.250) & (y < -0.065) & (z > 0.80))
            | ((x > 0.278) & (z > 0.75))
            | ((x > 0.228) & (z >= 1.04))
        )
        is_arm_r = (
            ((x < -0.250) & (y < -0.065) & (z > 0.80))
            | ((x < -0.278) & (z > 0.75))
            | ((x < -0.228) & (z >= 1.04))
        )
        is_leg_l = (x >= 0.0) & (z < 0.92) & (~is_arm_l)
        is_leg_r = (x < 0.0) & (z < 0.92) & (~is_arm_r)
        is_head = (z > 1.49) & (np.abs(x) < 0.18)
    else:
        is_arm_l = (
            ((x > 0.275) & (z > 1.05) & (y < 0.14))
            | ((x > 0.105) & (y < -0.175) & (z > 1.24))
        )
        is_arm_r = (
            ((x < -0.275) & (z > 1.05) & (y > -0.25))
            | ((x < -0.155) & (y < 0.02) & (z > 1.32))
        )
        is_leg_l = (x >= 0.0) & (z < 0.92)
        is_leg_r = (x < 0.0) & (z < 0.92)
        is_head = (z > 1.50) & (np.abs(x) < 0.18)

    arm_l_bones = {"Clavicle.L", "UpperArm.L", "Forearm.L", "Hand.L"}
    arm_r_bones = {"Clavicle.R", "UpperArm.R", "Forearm.R", "Hand.R"}
    leg_l_bones = {"Thigh.L", "Calf.L", "Foot.L", "Toe.L"}
    leg_r_bones = {"Thigh.R", "Calf.R", "Foot.R", "Toe.R"}
    head_bones = {"Neck", "Head"}
    torso_bones = {"Pelvis", "Spine", "Spine1", "Spine2"}

    # Smoothly bias torso vs arms/legs without hard cliffs or zero-weight deadzones.
    for bname, bi in idx.items():
        if bname in arm_l_bones:
            # Gentle transition near shoulder (z>1.25), strict separation below armpit (z<=1.25)
            out_arm = (~is_arm_l)
            dists[out_arm & (z <= 1.25), bi] += 2.0
            dists[out_arm & (z > 1.25), bi] += 0.25 if bname in ("Clavicle.L", "UpperArm.L") else 2.0
        elif bname in arm_r_bones:
            out_arm = (~is_arm_r)
            dists[out_arm & (z <= 1.25), bi] += 2.0
            dists[out_arm & (z > 1.25), bi] += 0.25 if bname in ("Clavicle.R", "UpperArm.R") else 2.0
        elif bname in leg_l_bones:
            dists[~is_leg_l, bi] += 2.0
        elif bname in leg_r_bones:
            dists[~is_leg_r, bi] += 2.0
        elif bname in head_bones:
            dists[~is_head, bi] += 1.5
        elif bname in torso_bones:
            dists[(is_arm_l | is_arm_r) & (z <= 1.25), bi] += 1.5
            dists[(is_arm_l | is_arm_r) & (z > 1.25), bi] += 0.25

    if is_blue:
        is_glove_l = is_arm_l & (z < 1.00)
        is_glove_r = is_arm_r & (z < 1.00)
        is_fore_l = is_arm_l & (z >= 1.00) & (z < 1.15)
        is_fore_r = is_arm_r & (z >= 1.00) & (z < 1.15)
        dists[is_glove_l, idx["UpperArm.L"]] += 2.0
        dists[is_glove_l, idx["Forearm.L"]] += 0.65
        dists[is_glove_r, idx["UpperArm.R"]] += 2.0
        dists[is_glove_r, idx["Forearm.R"]] += 0.65
        dists[is_fore_l, idx["Hand.L"]] += 0.45
        dists[is_fore_r, idx["Hand.R"]] += 0.45

    sigma = 0.095 if is_blue else 0.135
    with np.errstate(divide="ignore"):
        w = np.exp(-((dists / sigma) ** 2)) / (np.maximum(dists, 1e-4) ** 2)
    zero_rows = w.sum(axis=1) < 1e-8
    if np.any(zero_rows):
        nearest = np.argmin(dists[zero_rows], axis=1)
        w[zero_rows, nearest] = 1.0
    if is_blue:
        # Lock glove vertices cleanly to Hand.L / Hand.R so nothing lags behind.
        gl_l = is_arm_l & (z < 1.005)
        gl_r = is_arm_r & (z < 1.005)
        w[gl_l, :] = 0.0
        w[gl_l, idx["Hand.L"]] = 1.0
        w[gl_r, :] = 0.0
        w[gl_r, idx["Hand.R"]] = 1.0
    order = np.argsort(-w, axis=1)
    keep = order[:, :4]
    masked = np.zeros_like(w)
    rows = np.arange(n)[:, None]
    masked[rows, keep] = w[rows, keep]
    tot = masked.sum(axis=1, keepdims=True)
    masked /= np.maximum(tot, 1e-9)

    for i, name in enumerate(bone_names):
        col = masked[:, i]
        if not np.any(col > 0.001):
            continue
        vg = ob.vertex_groups.get(name) or ob.vertex_groups.new(name=name)
        for vid in np.nonzero(col > 0.001)[0]:
            vg.add([int(vid)], float(col[vid]), "REPLACE")

    bpy.ops.object.select_all(action="DESELECT")
    ob.select_set(True)
    arm.select_set(True)
    bpy.context.view_layer.objects.active = arm
    bpy.ops.object.parent_set(type="ARMATURE", keep_transform=True)


def split_blue_head(body_ob, arm):
    """Duplicate Blue into BlueBody and BlueHead (same armature) for True-FPP."""
    bpy.ops.object.select_all(action="DESELECT")
    body_ob.select_set(True)
    bpy.context.view_layer.objects.active = body_ob
    bpy.ops.object.duplicate()
    head_ob = bpy.context.view_layer.objects.active
    head_ob.name = "BlueHead"
    body_ob.name = "BlueBody"

    # Remove head polys from BlueBody; remove body polys from BlueHead.
    for ob, keep_head in [(body_ob, False), (head_ob, True)]:
        bpy.context.view_layer.objects.active = ob
        bpy.ops.object.mode_set(mode="EDIT")
        bpy.ops.mesh.select_all(action="DESELECT")
        bpy.ops.object.mode_set(mode="OBJECT")
        verts = ob.data.vertices
        for p in ob.data.polygons:
            c = sum((verts[vi].co for vi in p.vertices), Vector((0, 0, 0))) / len(p.vertices)
            is_head_poly = (c.z >= 1.525) and (abs(c.x) < 0.165)
            p.select = (not is_head_poly) if keep_head else is_head_poly
        bpy.ops.object.mode_set(mode="EDIT")
        bpy.ops.mesh.delete(type="FACE")
        bpy.ops.object.mode_set(mode="OBJECT")

    head_ob.parent = arm
    return body_ob, head_ob


# ------------------------------------------------------------ Pose authoring
# Rotations are specified in ARMATURE-WORLD Euler degrees (X=pitch, Y=roll, Z=yaw)
# around each bone's head! Because Blender bone space is oriented arbitrarily,
# applying a world-space delta quaternion around the bone's head keeps every
# limb bending cleanly without guessing bone-local axes.
def apply_world_euler_pose(arm, world_eulers_deg, root_offset=(0.0, 0.0, 0.0)):
    bones = arm.data.bones
    order = sorted(
        bones.keys(),
        key=lambda n: len(list(bones[n].parent_recursive)) if bones[n].parent else 0,
    )
    desired_world_rot = {}
    for name in order:
        pb = arm.pose.bones[name]
        pb.rotation_mode = "QUATERNION"
        pb.location = Vector((0.0, 0.0, 0.0))
        b = bones[name]
        rest_world_rot = b.matrix_local.to_3x3()
        parent_rot = desired_world_rot[b.parent.name] if b.parent else Matrix.Identity(3)
        parent_rest = b.parent.matrix_local.to_3x3() if b.parent else Matrix.Identity(3)

        # Cumulative parent world delta carries children naturally, then apply this bone's delta.
        ex, ey, ez = world_eulers_deg.get(name, (0.0, 0.0, 0.0))
        local_world_delta = Euler(
            (math.radians(ex), math.radians(ey), math.radians(ez)), "XYZ"
        ).to_matrix()
        # World rotation of this bone = delta * inherited_rot_from_parent
        inherited_world_rot = parent_rot @ parent_rest.inverted() @ rest_world_rot
        bone_world_rot = local_world_delta @ inherited_world_rot
        desired_world_rot[name] = bone_world_rot

        # Convert back to pose bone local rotation_quaternion
        if b.parent is None:
            pb.location = (b.matrix_local.inverted().to_3x3()) @ Vector(root_offset)
            rel_mat = rest_world_rot.inverted() @ bone_world_rot
        else:
            parent_world_delta = parent_rot @ parent_rest.inverted()
            # Actually pb.matrix_basis = rest_local.inv * parent_desired.inv * desired
            rest_rel = parent_rest.inverted() @ rest_world_rot
            desired_rel = parent_rot.inverted() @ bone_world_rot
            rel_mat = rest_rel.inverted() @ desired_rel
        pb.rotation_quaternion = rel_mat.to_quaternion()


def blue_guard(bounce=0.0):
    # Blue starts in A-pose (arms down at sides, legs wide).
    # In world space: -Y is forward, +X is left, +Z is up.
    # Pitch +X tilts top backward / raises front up? Wait: right-hand rule around +X:
    # +X points left; rotating a downward vector (0,0,-1) by -70 deg around +X swings it toward -Y (forward)!
    # Rotating (0,0,-1) by +20 deg around +Y (back) swings it inward (-X for L)!
    return {
        "Pelvis":     (0, 0, -14),
        "Spine":      (-6, 0, 4),
        "Spine2":     (-8, 0, 8),
        "Neck":       (4, 0, 4),
        "Head":       (6, 0, 2),
        # Left arm (lead): natural boxing bend (rest forearm is already -45 deg forward).
        "Clavicle.L": (0, 4, -8),
        "UpperArm.L": (-46, 12, -10),
        "Forearm.L":  (-36, 0, 6),
        "Hand.L":     (0, 0, 0),
        # Right arm (rear): tight protective guard by jaw, zero wrist/elbow crunch.
        "Clavicle.R": (0, -4, 8),
        "UpperArm.R": (-38, -12, 10),
        "Forearm.R":  (-42, 0, -6),
        "Hand.R":     (0, 0, 0),
        # Athletic staggered boxing stance (left foot forward, right back, knees soft).
        "Thigh.L":    (-18 + bounce * 0.4, -4, 0),
        "Calf.L":     (22 - bounce * 0.4, 0, 0),
        "Foot.L":     (-4, 0, 0),
        "Thigh.R":    (14 + bounce * 0.4, 4, 0),
        "Calf.R":     (18 - bounce * 0.4, 0, 0),
        "Foot.R":     (-12, 0, 0),
    }


def merge_pose(base, overrides):
    out = dict(base)
    for k, v in overrides.items():
        if k in out:
            bx, by, bz = out[k]
            ox, oy, oz = v
            out[k] = (bx + ox, by + oy, bz + oz)
        else:
            out[k] = v
    return out


def blue_moves():
    g0 = blue_guard(0)
    return {
        "Idle": (True, [
            (0.00, g0, (0, 0, -0.02)),
            (0.30, blue_guard(5), (0, -0.01, -0.045)),
            (0.60, g0, (0, 0, -0.02)),
            (0.90, blue_guard(-4), (0, 0.01, -0.04)),
            (1.20, g0, (0, 0, -0.02)),
        ]),
        "StepIn": (False, [
            (0.00, g0, (0, 0, -0.02)),
            (0.18, merge_pose(g0, {"Thigh.L": (-14, 0, 0), "Calf.L": (10, 0, 0), "Spine2": (-4, 0, 0)}), (0, -0.08, -0.03)),
            (0.42, g0, (0, 0, -0.02)),
        ]),
        "StepOut": (False, [
            (0.00, g0, (0, 0, -0.02)),
            (0.18, merge_pose(g0, {"Thigh.R": (12, 0, 0), "Spine2": (6, 0, 0)}), (0, 0.08, -0.03)),
            (0.42, g0, (0, 0, -0.02)),
        ]),
        "CircleL": (False, [
            (0.00, g0, (0, 0, -0.02)),
            (0.20, merge_pose(g0, {"Pelvis": (0, -5, 10), "Thigh.L": (-8, -8, 0)}), (0.06, 0, -0.04)),
            (0.46, g0, (0, 0, -0.02)),
        ]),
        "CircleR": (False, [
            (0.00, g0, (0, 0, -0.02)),
            (0.20, merge_pose(g0, {"Pelvis": (0, 5, -10), "Thigh.R": (-8, 8, 0)}), (-0.06, 0, -0.04)),
            (0.46, g0, (0, 0, -0.02)),
        ]),
        "BackDash": (False, [
            (0.00, g0, (0, 0, -0.02)),
            (0.14, merge_pose(g0, {"Spine2": (10, 0, 0), "Thigh.L": (10, 0, 0), "Thigh.R": (10, 0, 0)}), (0, 0.14, -0.06)),
            (0.40, g0, (0, 0, -0.02)),
        ]),
        "PivotL": (False, [
            (0.00, g0, (0, 0, -0.02)),
            (0.18, merge_pose(g0, {"Pelvis": (0, 0, 26), "Spine2": (0, 0, 14)}), (0.04, -0.03, -0.03)),
            (0.44, g0, (0, 0, -0.02)),
        ]),
        "PivotR": (False, [
            (0.00, g0, (0, 0, -0.02)),
            (0.18, merge_pose(g0, {"Pelvis": (0, 0, -26), "Spine2": (0, 0, -14)}), (-0.04, -0.03, -0.03)),
            (0.44, g0, (0, 0, -0.02)),
        ]),
        "CutIn": (False, [
            (0.00, g0, (0, 0, -0.02)),
            (0.16, merge_pose(g0, {"Pelvis": (0, 0, 18), "Spine2": (-6, 0, 12), "Thigh.L": (-14, 0, 0)}), (0.05, -0.09, -0.05)),
            (0.40, g0, (0, 0, -0.02)),
        ]),
        # Realistic Jab: left shoulder snaps forward, elbow extends straight, right glove glued to jaw.
        "Jab": (False, [
            (0.00, g0, (0, 0, -0.02)),
            (0.11, merge_pose(g0, {
                "Pelvis": (0, 0, -10), "Spine2": (-4, 0, -16),
                "Clavicle.L": (0, 0, -14), "UpperArm.L": (-46, -12, 16), "Forearm.L": (84, -8, -10),
                "Hand.L": (0, 24, 0),
            }), (0, -0.07, -0.03)),
            (0.36, g0, (0, 0, -0.02)),
        ]),
        # Explosive Cross: rear hip pivots through, right arm drives straight down the pipe!
        "Cross": (False, [
            (0.00, g0, (0, 0, -0.02)),
            (0.09, merge_pose(g0, {"Pelvis": (0, 0, -10), "Spine2": (2, 0, -12)}), (0, 0.02, -0.04)),
            (0.20, merge_pose(g0, {
                "Pelvis": (0, 0, 26), "Spine": (-4, 0, 14), "Spine2": (-6, 0, 22),
                "Clavicle.R": (0, 0, 16), "UpperArm.R": (-54, 14, -18), "Forearm.R": (96, 10, 12),
                "Hand.R": (0, -24, 0),
                "UpperArm.L": (8, 6, 0), "Forearm.L": (-16, 0, 0),
            }), (0, -0.10, -0.05)),
            (0.46, g0, (0, 0, -0.02)),
        ]),
        # HookL: tight horizontal 90-degree arc with hip rotation.
        "HookL": (False, [
            (0.00, g0, (0, 0, -0.02)),
            (0.10, merge_pose(g0, {"Pelvis": (0, 0, 10), "Spine2": (0, 0, 14), "UpperArm.L": (-10, -18, 22)}), (0, -0.02, -0.04)),
            (0.22, merge_pose(g0, {
                "Pelvis": (0, 0, -24), "Spine2": (-4, 0, -26),
                "UpperArm.L": (-36, -42, 46), "Forearm.L": (12, 22, -74),
            }), (0, -0.06, -0.04)),
            (0.46, g0, (0, 0, -0.02)),
        ]),
        # HookR: rear hook with sharp waist rotation.
        "HookR": (False, [
            (0.00, g0, (0, 0, -0.02)),
            (0.10, merge_pose(g0, {"Pelvis": (0, 0, -10), "Spine2": (0, 0, -14), "UpperArm.R": (-10, 18, -22)}), (0, -0.02, -0.04)),
            (0.22, merge_pose(g0, {
                "Pelvis": (0, 0, 26), "Spine2": (-4, 0, 28),
                "UpperArm.R": (-36, 42, -46), "Forearm.R": (12, -22, 74),
            }), (0, -0.06, -0.04)),
            (0.46, g0, (0, 0, -0.02)),
        ]),
        # Uppercut: dip legs then drive upward through the chin.
        "Uppercut": (False, [
            (0.00, g0, (0, 0, -0.02)),
            (0.13, merge_pose(g0, {
                "Spine2": (8, 0, -14), "Thigh.L": (-14, 0, 0), "Calf.L": (18, 0, 0),
                "UpperArm.R": (26, 8, -10), "Forearm.R": (10, 0, 0),
            }), (0, -0.02, -0.13)),
            (0.26, merge_pose(g0, {
                "Pelvis": (0, 0, 18), "Spine2": (-12, 0, 16),
                "UpperArm.R": (-62, 16, 0), "Forearm.R": (-10, 0, 0),
            }), (0, -0.08, 0.02)),
            (0.50, g0, (0, 0, -0.02)),
        ]),
        # BodyShot: crouch level-change + digging hook to ribs.
        "BodyShot": (False, [
            (0.00, g0, (0, 0, -0.02)),
            (0.13, merge_pose(g0, {"Spine": (-12, 0, 12), "Spine2": (-10, 0, 12)}), (0, -0.04, -0.14)),
            (0.25, merge_pose(g0, {
                "Pelvis": (0, 0, -18), "Spine": (-12, 0, -14), "Spine2": (-10, 0, -18),
                "UpperArm.L": (-18, -28, 30), "Forearm.L": (24, 18, -46),
            }), (0, -0.08, -0.14)),
            (0.46, g0, (0, 0, -0.02)),
        ]),
        # GuardHi: tight peek-a-boo shell in front of brow/temples.
        "GuardHi": (False, [
            (0.00, g0, (0, 0, -0.02)),
            (0.12, merge_pose(g0, {
                "Spine2": (-6, 0, 0), "Head": (12, 0, 0),
                "UpperArm.L": (-26, 12, -16), "Forearm.L": (-16, 0, -16),
                "UpperArm.R": (-26, -12, 16), "Forearm.R": (-16, 0, 16),
            }), (0, 0, -0.04)),
            (0.32, g0, (0, 0, -0.02)),
        ]),
        # GuardLo: elbows clamped down over ribs/solar plexus.
        "GuardLo": (False, [
            (0.00, g0, (0, 0, -0.02)),
            (0.12, merge_pose(g0, {
                "Spine": (-12, 0, 0), "Spine2": (-10, 0, 0),
                "UpperArm.L": (18, 12, -8), "Forearm.L": (12, 0, 0),
                "UpperArm.R": (18, -12, 8), "Forearm.R": (12, 0, 0),
            }), (0, -0.02, -0.08)),
            (0.32, g0, (0, 0, -0.02)),
        ]),
        # Slips: crisp head/torso slip off centerline, hands glued high.
        "SlipL": (False, [
            (0.00, g0, (0, 0, -0.02)),
            (0.14, merge_pose(g0, {"Spine": (0, 14, 10), "Spine2": (-4, 16, 12), "Head": (0, 8, 0)}), (0.14, -0.02, -0.07)),
            (0.35, g0, (0, 0, -0.02)),
        ]),
        "SlipR": (False, [
            (0.00, g0, (0, 0, -0.02)),
            (0.14, merge_pose(g0, {"Spine": (0, -14, -10), "Spine2": (-4, -16, -12), "Head": (0, -8, 0)}), (-0.14, -0.02, -0.07)),
            (0.35, g0, (0, 0, -0.02)),
        ]),
        # Duck: deep knee/hip bend dropping head cleanly under hooks.
        "Duck": (False, [
            (0.00, g0, (0, 0, -0.02)),
            (0.14, merge_pose(g0, {
                "Spine": (-18, 0, 0), "Spine2": (-16, 0, 0),
                "Thigh.L": (-46, 0, 0), "Calf.L": (64, 0, 0),
                "Thigh.R": (-46, 0, 0), "Calf.R": (64, 0, 0),
            }), (0, -0.03, -0.34)),
            (0.36, g0, (0, 0, -0.02)),
        ]),
        "Feint": (False, [
            (0.00, g0, (0, 0, -0.02)),
            (0.10, merge_pose(g0, {"Spine2": (-6, 0, -14), "Clavicle.L": (0, 0, -12), "UpperArm.L": (-20, 0, 10)}), (0, -0.04, -0.04)),
            (0.28, g0, (0, 0, -0.02)),
        ]),
        "Windup": (False, [
            (0.00, g0, (0, 0, -0.02)),
            (0.20, merge_pose(g0, {"Pelvis": (0, 0, -22), "Spine2": (6, 0, -24), "UpperArm.R": (16, 16, -18)}), (0, 0.04, -0.06)),
            (0.45, merge_pose(g0, {"Pelvis": (0, 0, -22), "Spine2": (6, 0, -24), "UpperArm.R": (16, 16, -18)}), (0, 0.04, -0.06)),
        ]),
        "Hitstun": (False, [
            (0.00, g0, (0, 0, -0.02)),
            (0.09, merge_pose(g0, {"Spine": (12, 0, 0), "Spine2": (18, 6, 8), "Neck": (14, 0, 0), "Head": (18, 0, 10)}), (0, 0.09, -0.02)),
            (0.38, g0, (0, 0, -0.02)),
        ]),
        "Knockdown": (False, [
            (0.00, g0, (0, 0, -0.02)),
            (0.22, merge_pose(g0, {"Spine2": (24, 0, 0), "Head": (24, 0, 0)}), (0, 0.14, -0.08)),
            (0.58, merge_pose(g0, {"Pelvis": (48, 0, 0), "Spine": (18, 0, 0), "Thigh.L": (-36, 0, 0), "Calf.L": (56, 0, 0)}), (0, 0.36, -0.46)),
            (0.95, merge_pose(g0, {"Pelvis": (84, 0, 0), "Spine": (10, 0, 0), "Thigh.L": (-20, 0, 0), "Calf.L": (28, 0, 0)}), (0, 0.62, -0.82)),
        ]),
    }


def red_moves():
    # Atom starts already posed in his orthodox boxing guard!
    # So rest pose (all zeros) IS his natural guard stance.
    g0 = {}
    return {
        "Idle": (True, [
            (0.00, g0, (0, 0, 0)),
            (0.30, {"Spine2": (-4, 0, 4), "Thigh.L": (-6, 0, 0), "Calf.L": (8, 0, 0)}, (0, -0.01, -0.025)),
            (0.60, g0, (0, 0, 0)),
            (0.90, {"Spine2": (3, 0, -4), "Thigh.R": (-6, 0, 0), "Calf.R": (8, 0, 0)}, (0, 0.01, -0.02)),
            (1.20, g0, (0, 0, 0)),
        ]),
        "StepIn": (False, [(0.00, g0, (0,0,0)), (0.18, {"Spine2": (-8,0,0), "Thigh.L": (-14,0,0), "Calf.L": (12,0,0)}, (0,-0.08,-0.02)), (0.42, g0, (0,0,0))]),
        "StepOut": (False, [(0.00, g0, (0,0,0)), (0.18, {"Spine2": (8,0,0), "Thigh.R": (12,0,0)}, (0,0.08,-0.02)), (0.42, g0, (0,0,0))]),
        "CircleL": (False, [(0.00, g0, (0,0,0)), (0.20, {"Pelvis": (0,-6,10)}, (0.06,0,-0.02)), (0.46, g0, (0,0,0))]),
        "CircleR": (False, [(0.00, g0, (0,0,0)), (0.20, {"Pelvis": (0,6,-10)}, (-0.06,0,-0.02)), (0.46, g0, (0,0,0))]),
        "BackDash": (False, [(0.00, g0, (0,0,0)), (0.14, {"Spine2": (12,0,0)}, (0,0.14,-0.04)), (0.40, g0, (0,0,0))]),
        "PivotL": (False, [(0.00, g0, (0,0,0)), (0.18, {"Pelvis": (0,0,26), "Spine2": (0,0,14)}, (0.04,-0.02,-0.02)), (0.44, g0, (0,0,0))]),
        "PivotR": (False, [(0.00, g0, (0,0,0)), (0.18, {"Pelvis": (0,0,-26), "Spine2": (0,0,-14)}, (-0.04,-0.02,-0.02)), (0.44, g0, (0,0,0))]),
        "CutIn": (False, [(0.00, g0, (0,0,0)), (0.16, {"Pelvis": (0,0,18), "Spine2": (-8,0,12)}, (0.04,-0.08,-0.03)), (0.40, g0, (0,0,0))]),
        # Atom's forearms point UP (+Z), so POSITIVE +X bends them forward (-Y)!
        "Jab": (False, [
            (0.00, g0, (0,0,0)),
            (0.11, {"Spine2": (-6,0,-14), "UpperArm.L": (-42,0,10), "Forearm.L": (86,0,6)}, (0,-0.07,-0.01)),
            (0.36, g0, (0,0,0)),
        ]),
        "Cross": (False, [
            (0.00, g0, (0,0,0)),
            (0.09, {"Pelvis": (0,0,-6), "Spine2": (2,0,-8)}, (0,0.02,-0.02)),
            (0.20, {"Pelvis": (0,0,14), "Spine2": (-6,0,14), "UpperArm.R": (-48,0,16), "Forearm.R": (72,0,8)}, (0,-0.09,-0.03)),
            (0.46, g0, (0,0,0)),
        ]),
        "HookL": (False, [
            (0.00, g0, (0,0,0)),
            (0.10, {"Spine2": (0,0,10), "UpperArm.L": (-14,-10,16)}, (0,-0.02,-0.02)),
            (0.22, {"Pelvis": (0,0,-14), "Spine2": (-6,0,-16), "UpperArm.L": (-48,-16,32), "Forearm.L": (42,10,-28)}, (0,-0.06,-0.02)),
            (0.46, g0, (0,0,0)),
        ]),
        "HookR": (False, [
            (0.00, g0, (0,0,0)),
            (0.10, {"Spine2": (0,0,-10), "UpperArm.R": (-14,10,-16)}, (0,-0.02,-0.02)),
            (0.22, {"Pelvis": (0,0,16), "Spine2": (-6,0,18), "UpperArm.R": (-54,14,-18), "Forearm.R": (72,-10,36)}, (0,-0.06,-0.02)),
            (0.46, g0, (0,0,0)),
        ]),
        "Uppercut": (False, [
            (0.00, g0, (0,0,0)),
            (0.13, {"Spine2": (8,0,-10), "UpperArm.R": (16,0,0)}, (0,-0.02,-0.10)),
            (0.26, {"Pelvis": (0,0,12), "Spine2": (-12,0,12), "UpperArm.R": (-42,8,10), "Forearm.R": (58,0,0)}, (0,-0.07,0.02)),
            (0.50, g0, (0,0,0)),
        ]),
        "BodyShot": (False, [
            (0.00, g0, (0,0,0)),
            (0.13, {"Spine": (-12,0,10), "Spine2": (-10,0,10)}, (0,-0.04,-0.12)),
            (0.25, {"Pelvis": (0,0,-16), "Spine": (-12,0,-14), "UpperArm.L": (-24,-20,24), "Forearm.L": (22,10,-32)}, (0,-0.07,-0.12)),
            (0.46, g0, (0,0,0)),
        ]),
        "GuardHi": (False, [
            (0.00, g0, (0,0,0)),
            (0.12, {"Head": (12,0,0), "UpperArm.L": (-22,12,-14), "Forearm.L": (-18,0,0), "UpperArm.R": (-22,-12,14), "Forearm.R": (-18,0,0)}, (0,0,-0.03)),
            (0.32, g0, (0,0,0)),
        ]),
        "GuardLo": (False, [
            (0.00, g0, (0,0,0)),
            (0.12, {"Spine": (-12,0,0), "Spine2": (-10,0,0), "UpperArm.L": (20,10,0), "UpperArm.R": (20,-10,0)}, (0,-0.02,-0.07)),
            (0.32, g0, (0,0,0)),
        ]),
        "SlipL": (False, [(0.00, g0, (0,0,0)), (0.14, {"Spine": (0,14,10), "Spine2": (-4,16,12)}, (0.13,-0.02,-0.06)), (0.35, g0, (0,0,0))]),
        "SlipR": (False, [(0.00, g0, (0,0,0)), (0.14, {"Spine": (0,-14,-10), "Spine2": (-4,-16,-12)}, (-0.13,-0.02,-0.06)), (0.35, g0, (0,0,0))]),
        "Duck": (False, [(0.00, g0, (0,0,0)), (0.14, {"Spine": (-18,0,0), "Spine2": (-16,0,0), "Thigh.L": (-42,0,0), "Calf.L": (58,0,0), "Thigh.R": (-42,0,0), "Calf.R": (58,0,0)}, (0,-0.02,-0.30)), (0.36, g0, (0,0,0))]),
        "Feint": (False, [(0.00, g0, (0,0,0)), (0.10, {"Spine2": (-6,0,-14), "UpperArm.L": (-18,0,8)}, (0,-0.04,-0.02)), (0.28, g0, (0,0,0))]),
        "Windup": (False, [(0.00, g0, (0,0,0)), (0.20, {"Pelvis": (0,0,-20), "Spine2": (6,0,-22), "UpperArm.R": (16,14,-14)}, (0,0.04,-0.04)), (0.45, {"Pelvis": (0,0,-20), "Spine2": (6,0,-22), "UpperArm.R": (16,14,-14)}, (0,0.04,-0.04))]),
        "Hitstun": (False, [(0.00, g0, (0,0,0)), (0.09, {"Spine": (12,0,0), "Spine2": (18,6,8), "Neck": (14,0,0), "Head": (18,0,10)}, (0,0.09,-0.02)), (0.38, g0, (0,0,0))]),
        "Knockdown": (False, [
            (0.00, g0, (0,0,0)),
            (0.22, {"Spine2": (22,0,0), "Head": (24,0,0)}, (0,0.14,-0.08)),
            (0.58, {"Pelvis": (48,0,0), "Spine": (16,0,0), "Thigh.L": (-34,0,0), "Calf.L": (52,0,0)}, (0,0.36,-0.44)),
            (0.95, {"Pelvis": (84,0,0), "Spine": (10,0,0), "Thigh.L": (-18,0,0), "Calf.L": (26,0,0)}, (0,0.62,-0.80)),
        ]),
    }


def make_action(name):
    action = bpy.data.actions.new(name)
    if hasattr(action, "slots"):
        slot = action.slots.new(id_type="OBJECT", name="Rig")
        layer = action.layers.new("Layer")
        layer.strips.new(type="KEYFRAME")
        return action, slot
    return action, None


def author_actions(arm, moves):
    bpy.ops.object.select_all(action="DESELECT")
    arm.select_set(True)
    bpy.context.view_layer.objects.active = arm
    bpy.ops.object.mode_set(mode="POSE")

    for move_name, (_loop, keys) in moves.items():
        action, slot = make_action(move_name)
        arm.animation_data_create()
        arm.animation_data.action = action
        if slot is not None:
            arm.animation_data.action_slot = slot

        for t_sec, rot_map, root_off in keys:
            frame = int(round(t_sec * FPS))
            apply_world_euler_pose(arm, rot_map, root_off)
            for pb in arm.pose.bones:
                pb.keyframe_insert("rotation_quaternion", frame=frame, group=pb.name)
                if pb.parent is None:
                    pb.keyframe_insert("location", frame=frame, group=pb.name)
        action.use_fake_user = True

    bpy.ops.object.mode_set(mode="OBJECT")


def export_fbx(arm, meshes, out_path):
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    bpy.ops.object.select_all(action="DESELECT")
    arm.select_set(True)
    for m in meshes:
        m.select_set(True)
    bpy.context.view_layer.objects.active = arm

    wanted = dict(
        filepath=out_path,
        use_selection=True,
        object_types={"ARMATURE", "MESH"},
        apply_unit_scale=True,
        global_scale=1.0,
        apply_scale_options="FBX_SCALE_UNITS",
        axis_forward="-Z",
        axis_up="Y",
        use_mesh_modifiers=True,
        mesh_smooth_type="OFF",
        add_leaf_bones=False,
        primary_bone_axis="Y",
        secondary_bone_axis="X",
        bake_anim=True,
        bake_anim_use_all_bones=True,
        bake_anim_use_nla_strips=False,
        bake_anim_use_all_actions=True,
        bake_anim_force_startend_keying=True,
        bake_anim_step=1.0,
        path_mode="COPY",
        embed_textures=False,
    )
    avail = set(bpy.ops.export_scene.fbx.get_rna_type().properties.keys())
    wanted = {k: v for k, v in wanted.items() if k in avail}
    bpy.ops.export_scene.fbx(**wanted)
    print("EXPORTED", out_path, os.path.getsize(out_path))


def render_previews(arm, outdir, tag):
    os.makedirs(outdir, exist_ok=True)
    scn = bpy.context.scene
    cam_data = bpy.data.cameras.new("preview_cam")
    cam = bpy.data.objects.new("preview_cam", cam_data)
    scn.collection.objects.link(cam)
    cam.location = Vector((1.8, -3.2, 1.35))
    cam.rotation_euler = (Vector((0, 0, 0.95)) - cam.location).to_track_quat("-Z", "Y").to_euler()
    cam_data.lens = 50
    scn.camera = cam

    sun_data = bpy.data.lights.new("preview_sun", "SUN")
    sun_data.energy = 3.5
    sun = bpy.data.objects.new("preview_sun", sun_data)
    sun.rotation_euler = (0.7, 0.3, 0.4)
    scn.collection.objects.link(sun)

    scn.render.engine = "BLENDER_WORKBENCH"
    scn.render.resolution_x = 480
    scn.render.resolution_y = 640
    scn.display.shading.light = "STUDIO"
    scn.display.shading.color_type = "TEXTURE"

    for act_name in ["Idle", "Jab", "Cross", "HookL", "GuardHi", "Duck", "Knockdown"]:
        action = bpy.data.actions.get(act_name)
        if action is None:
            continue
        arm.animation_data.action = action
        if hasattr(arm.animation_data, "action_slot") and len(action.slots):
            arm.animation_data.action_slot = action.slots[0]
        # Sample peak mid-frame
        scn.frame_set(6 if act_name not in ("Idle", "Knockdown") else (0 if act_name == "Idle" else 28))
        bpy.context.view_layer.update()
        scn.render.filepath = os.path.join(outdir, f"{tag}_{act_name}.png")
        bpy.ops.render.render(write_still=True)

    if tag == "blue":
        action = bpy.data.actions.get("Idle")
        if action is not None:
            arm.animation_data.action = action
            if hasattr(arm.animation_data, "action_slot") and len(action.slots):
                arm.animation_data.action_slot = action.slots[0]
            scn.frame_set(0)
            bpy.context.view_layer.update()
            cam.location = Vector((1.05, -0.55, 1.32))
            cam.rotation_euler = (Vector((0.18, -0.18, 1.26)) - cam.location).to_track_quat("-Z", "Y").to_euler()
            scn.render.filepath = os.path.join(outdir, "blue_arm_closeup.png")
            bpy.ops.render.render(write_still=True)


def build_blue(obj_path, tex_src, _tex_dst, out_fbx, preview_dir):
    clear_scene()
    bpy.ops.wm.obj_import(filepath=obj_path)
    for o in list(bpy.data.objects):
        if o.type != "MESH" or o.name == "Cube":
            bpy.data.objects.remove(o, do_unlink=True)
    ob = next(o for o in bpy.data.objects if o.type == "MESH")
    normalize_mesh_upright(ob, TARGET_HEIGHT)

    # Keep the boxer's original texture (red boxing gloves) untouched.
    for img in bpy.data.images:
        if os.path.exists(tex_src):
            img.filepath = tex_src
            img.reload()

    arm = build_armature("Rig", BLUE_JOINTS)
    bind_clean_weights(ob, arm, is_blue=True)
    body_ob, head_ob = split_blue_head(ob, arm)
    author_actions(arm, blue_moves())
    export_fbx(arm, [body_ob, head_ob], out_fbx)
    render_previews(arm, preview_dir, "blue")


def build_red(obj_path, out_fbx, preview_dir):
    clear_scene()
    bpy.ops.wm.obj_import(filepath=obj_path)
    meshes = [o for o in bpy.data.objects if o.type == "MESH"]
    if len(meshes) > 1:
        bpy.ops.object.select_all(action="DESELECT")
        for m in meshes:
            m.select_set(True)
        bpy.context.view_layer.objects.active = meshes[0]
        bpy.ops.object.join()
    ob = next(o for o in bpy.data.objects if o.type == "MESH")
    ob.name = "AtomBody"
    normalize_mesh_upright(ob, TARGET_HEIGHT)

    arm = build_armature("Rig", RED_JOINTS)
    bind_clean_weights(ob, arm, is_blue=False)
    author_actions(arm, red_moves())
    export_fbx(arm, [ob], out_fbx)
    render_previews(arm, preview_dir, "red")


def main():
    argv = sys.argv
    args = argv[argv.index("--") + 1:]
    blue_obj, tex_src, tex_dst, blue_fbx, red_obj, red_fbx, preview_dir = [
        os.path.abspath(value) for value in args[:7]
    ]
    build_blue(blue_obj, tex_src, tex_dst, blue_fbx, preview_dir)
    build_red(red_obj, red_fbx, preview_dir)


if __name__ == "__main__":
    main()
