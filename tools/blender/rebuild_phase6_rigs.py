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
WRIST_Z = 1.02
MAX_FOREARM_ROLL = math.radians(25)
# Quaternion component curves can overshoot between keys (notably HookR).
KEY_ROLL_LIMIT = MAX_FOREARM_ROLL - math.radians(1)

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
    "UpperArm.L": ((0.25,  0.08, 1.44), (0.40,  0.065, 1.18)),
    "Forearm.L":  ((0.40,  0.065, 1.18), (0.397, -0.083, WRIST_Z)),
    "Hand.L":     ((0.397, -0.083, WRIST_Z), (0.36, -0.15, 0.83)),
    "Clavicle.R": ((-0.06, 0.04, 1.43), (-0.25, 0.08, 1.44)),
    "UpperArm.R": ((-0.25, 0.08, 1.44), (-0.40, 0.065, 1.18)),
    "Forearm.R":  ((-0.40, 0.065, 1.18), (-0.397,-0.083, WRIST_Z)),
    "Hand.R":     ((-0.397,-0.083, WRIST_Z), (-0.36,-0.15, 0.83)),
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
    "Clavicle.R": ((-0.06, 0.03, 1.42), (-0.29, 0.25, 1.42)),
    "UpperArm.R": ((-0.29, 0.25, 1.42), (-0.37, 0.18, 1.17)),
    "Forearm.R":  ((-0.37, 0.18, 1.17), (-0.32, 0.00, 1.38)),
    "Hand.R":     ((-0.32, 0.00, 1.38), (-0.32,-0.14, 1.41)),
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


def bind_metal_panels(mesh, co, dists, idx):
    # The OBJ splits faces at UV/normal seams. Join their indices for weighting
    # only, keeping the actual normals and UVs intact.
    parent = list(range(len(co)))

    def root(i):
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    seams = {}
    for i, point in enumerate(np.round(co, 5)):
        parent[i] = root(seams.setdefault(tuple(point), i))
    for edge in mesh.edges:
        a, b = edge.vertices
        parent[root(a)] = root(b)
    parts = {}
    for i in range(len(co)):
        parts.setdefault(root(i), []).append(i)

    weights = np.zeros_like(dists)
    for ids in parts.values():
        x, y, z = co[ids].mean(axis=0)
        side = ".L" if x > 0 else ".R"
        # Keep the breastplate, face and gauntlets together across joint lines.
        if z > 1.55 and abs(x) < .155:
            bone = idx["Head"]
        elif z > 1.25 and ((x > .08 and y < -.32) or (x < -.18 and y < -.055)):
            bone = idx["Hand" + side]
        elif abs(x) > .21 and z > 1.05:
            # The rear elbow folds toward the chest. Its front and back
            # plates overlap in Z, but lie on opposite sides of the hinge.
            front = y < (-.155 if x > 0 else .205)
            bone = idx[("Forearm" if front and z > 1.145 else "UpperArm") + side]
        elif 1.10 < z < 1.53 and abs(x) < .21:
            bone = idx["Spine2"]
        else:
            bone = int(np.argmin(dists[ids].mean(axis=0)))
        weights[ids, bone] = 1
    print("Rigid metal panels:", len(parts))
    return weights


def smoothstep(t):
    t = np.clip(t, 0, 1)
    return t * t * (3 - 2 * t)


def blend_blue_arm(w, co, idx, side, mask):
    # Measure along the bent limb, rather than by distance to the nearest
    # bone. On the inside of the elbow both bones can be equally close.
    elbow, wrist = map(np.array, BLUE_JOINTS["Forearm" + side])
    shoulder = np.array(BLUE_JOINTS["UpperArm" + side][0])
    axis = wrist - elbow
    bisector = axis / np.linalg.norm(axis) + (elbow - shoulder) / np.linalg.norm(elbow - shoulder)
    arm = mask & (co[:, 2] < 1.37)
    points = co[arm]
    distance = (points - elbow) @ (bisector / np.linalg.norm(bisector))
    flex = smoothstep((distance + .12) / .24)
    # Rigid glove up to the cuff, feathered into the skin over the distal
    # forearm. Unity's linear skinning needs this even with Blender volume preservation.
    from_wrist = (wrist - points) @ (axis / np.linalg.norm(axis))
    skin = smoothstep(from_wrist / .125) * smoothstep((points[:, 2] - WRIST_Z) / .065)
    w[arm] = 0
    w[arm, idx["UpperArm" + side]] = skin * (1 - flex)
    w[arm, idx["Forearm" + side]] = skin * flex
    w[arm, idx["Hand" + side]] = 1 - skin

    # Carry the shoulder rotation smoothly into the clavicle and chest.
    # A binary armpit gate stretches individual triangles by up to 30 cm.
    x, _, z = co.T
    lateral = x if side == ".L" else -x
    shoulder_band = (lateral > .125) & (z > 1.185)
    lateral, height = lateral[shoulder_band], z[shoulder_band]
    start = 1.185 + .11 * smoothstep((lateral - .235) / .08)
    shoulder_mix = smoothstep((height - start) / .07) * smoothstep((lateral - .125) / .055)
    upper = smoothstep((lateral - .16) / .135) * smoothstep((1.58 - height) / .12)
    clavicle = smoothstep((height - 1.29) / .12) * smoothstep((lateral - .125) / .115)
    spine = smoothstep((height - 1.29) / .12)
    target = np.zeros_like(w[shoulder_band])
    target[:, idx["UpperArm" + side]] = upper
    target[:, idx["Clavicle" + side]] = (1 - upper) * clavicle
    target[:, idx["Spine2"]] = (1 - upper) * (1 - clavicle) * spine
    target[:, idx["Spine1"]] = (1 - upper) * (1 - clavicle) * (1 - spine)
    source = w[shoulder_band]
    source /= source.sum(axis=1, keepdims=True)
    w[shoulder_band] = source + shoulder_mix[:, None] * (target - source)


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

    if not is_blue:
        rigid = bind_metal_panels(mesh, co, dists, {name: i for i, name in enumerate(bone_names)})
        for i, name in enumerate(bone_names):
            indices = np.flatnonzero(rigid[:, i]).tolist()
            if indices:
                ob.vertex_groups.new(name=name).add(indices, 1.0, "REPLACE")
        attach_armature(ob, arm)
        return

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

    sigma = 0.095
    with np.errstate(divide="ignore"):
        w = np.exp(-((dists / sigma) ** 2)) / (np.maximum(dists, 1e-4) ** 2)
    zero_rows = w.sum(axis=1) < 1e-8
    if np.any(zero_rows):
        nearest = np.argmin(dists[zero_rows], axis=1)
        w[zero_rows, nearest] = 1.0
    blend_blue_arm(w, co, idx, ".L", is_arm_l)
    blend_blue_arm(w, co, idx, ".R", is_arm_r)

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

    attach_armature(ob, arm)


def attach_armature(ob, arm):
    bpy.ops.object.select_all(action="DESELECT")
    ob.select_set(True)
    arm.select_set(True)
    bpy.context.view_layer.objects.active = arm
    bpy.ops.object.parent_set(type="ARMATURE", keep_transform=True)
    for modifier in ob.modifiers:
        if modifier.type == "ARMATURE" and modifier.object == arm:
            modifier.use_deform_preserve_volume = True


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
def apply_world_euler_pose(arm, world_eulers_deg, root_offset=(0.0, 0.0, 0.0), blue=False):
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
        # Direction keys describe a limb in ring space. Correct the inherited
        # rotation by the shortest swing, retaining the natural forearm twist.
        target = world_eulers_deg.get("aim", {}).get(name)
        if target is not None:
            swing = bone_world_rot.col[1].rotation_difference(Vector(target).normalized())
            bone_world_rot = swing.to_matrix() @ bone_world_rot
        # Convert back to pose bone local rotation_quaternion
        if b.parent is None:
            pb.location = (b.matrix_local.inverted().to_3x3()) @ Vector(root_offset)
            rel_mat = rest_world_rot.inverted() @ bone_world_rot
        else:
            # Actually pb.matrix_basis = rest_local.inv * parent_desired.inv * desired
            rest_rel = parent_rest.inverted() @ rest_world_rot
            desired_rel = parent_rot.inverted() @ bone_world_rot
            rel_mat = rest_rel.inverted() @ desired_rel
        pb.rotation_quaternion = rel_mat.to_quaternion()
        if blue and name.startswith("Forearm."):
            # Transfer excess pronation to the shoulder about the upper arm's
            # own axis. Re-solve the swing to keep the wrist on its target.
            _, roll = pb.rotation_quaternion.to_swing_twist("Y")
            limited = max(-KEY_ROLL_LIMIT, min(KEY_ROLL_LIMIT, roll))
            if limited != roll:
                transfer = Quaternion((0, 1, 0), roll - limited)
                pb.parent.rotation_quaternion = pb.parent.rotation_quaternion @ transfer
                parent_rot = parent_rot @ transfer.to_matrix()
                desired_world_rot[b.parent.name] = parent_rot
                inherited = parent_rot @ rest_rel
                swing, _ = (inherited.inverted() @ bone_world_rot).to_quaternion().to_swing_twist("Y")
                pb.rotation_quaternion = swing @ Quaternion((0, 1, 0), limited)
                bone_world_rot = inherited @ pb.rotation_quaternion.to_matrix()
        desired_world_rot[name] = bone_world_rot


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
        "StepIn": (False, [(0.00, g0, (0,0,0)), (0.18, {"Spine2": (-8,0,0), "Thigh.L": (-14,0,0), "Calf.L": (12,0,0)}, (0,-0.08,-0.02)), (0.42, g0, (0,0,0))]),
        "StepOut": (False, [(0.00, g0, (0,0,0)), (0.18, {"Spine2": (8,0,0), "Thigh.R": (12,0,0)}, (0,0.08,-0.02)), (0.42, g0, (0,0,0))]),
        "CircleL": (False, [(0.00, g0, (0,0,0)), (0.20, {"Pelvis": (0,-6,10)}, (0.06,0,-0.02)), (0.46, g0, (0,0,0))]),
        "CircleR": (False, [(0.00, g0, (0,0,0)), (0.20, {"Pelvis": (0,6,-10)}, (-0.06,0,-0.02)), (0.46, g0, (0,0,0))]),
        "BackDash": (False, [(0.00, g0, (0,0,0)), (0.14, {"Spine2": (12,0,0)}, (0,0.14,-0.04)), (0.40, g0, (0,0,0))]),
        "PivotL": (False, [(0.00, g0, (0,0,0)), (0.18, {"Pelvis": (0,0,26), "Spine2": (0,0,14)}, (0.04,-0.02,-0.02)), (0.44, g0, (0,0,0))]),
        "PivotR": (False, [(0.00, g0, (0,0,0)), (0.18, {"Pelvis": (0,0,-26), "Spine2": (0,0,-14)}, (-0.04,-0.02,-0.02)), (0.44, g0, (0,0,0))]),
        "CutIn": (False, [(0.00, g0, (0,0,0)), (0.16, {"Pelvis": (0,0,18), "Spine2": (-8,0,12)}, (0.04,-0.08,-0.03)), (0.40, g0, (0,0,0))]),
        # Atom's forearms point UP (+Z), so POSITIVE +X bends them forward (-Y)!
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


def refine_boxing(moves, blue):
    base = blue_guard() if blue else {}
    rest = (0, 0, -.02 if blue else 0)
    neutral = (0, base, rest)
    # Short, quiet breathing cycle. Guard is a sustained pose, never a pump.
    moves["Idle"] = (True, [neutral, (1.1, merge_pose(base, {"Spine2": (1, 0, 0)}),
                                     (0, 0, rest[2] - .008)), (2.2, base, rest)])
    for name, low in (("GuardHi", False), ("GuardLo", True)):
        amount = 1 if blue else (.6 if low else 1.55)
        shell = merge_pose(base, {
            "Spine2": (-5 if low else -2, 0, 0), "Head": (4, 0, 0),
            "UpperArm.L": ((14 if low else -9)*amount, 5, -4),
            "UpperArm.R": ((14 if low else -9)*amount, -5, 4),
            "Forearm.L": ((6 if low else -8)*amount, 0, -3),
            "Forearm.R": ((6 if low else -8)*amount, 0, 3),
        })
        moves[name] = (False, [(0, shell, rest), (1, shell, rest)])

    def pose(t, side, turn, upper, fore, hand, drop=0, drive=.05):
        # Positive X is the lead side, negative Y is forward.
        suffix = ".L" if side == 1 else ".R"
        angles = merge_pose(base, {
            "Pelvis": (0, 0, turn*.40), "Spine2": (-drop*65, 0, turn*.60),
            "Thigh.L": (-drop*155, 0, 0), "Calf.L": (drop*235, 0, 0),
            "Thigh.R": (-drop*155, 0, 0), "Calf.R": (drop*235, 0, 0),
            "Head": (drop*40, 0, -turn*.55),
        })
        angles["aim"] = {bone + suffix: (side*x, y, z)
                         for bone, (x, y, z) in zip(("UpperArm", "Forearm", "Hand"), (upper, fore, hand))}
        return (t, angles, (0, -drive, rest[2] - drop))

    def punch(name, keys, recovery=.45):
        moves[name] = (False, [neutral, *keys, (recovery, base, rest)])

    straight = (-.13, -1, .12)
    punch("Jab", [pose(.13, 1, -16, (.06,-1,.05), straight, straight),
                  pose(.20, 1, -13, (.12,-1,-.16), (-.18,-1,.30), straight)], .38)
    punch("Cross", [(.075, merge_pose(base, {"Spine2": (0,0,-7)}), rest),
                    pose(.205, -1, 38, (.02,-1,.04), (-.22,-1,.09), straight, .015, .105)])
    for side, name in ((1, "HookL"), (-1, "HookR")):
        punch(name, [
            pose(.10, side, side*9, (.86,-.42,-.42), (-.25,-.78,.55), (-.3,-1,.3)),
            pose(.19, side, -side*20, (.67,-.75,.04), (-.72,-.68,.12), (-.8,-.6,.08)),
            pose(.265, side, -side*39, (.20,-1,.06), (-.96,-.35,.06), (-1,-.3,.04), .02, .075)])
    punch("BodyShot", [
        pose(.12, 1, 12, (.58,-.4,-.83), (-.2,-1,.04), (0,-1,0), .11),
        pose(.235, 1, -29, (.33,-.80,-.54), (-.5,-.86,-.14), (-.52,-.85,0), .14, .11)])
    punch("Uppercut", [
        pose(.115, -1, -12, (.2,-.36,-.94), (-.27,-.95,.12), (0,-.85,.46), .105),
        pose(.185, -1, 9, (.05,-.87,-.52), (-.19,-.66,.74), (-.18,-.5,.85), .06, .09),
        pose(.26, -1, 30, (0,-1,-.15), (-.18,-.33,.93), (-.15,-.18,.98), 0, .11)])
    return moves


def make_action(name):
    action = bpy.data.actions.new(name)
    if hasattr(action, "slots"):
        slot = action.slots.new(id_type="OBJECT", name="Rig")
        layer = action.layers.new("Layer")
        layer.strips.new(type="KEYFRAME")
        return action, slot
    return action, None


def author_actions(arm, moves, blue=False):
    bpy.context.scene.render.fps = FPS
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

        previous = {}
        for t_sec, rot_map, root_off in keys:
            frame = int(round(t_sec * FPS))
            apply_world_euler_pose(arm, rot_map, root_off, blue)
            for pb in arm.pose.bones:
                if pb.name in previous and pb.rotation_quaternion.dot(previous[pb.name]) < 0:
                    pb.rotation_quaternion.negate()
                previous[pb.name] = pb.rotation_quaternion.copy()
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

    for act_name in ["Idle", "Jab", "Cross", "HookL", "HookR", "BodyShot", "Uppercut", "GuardHi", "GuardLo", "Duck", "Knockdown"]:
        action = bpy.data.actions.get(act_name)
        if action is None:
            continue
        arm.animation_data.action = action
        if hasattr(arm.animation_data, "action_slot") and len(action.slots):
            arm.animation_data.action_slot = action.slots[0]
        # Sample peak mid-frame
        scn.frame_set({"Idle": 0, "Jab": 4, "Uppercut": 8, "BodyShot": 7, "Knockdown": 28}.get(act_name, 6))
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
    author_actions(arm, refine_boxing(blue_moves(), True), blue=True)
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
    author_actions(arm, refine_boxing(red_moves(), False))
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
