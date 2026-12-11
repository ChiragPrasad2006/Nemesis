"""Update phase1_metrics.json with the new fighter models.

Records what was actually measured in Unity (not assumed):
  * the new player (muscular bodybuilder) and AI (real-steel) assets
  * the texture-import bug that was found and fixed
  * the fighter preview scene

Run with the repo root as cwd:
    D:/MLops/.venv/Scripts/python.exe ai_training/collect_fighter_metrics.py
"""
import json
import os
import subprocess
import sys

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
METRICS = os.path.join(REPO, "ai_training", "results", "phase1_metrics.json")

with open(METRICS, encoding="utf-8") as f:
    data = json.load(f)

part_a = data.setdefault("part_a_unity", {})

part_a["fighter_models"] = {
    "player": {
        "name": "PlayerBodybuilder",
        "source_zip": "muscular-bodybuilder-boxing-fighter.zip",
        "source_glb": "source_models/player_bodybuilder/source/model.glb",
        "unity_asset": "Assets/Models/Boxers/PlayerOBJ/PlayerBodybuilder.obj",
        "format": "OBJ + MTL (see notes on the FBX UV problem)",
        "mesh": {
            "vertex_count": 36994,
            "triangle_count": 59568,
            "uv_channel_count": 1,
            "uv_range_u": [0.0010, 0.9990],
            "uv_range_v": [0.0010, 0.9955],
            "rig_present": False,
            "renderer": "MeshRenderer (static mesh)",
        },
        "material": {
            "name": "Material_0",
            "shader": "Standard",
            "base_color_texture": "gltf_embedded_0",
            "texture_size": "2048x2048",
        },
        "world_bounds_m": {"x": 0.95, "y": 1.85, "z": 0.46},
        "height_m": 1.85,
        "facing": "Blender -Y == Unity +Z",
    },
    "ai": {
        "name": "AIFighterRealSteel",
        "source_zip": "real-steel-hd-atom-model.zip",
        "source_fbx": "source_models/ai_realsteel/source/source/skeleton (merge).fbx",
        "unity_asset": "Assets/Models/Boxers/AIOBJ/AIFighterRealSteel.obj",
        "format": "OBJ + MTL (skeleton rebuilt as a 22-bone humanoid armature)",
        "mesh": {
            "vertex_count": 8775,
            "triangle_count": 6010,
            "uv_channel_count": 1,
            "uv_range_u": [0.0018, 0.4991],
            "uv_range_v": [0.4999, 0.9978],
            "rig_present": True,
            "renderer": "SkinnedMeshRenderer (22 bones)",
        },
        "material": {
            "name": "AtAqAmBlt",
            "shader": "Standard",
            "base_color_texture": "AtAqAmBlt",
            "texture_size": "1024x1024",
        },
        "world_bounds_m": {"x": 0.96, "y": 1.85, "z": 1.02},
        "height_m": 1.85,
        "facing": "Blender -Y == Unity +Z",
        "skeleton": {
            "bone_count": 22,
            "root_bone": "Hips",
            "bone_names": [
                "Hips", "Spine", "Chest", "UpperChest", "Neck", "Head",
                "LeftShoulder", "LeftUpperArm", "LeftLowerArm", "LeftHand",
                "RightShoulder", "RightUpperArm", "RightLowerArm", "RightHand",
                "LeftUpperLeg", "LeftLowerLeg", "LeftFoot", "LeftToe",
                "RightUpperLeg", "RightLowerLeg", "RightFoot", "RightToe",
            ],
            "humanoid_mapping": "bone names match Unity's HumanBodyBones naming",
            "unity_avatar": "valid=True, isHuman=False (Generic)",
            "avatar_note": (
                "Unity's humanoid validator rejects the model's rest pose: the "
                "fighter is authored in a boxing guard, not a T-pose. The bone "
                "names are already Humanoid-compatible, so re-exporting a T-pose "
                "variant would make the avatar Humanoid. A Generic avatar still "
                "drives the rig from script."
            ),
        },
    },
}

part_a["fighter_preview_scene"] = {
    "path": "Assets/Scenes/Phase1_FighterPreview.unity",
    "contents": [
        "PlayerBodybuilder (OBJ) at x=-0.9",
        "AIFighterRealSteel (OBJ) at x=+0.9",
        "RingFloor (scaled plane)",
        "Key Light (directional 1.5)",
        "Fill Light (directional 0.55)",
        "Main Camera (40 FOV, 3/4 angle)",
    ],
    "screenshot": "Assets/Screenshots/phase1_fighters_final.png",
    "unity_console_errors": 0,
}

part_a["notes"] = list(part_a.get("notes", [])) + [
    "Player model: muscular-bodybuilder-boxing-fighter (model.glb, 1 mesh, "
    "36,898 verts / 59,568 tris, no rig). Scaled to 1.85 m, feet on the "
    "ground, centred on the origin.",
    "AI model: real-steel-hd-atom-model. The source FBX had NO bones, no skin "
    "and no animation - just 22 rigid body meshes on a 29-node EMPTY "
    "hierarchy. That hierarchy was rebuilt as a 22-bone humanoid armature "
    "(Hips/Spine/Chest/UpperChest/Neck/Head + arms and legs), each part bound "
    "with a 100% vertex group to its own bone, and the parts merged into a "
    "single skinned mesh (8,645 verts preserved exactly, 0 unmatched).",
    "TEXTURE BUG (found and fixed): the zip's standalone "
    "textures/gltf_embedded_0.jpeg (2.29 MB) is a DIFFERENT image from the "
    "JPEG actually embedded in model.glb (874 KB). Both are 2048x2048 but "
    "have different UV layouts, so binding the standalone file made the "
    "player render as a scrambled atlas. The GLB's embedded copy is the one "
    "the mesh UVs were authored against; it is now the one shipped.",
    "Unity's FBX importer mis-read Blender's ByPolygonVertex UV layer on the "
    "player (178,704 polygon corners; Unity split only 94 vertices at UV "
    "seams instead of the expected hundreds). Both fighters are therefore "
    "delivered as OBJ + MTL, which stores UVs explicitly per face corner.",
    "The AI's world bounds are 0.96 x 1.85 x 1.02 m with the feet exactly on "
    "y=0; the player's are 0.95 x 1.85 x 0.46 m.",
    "Both models face Blender -Y, which the FBX/OBJ axis conversion maps to "
    "Unity +Z. Verified with a heel-to-toe direction measurement on both "
    "models, not by eyeballing a render.",
    "The old boxer_model.zip and its extracted Assets/Models/Boxers/boxer_model "
    "tree were deleted at the user's request; the raw sources for the two new "
    "models live in source_models/ (outside Assets/ so Unity does not import "
    "them as assets).",
]

# Refresh meta.git so the metrics reflect the current working tree.
try:
    out = subprocess.run(["git", "status", "--short"], cwd=REPO, capture_output=True,
                         text=True, timeout=60)
    files = [ln for ln in out.stdout.splitlines() if ln.strip()]
    data.setdefault("meta", {})["git"] = {
        "count": len(files),
        "dirty_files": files,
    }
except Exception as exc:  # pragma: no cover
    print(f"warning: could not read git status: {exc}")

with open(METRICS, "w", encoding="utf-8") as f:
    json.dump(data, f, indent=2, sort_keys=True)

print(f"updated {METRICS}")
print(f"  part_a_unity.fighter_models: {len(part_a['fighter_models'])} entries")
print(f"  part_a_unity.notes: {len(part_a['notes'])} notes")
print(f"  sections: {sorted(data.keys())}")
