// Builds the Phase 6 .anim clips and AnimatorControllers for the three rigs:
//   RedAtom_Animator.controller   - RedAtom_Rigged.fbx actual bone hierarchy
//   BlueBoxer_Animator.controller - BlueBoxer_Rigged.fbx actual bone hierarchy
//   BlueFpp_Animator.controller   - BlueFppArms first-person boxing viewmodel
//
// Reads each FBX's actual Transform paths and rest localRotation/localPosition,
// then applies delta rotations relative to rest pose so meshes never collapse.
using System.Collections.Generic;
using System.IO;
using UnityEditor;
using UnityEditor.Animations;
using UnityEngine;

public static class Phase6AnimationBuilder
{
    public const string ClipFolder = "Assets/Animations/Boxers";
    public const string RedModelPath = "Assets/Models/Boxers/RedAtom/RedAtom_Rigged.fbx";
    public const string BlueModelPath = "Assets/Models/Boxers/BlueBoxer/BlueBoxer_Rigged.fbx";
    public const string RedController = ClipFolder + "/RedAtom_Animator.controller";
    public const string BlueController = ClipFolder + "/BlueBoxer_Animator.controller";
    public const string FppController = ClipFolder + "/BlueFpp_Animator.controller";

    public static readonly string[] MoveNames =
    {
        "Idle", "StepIn", "StepOut", "CircleL", "CircleR", "BackDash", "PivotL", "PivotR",
        "CutIn", "Jab", "Cross", "HookL", "HookR", "Uppercut", "BodyShot",
        "GuardHi", "GuardLo", "SlipL", "SlipR", "Duck", "Feint",
        "Windup", "Hitstun", "Knockdown",
    };

    private class BoneInfo
    {
        public string Path;
        public Quaternion RestRot;
        public Vector3 RestPos;
    }

    private class Pose
    {
        public readonly Dictionary<string, Vector3> RotDeltas = new Dictionary<string, Vector3>();
        public readonly Dictionary<string, Vector3> PosDeltas = new Dictionary<string, Vector3>();

        public Pose Rot(string bone, float x, float y, float z)
        {
            RotDeltas[bone] = new Vector3(x, y, z);
            return this;
        }

        public Pose Pos(string bone, float x, float y, float z)
        {
            PosDeltas[bone] = new Vector3(x, y, z);
            return this;
        }
    }

    private class KeyframeData
    {
        public float Time;
        public Pose Pose;
    }

    private class ClipSpec
    {
        public string Name;
        public float Length;
        public bool Loop;
        public readonly List<KeyframeData> Keys = new List<KeyframeData>();
    }

    [MenuItem("Nemesis/Phase 6/Build Animation Clips")]
    public static void BuildMenu()
    {
        Build();
        Debug.Log("[Phase6] Animation clips and controllers built successfully.");
    }

    public static void Build()
    {
        EnsureFolder("Assets/Animations");
        EnsureFolder(ClipFolder);

        BuildModelSet(RedModelPath, RedController, "RedAtom", true);
        BuildModelSet(BlueModelPath, BlueController, "BlueBoxer", false);
        BuildFppSet();

        AssetDatabase.SaveAssets();
        AssetDatabase.Refresh();
    }

    private static void EnsureFolder(string path)
    {
        if (AssetDatabase.IsValidFolder(path)) return;
        string parent = Path.GetDirectoryName(path).Replace('\\', '/');
        string leaf = Path.GetFileName(path);
        EnsureFolder(parent);
        AssetDatabase.CreateFolder(parent, leaf);
    }

    private static Dictionary<string, BoneInfo> CollectBones(string modelPath)
    {
        var dict = new Dictionary<string, BoneInfo>();
        GameObject prefab = AssetDatabase.LoadAssetAtPath<GameObject>(modelPath);
        if (prefab == null)
        {
            Debug.LogWarning("[Phase6] Model not found for bone scan: " + modelPath);
            return dict;
        }

        CollectRecursive(prefab.transform, "", dict);
        return dict;
    }

    private static void CollectRecursive(Transform t, string path, Dictionary<string, BoneInfo> dict)
    {
        foreach (Transform child in t)
        {
            string childPath = string.IsNullOrEmpty(path) ? child.name : path + "/" + child.name;
            if (!dict.ContainsKey(child.name))
            {
                dict[child.name] = new BoneInfo
                {
                    Path = childPath,
                    RestRot = child.localRotation,
                    RestPos = child.localPosition,
                };
            }
            CollectRecursive(child, childPath, dict);
        }
    }

    private static ClipSpec Clip(string name, float length, bool loop, params KeyframeData[] keys)
    {
        var s = new ClipSpec { Name = name, Length = length, Loop = loop };
        s.Keys.AddRange(keys);
        return s;
    }

    private static KeyframeData K(float t, Pose p)
    {
        return new KeyframeData { Time = t, Pose = p };
    }

    private static Pose GuardPose(float bounce)
    {
        return new Pose()
            .Rot("Spine", 4f + bounce * 0.25f, 0f, 0f)
            .Rot("Spine2", 3f, 0f, 0f)
            .Rot("UpperArm.L", -28f, 0f, -14f)
            .Rot("Forearm.L", -48f, 0f, 0f)
            .Rot("UpperArm.R", -28f, 0f, 14f)
            .Rot("Forearm.R", -48f, 0f, 0f)
            .Rot("Thigh.L", -6f + bounce * 0.4f, 0f, 0f)
            .Rot("Calf.L", 8f - bounce * 0.35f, 0f, 0f)
            .Rot("Thigh.R", -6f + bounce * 0.4f, 0f, 0f)
            .Rot("Calf.R", 8f - bounce * 0.35f, 0f, 0f)
            .Pos("Pelvis", 0f, 0f, bounce * 0.004f);
    }

    private static string Side(float s) { return s >= 0f ? "L" : "R"; }

    private static List<ClipSpec> HumanoidClips(bool isRed)
    {
        float lead = isRed ? -1f : 1f;
        float rear = -lead;
        string lArm = "UpperArm." + Side(lead);
        string lFore = "Forearm." + Side(lead);
        string rArm = "UpperArm." + Side(rear);
        string rFore = "Forearm." + Side(rear);

        var list = new List<ClipSpec>();

        list.Add(Clip("Idle", 1.0f, true,
            K(0.00f, GuardPose(0f)),
            K(0.25f, GuardPose(5f)),
            K(0.50f, GuardPose(0f)),
            K(0.75f, GuardPose(-5f)),
            K(1.00f, GuardPose(0f))));

        list.Add(Clip("StepIn", 0.42f, false,
            K(0.00f, GuardPose(0f)),
            K(0.16f, GuardPose(-6f).Rot("Pelvis", 8f, 0f, 0f).Rot("Thigh.L", -20f, 0f, 0f).Rot("Calf.L", 16f, 0f, 0f)),
            K(0.42f, GuardPose(0f))));

        list.Add(Clip("StepOut", 0.42f, false,
            K(0.00f, GuardPose(0f)),
            K(0.16f, GuardPose(6f).Rot("Pelvis", -8f, 0f, 0f).Rot("Thigh.R", 18f, 0f, 0f)),
            K(0.42f, GuardPose(0f))));

        list.Add(Clip("CircleL", 0.46f, false,
            K(0.00f, GuardPose(0f)),
            K(0.20f, GuardPose(-4f).Rot("Pelvis", 0f, 16f, -6f).Rot("Thigh.L", -12f, 0f, 0f).Rot("Thigh.R", 12f, 0f, 0f)),
            K(0.46f, GuardPose(0f))));

        list.Add(Clip("CircleR", 0.46f, false,
            K(0.00f, GuardPose(0f)),
            K(0.20f, GuardPose(-4f).Rot("Pelvis", 0f, -16f, 6f).Rot("Thigh.L", 12f, 0f, 0f).Rot("Thigh.R", -12f, 0f, 0f)),
            K(0.46f, GuardPose(0f))));

        list.Add(Clip("BackDash", 0.40f, false,
            K(0.00f, GuardPose(0f)),
            K(0.14f, GuardPose(9f).Rot("Pelvis", -12f, 0f, 0f).Rot("Thigh.L", 22f, 0f, 0f).Rot("Thigh.R", 22f, 0f, 0f)),
            K(0.40f, GuardPose(0f))));

        list.Add(Clip("PivotL", 0.44f, false,
            K(0.00f, GuardPose(0f)),
            K(0.18f, GuardPose(-4f).Rot("Pelvis", 0f, 34f, 0f).Rot("Spine2", 0f, 16f, 0f)),
            K(0.44f, GuardPose(0f))));

        list.Add(Clip("PivotR", 0.44f, false,
            K(0.00f, GuardPose(0f)),
            K(0.18f, GuardPose(-4f).Rot("Pelvis", 0f, -34f, 0f).Rot("Spine2", 0f, -16f, 0f)),
            K(0.44f, GuardPose(0f))));

        list.Add(Clip("CutIn", 0.40f, false,
            K(0.00f, GuardPose(0f)),
            K(0.15f, GuardPose(-8f).Rot("Pelvis", 10f, 20f * lead, 0f).Rot("Thigh.L", -20f, 0f, 0f)),
            K(0.40f, GuardPose(0f))));

        list.Add(Clip("Jab", 0.36f, false,
            K(0.00f, GuardPose(0f)),
            K(0.10f, GuardPose(0f).Rot(lArm, -74f, 0f, 0f).Rot(lFore, 24f, 0f, 0f).Rot("Spine2", 6f, 14f * lead, 0f)),
            K(0.36f, GuardPose(0f))));

        list.Add(Clip("Cross", 0.46f, false,
            K(0.00f, GuardPose(0f)),
            K(0.10f, GuardPose(4f).Rot("Spine2", 0f, -12f * rear, 0f)),
            K(0.21f, GuardPose(0f).Rot(rArm, -82f, 0f, 0f).Rot(rFore, 30f, 0f, 0f).Rot("Spine2", 10f, 28f * rear, 0f).Rot("Pelvis", 6f, 18f * rear, 0f)),
            K(0.46f, GuardPose(0f))));

        list.Add(Clip("HookL", 0.46f, false,
            K(0.00f, GuardPose(0f)),
            K(0.12f, GuardPose(4f).Rot("UpperArm.L", -44f, 0f, -34f).Rot("Spine2", 0f, -18f, 0f)),
            K(0.22f, GuardPose(0f).Rot("UpperArm.L", -64f, 36f, -48f).Rot("Forearm.L", -24f, 0f, 0f).Rot("Spine2", 6f, 28f, 0f)),
            K(0.46f, GuardPose(0f))));

        list.Add(Clip("HookR", 0.46f, false,
            K(0.00f, GuardPose(0f)),
            K(0.12f, GuardPose(4f).Rot("UpperArm.R", -44f, 0f, 34f).Rot("Spine2", 0f, 18f, 0f)),
            K(0.22f, GuardPose(0f).Rot("UpperArm.R", -64f, -36f, 48f).Rot("Forearm.R", -24f, 0f, 0f).Rot("Spine2", 6f, -28f, 0f)),
            K(0.46f, GuardPose(0f))));

        list.Add(Clip("Uppercut", 0.50f, false,
            K(0.00f, GuardPose(0f)),
            K(0.14f, GuardPose(10f).Rot("Pelvis", 12f, 0f, 0f).Rot("Spine", 10f, 0f, 0f).Rot(rArm, 24f, 0f, 0f)),
            K(0.26f, GuardPose(-6f).Rot(rArm, -68f, 0f, 0f).Rot(rFore, -36f, 0f, 0f).Rot("Spine2", -12f, 18f * rear, 0f)),
            K(0.50f, GuardPose(0f))));

        list.Add(Clip("BodyShot", 0.46f, false,
            K(0.00f, GuardPose(0f)),
            K(0.13f, GuardPose(8f).Rot("Spine", 14f, 0f, 0f)),
            K(0.24f, GuardPose(4f).Rot(lArm, -42f, 0f, -24f * lead).Rot(lFore, -24f, 0f, 0f).Rot("Spine2", 18f, 16f * lead, 0f)),
            K(0.46f, GuardPose(0f))));

        list.Add(Clip("GuardHi", 0.30f, false,
            K(0.00f, GuardPose(0f)),
            K(0.12f, GuardPose(2f).Rot("UpperArm.L", -52f, 14f, 12f).Rot("Forearm.L", -78f, 0f, 0f)
                .Rot("UpperArm.R", -52f, -14f, -12f).Rot("Forearm.R", -78f, 0f, 0f).Rot("Neck", -6f, 0f, 0f)),
            K(0.30f, GuardPose(0f))));

        list.Add(Clip("GuardLo", 0.30f, false,
            K(0.00f, GuardPose(0f)),
            K(0.12f, GuardPose(4f).Rot("UpperArm.L", -12f, 10f, 22f).Rot("Forearm.L", -46f, 0f, 0f)
                .Rot("UpperArm.R", -12f, -10f, -22f).Rot("Forearm.R", -46f, 0f, 0f).Rot("Spine2", 12f, 0f, 0f)),
            K(0.30f, GuardPose(0f))));

        list.Add(Clip("SlipL", 0.35f, false,
            K(0.00f, GuardPose(0f)),
            K(0.14f, GuardPose(-2f).Rot("Spine", 0f, 12f, -16f).Rot("Spine2", 0f, 14f, -10f).Rot("Neck", 0f, 12f, 8f)),
            K(0.35f, GuardPose(0f))));

        list.Add(Clip("SlipR", 0.35f, false,
            K(0.00f, GuardPose(0f)),
            K(0.14f, GuardPose(-2f).Rot("Spine", 0f, -12f, 16f).Rot("Spine2", 0f, -14f, 10f).Rot("Neck", 0f, -12f, -8f)),
            K(0.35f, GuardPose(0f))));

        list.Add(Clip("Duck", 0.36f, false,
            K(0.00f, GuardPose(0f)),
            K(0.14f, GuardPose(6f).Rot("Pelvis", 22f, 0f, 0f).Rot("Spine", 16f, 0f, 0f)
                .Rot("Thigh.L", -44f, 0f, 0f).Rot("Calf.L", 46f, 0f, 0f)
                .Rot("Thigh.R", -44f, 0f, 0f).Rot("Calf.R", 46f, 0f, 0f)
                .Pos("Pelvis", 0f, 0f, -0.22f)),
            K(0.36f, GuardPose(0f))));

        list.Add(Clip("Feint", 0.28f, false,
            K(0.00f, GuardPose(0f)),
            K(0.11f, GuardPose(-3f).Rot(lArm, -36f, 0f, 0f).Rot("Spine2", 6f, 14f * lead, 0f)),
            K(0.28f, GuardPose(0f))));

        list.Add(Clip("Windup", 0.45f, false,
            K(0.00f, GuardPose(0f)),
            K(0.20f, GuardPose(8f).Rot("Spine2", -10f, -22f * rear, 0f).Rot(rArm, 22f, 0f, 24f * rear).Rot(rFore, -36f, 0f, 0f)),
            K(0.45f, GuardPose(8f).Rot("Spine2", -10f, -22f * rear, 0f).Rot(rArm, 22f, 0f, 24f * rear).Rot(rFore, -36f, 0f, 0f))));

        list.Add(Clip("Hitstun", 0.38f, false,
            K(0.00f, GuardPose(0f)),
            K(0.08f, GuardPose(-8f).Rot("Neck", -22f, 0f, 8f).Rot("Spine2", -18f, 0f, 6f).Rot("Spine", -10f, 0f, 0f)),
            K(0.38f, GuardPose(0f))));

        list.Add(Clip("Knockdown", 0.95f, false,
            K(0.00f, GuardPose(0f)),
            K(0.22f, GuardPose(-16f).Rot("Neck", -26f, 0f, 10f).Rot("Spine2", -24f, 0f, 0f)),
            K(0.55f, GuardPose(-28f).Rot("Pelvis", -48f, 0f, 0f).Pos("Pelvis", 0f, 0f, -0.35f)),
            K(0.95f, GuardPose(-36f).Rot("Pelvis", -82f, 0f, 0f).Pos("Pelvis", 0f, 0f, -0.68f))));

        return list;
    }

    private static void BuildModelSet(string modelPath, string controllerPath, string prefix, bool isRed)
    {
        Dictionary<string, BoneInfo> bones = CollectBones(modelPath);
        Debug.Log("[Phase6] " + prefix + " bone scan found " + bones.Count + " transforms.");

        List<ClipSpec> specs = HumanoidClips(isRed);
        foreach (ClipSpec spec in specs)
        {
            var clip = new AnimationClip { name = prefix + "_" + spec.Name, frameRate = 30f };
            // Root-level motion track so both rigged FBXs and clean static OBJs visibly animate every move!
            WriteRootMotionTrack(clip, spec);
            var usedBones = new HashSet<string>();
            foreach (KeyframeData kf in spec.Keys)
            {
                foreach (var kv in kf.Pose.RotDeltas) usedBones.Add(kv.Key);
            }

            foreach (string boneName in usedBones)
            {
                BoneInfo info;
                if (!bones.TryGetValue(boneName, out info)) continue;

                var cx = new AnimationCurve();
                var cy = new AnimationCurve();
                var cz = new AnimationCurve();
                var cw = new AnimationCurve();
                foreach (KeyframeData kf in spec.Keys)
                {
                    Vector3 delta;
                    kf.Pose.RotDeltas.TryGetValue(boneName, out delta);
                    Quaternion q = info.RestRot * Quaternion.Euler(delta);
                    cx.AddKey(kf.Time, q.x);
                    cy.AddKey(kf.Time, q.y);
                    cz.AddKey(kf.Time, q.z);
                    cw.AddKey(kf.Time, q.w);
                }
                AnimationUtility.SetEditorCurve(clip, EditorCurveBinding.FloatCurve(info.Path, typeof(Transform), "m_LocalRotation.x"), cx);
                AnimationUtility.SetEditorCurve(clip, EditorCurveBinding.FloatCurve(info.Path, typeof(Transform), "m_LocalRotation.y"), cy);
                AnimationUtility.SetEditorCurve(clip, EditorCurveBinding.FloatCurve(info.Path, typeof(Transform), "m_LocalRotation.z"), cz);
                AnimationUtility.SetEditorCurve(clip, EditorCurveBinding.FloatCurve(info.Path, typeof(Transform), "m_LocalRotation.w"), cw);
            }

            var posBones = new HashSet<string>();
            foreach (KeyframeData kf in spec.Keys)
            {
                foreach (var kv in kf.Pose.PosDeltas) posBones.Add(kv.Key);
            }
            foreach (string boneName in posBones)
            {
                BoneInfo info;
                if (!bones.TryGetValue(boneName, out info)) continue;
                var px = new AnimationCurve();
                var py = new AnimationCurve();
                var pz = new AnimationCurve();
                foreach (KeyframeData kf in spec.Keys)
                {
                    Vector3 delta;
                    kf.Pose.PosDeltas.TryGetValue(boneName, out delta);
                    Vector3 p = info.RestPos + delta;
                    px.AddKey(kf.Time, p.x);
                    py.AddKey(kf.Time, p.y);
                    pz.AddKey(kf.Time, p.z);
                }
                AnimationUtility.SetEditorCurve(clip, EditorCurveBinding.FloatCurve(info.Path, typeof(Transform), "m_LocalPosition.x"), px);
                AnimationUtility.SetEditorCurve(clip, EditorCurveBinding.FloatCurve(info.Path, typeof(Transform), "m_LocalPosition.y"), py);
                AnimationUtility.SetEditorCurve(clip, EditorCurveBinding.FloatCurve(info.Path, typeof(Transform), "m_LocalPosition.z"), pz);
            }

            clip.EnsureQuaternionContinuity();
            var settings = AnimationUtility.GetAnimationClipSettings(clip);
            settings.loopTime = spec.Loop;
            AnimationUtility.SetAnimationClipSettings(clip, settings);
            SaveClip(clip, prefix);
        }

        BuildController(controllerPath, prefix);
    }

    private static void WriteRootMotionTrack(AnimationClip clip, ClipSpec spec)
    {
        var px = new AnimationCurve();
        var py = new AnimationCurve();
        var pz = new AnimationCurve();
        var rx = new AnimationCurve();
        var ry = new AnimationCurve();
        var rz = new AnimationCurve();
        var rw = new AnimationCurve();

        float dur = spec.Keys.Count > 0 ? spec.Keys[spec.Keys.Count - 1].Time : 0.4f;
        float mid = dur * 0.42f;
        Vector3 peakPos = Vector3.zero;
        Vector3 peakRot = Vector3.zero;

        switch (spec.Name)
        {
            case "Idle":
                px.AddKey(0f, 0f); px.AddKey(dur, 0f);
                py.AddKey(0f, 0f); py.AddKey(dur * 0.25f, 0.025f); py.AddKey(dur * 0.5f, 0f); py.AddKey(dur * 0.75f, 0.025f); py.AddKey(dur, 0f);
                pz.AddKey(0f, 0f); pz.AddKey(dur, 0f);
                for (int i = 0; i <= 4; i++)
                {
                    float t = dur * (i / 4f);
                    float sway = (i == 1) ? 3.5f : (i == 3 ? -3.5f : 0f);
                    Quaternion q = Quaternion.Euler(0f, sway, 0f);
                    rx.AddKey(t, q.x); ry.AddKey(t, q.y); rz.AddKey(t, q.z); rw.AddKey(t, q.w);
                }
                SetRootCurves(clip, px, py, pz, rx, ry, rz, rw);
                return;
            case "Jab": peakPos = new Vector3(0f, 0f, 0.16f); peakRot = new Vector3(5f, 12f, 0f); break;
            case "Cross": peakPos = new Vector3(0f, 0f, 0.24f); peakRot = new Vector3(8f, -20f, 0f); break;
            case "HookL": peakPos = new Vector3(-0.08f, 0f, 0.20f); peakRot = new Vector3(6f, 28f, -6f); break;
            case "HookR": peakPos = new Vector3(0.08f, 0f, 0.20f); peakRot = new Vector3(6f, -28f, 6f); break;
            case "Uppercut": peakPos = new Vector3(0f, 0.09f, 0.20f); peakRot = new Vector3(-10f, -14f, 0f); break;
            case "BodyShot": peakPos = new Vector3(0f, -0.14f, 0.22f); peakRot = new Vector3(14f, 18f, 0f); break;
            case "GuardHi": peakPos = new Vector3(0f, -0.04f, -0.04f); peakRot = new Vector3(-4f, 0f, 0f); break;
            case "GuardLo": peakPos = new Vector3(0f, -0.12f, -0.02f); peakRot = new Vector3(10f, 0f, 0f); break;
            case "SlipL": peakPos = new Vector3(-0.22f, -0.05f, 0f); peakRot = new Vector3(0f, 0f, 16f); break;
            case "SlipR": peakPos = new Vector3(0.22f, -0.05f, 0f); peakRot = new Vector3(0f, 0f, -16f); break;
            case "Duck": peakPos = new Vector3(0f, -0.34f, 0f); peakRot = new Vector3(12f, 0f, 0f); break;
            case "Feint": peakPos = new Vector3(0f, 0f, 0.09f); peakRot = new Vector3(4f, 10f, 0f); break;
            case "Windup": peakPos = new Vector3(0.06f, -0.04f, -0.08f); peakRot = new Vector3(-8f, -22f, 0f); break;
            case "Hitstun": peakPos = new Vector3(0f, 0.02f, -0.14f); peakRot = new Vector3(-16f, 0f, 8f); break;
            case "Knockdown":
                px.AddKey(0f, 0f); px.AddKey(dur, 0f);
                py.AddKey(0f, 0f); py.AddKey(dur * 0.4f, 0.05f); py.AddKey(dur, 0.25f);
                pz.AddKey(0f, 0f); pz.AddKey(dur, -0.45f);
                Quaternion q0 = Quaternion.identity;
                Quaternion q1 = Quaternion.Euler(-84f, 0f, 0f);
                rx.AddKey(0f, q0.x); ry.AddKey(0f, q0.y); rz.AddKey(0f, q0.z); rw.AddKey(0f, q0.w);
                rx.AddKey(dur, q1.x); ry.AddKey(dur, q1.y); rz.AddKey(dur, q1.z); rw.AddKey(dur, q1.w);
                SetRootCurves(clip, px, py, pz, rx, ry, rz, rw);
                return;
            case "StepIn": peakPos = new Vector3(0f, 0.03f, 0.08f); peakRot = new Vector3(4f, 0f, 0f); break;
            case "StepOut": peakPos = new Vector3(0f, 0.03f, -0.08f); peakRot = new Vector3(-4f, 0f, 0f); break;
            case "BackDash": peakPos = new Vector3(0f, 0.05f, -0.16f); peakRot = new Vector3(-8f, 0f, 0f); break;
            case "CircleL": peakPos = new Vector3(-0.10f, 0.02f, 0f); peakRot = new Vector3(0f, 8f, 6f); break;
            case "CircleR": peakPos = new Vector3(0.10f, 0.02f, 0f); peakRot = new Vector3(0f, -8f, -6f); break;
            case "PivotL": peakPos = new Vector3(-0.08f, 0f, 0f); peakRot = new Vector3(0f, 24f, 0f); break;
            case "PivotR": peakPos = new Vector3(0.08f, 0f, 0f); peakRot = new Vector3(0f, -24f, 0f); break;
            case "CutIn": peakPos = new Vector3(0f, -0.04f, 0.14f); peakRot = new Vector3(8f, 10f, 0f); break;
        }

        px.AddKey(0f, 0f); px.AddKey(mid, peakPos.x); px.AddKey(dur, 0f);
        py.AddKey(0f, 0f); py.AddKey(mid, peakPos.y); py.AddKey(dur, 0f);
        pz.AddKey(0f, 0f); pz.AddKey(mid, peakPos.z); pz.AddKey(dur, 0f);
        Quaternion qStart = Quaternion.identity;
        Quaternion qPeak = Quaternion.Euler(peakRot);
        rx.AddKey(0f, qStart.x); rx.AddKey(mid, qPeak.x); rx.AddKey(dur, qStart.x);
        ry.AddKey(0f, qStart.y); ry.AddKey(mid, qPeak.y); ry.AddKey(dur, qStart.y);
        rz.AddKey(0f, qStart.z); rz.AddKey(mid, qPeak.z); rz.AddKey(dur, qStart.z);
        rw.AddKey(0f, qStart.w); rw.AddKey(mid, qPeak.w); rw.AddKey(dur, qStart.w);
        SetRootCurves(clip, px, py, pz, rx, ry, rz, rw);
    }

    private static void SetRootCurves(
        AnimationClip clip,
        AnimationCurve px, AnimationCurve py, AnimationCurve pz,
        AnimationCurve rx, AnimationCurve ry, AnimationCurve rz, AnimationCurve rw)
    {
        AnimationUtility.SetEditorCurve(clip, EditorCurveBinding.FloatCurve("", typeof(Transform), "m_LocalPosition.x"), px);
        AnimationUtility.SetEditorCurve(clip, EditorCurveBinding.FloatCurve("", typeof(Transform), "m_LocalPosition.y"), py);
        AnimationUtility.SetEditorCurve(clip, EditorCurveBinding.FloatCurve("", typeof(Transform), "m_LocalPosition.z"), pz);
        AnimationUtility.SetEditorCurve(clip, EditorCurveBinding.FloatCurve("", typeof(Transform), "m_LocalRotation.x"), rx);
        AnimationUtility.SetEditorCurve(clip, EditorCurveBinding.FloatCurve("", typeof(Transform), "m_LocalRotation.y"), ry);
        AnimationUtility.SetEditorCurve(clip, EditorCurveBinding.FloatCurve("", typeof(Transform), "m_LocalRotation.z"), rz);
        AnimationUtility.SetEditorCurve(clip, EditorCurveBinding.FloatCurve("", typeof(Transform), "m_LocalRotation.w"), rw);
    }

    // ------------------------------------------------------------- FPP Viewmodel
    private static readonly Vector3 LeftRestPos = new Vector3(-0.24f, -0.22f, 0.44f);
    private static readonly Vector3 RightRestPos = new Vector3(0.24f, -0.23f, 0.42f);

    private class FppFrame
    {
        public float T;
        public Vector3 LPos, RPos;
        public Vector3 LRot, RRot;
        public Vector3 RootPos;
    }

    private static FppFrame F(float t, Vector3 lp, Vector3 lr, Vector3 rp, Vector3 rr, Vector3 root = default)
    {
        return new FppFrame { T = t, LPos = LeftRestPos + lp, LRot = lr, RPos = RightRestPos + rp, RRot = rr, RootPos = root };
    }

    private static void BuildFppSet()
    {
        var clips = new Dictionary<string, (bool loop, FppFrame[] frames)>
        {
            { "Idle", (true, new[] {
                F(0.00f, Vector3.zero, Vector3.zero, Vector3.zero, Vector3.zero),
                F(0.25f, new Vector3(0, 0.015f, 0), new Vector3(2,0,0), new Vector3(0, -0.012f, 0), new Vector3(-2,0,0)),
                F(0.50f, Vector3.zero, Vector3.zero, Vector3.zero, Vector3.zero),
                F(0.75f, new Vector3(0, -0.012f, 0), new Vector3(-2,0,0), new Vector3(0, 0.015f, 0), new Vector3(2,0,0)),
                F(1.00f, Vector3.zero, Vector3.zero, Vector3.zero, Vector3.zero),
            })},
            { "StepIn", (false, new[] {
                F(0.00f, Vector3.zero, Vector3.zero, Vector3.zero, Vector3.zero),
                F(0.15f, new Vector3(0, -0.02f, 0.05f), Vector3.zero, new Vector3(0, -0.02f, 0.04f), Vector3.zero),
                F(0.42f, Vector3.zero, Vector3.zero, Vector3.zero, Vector3.zero),
            })},
            { "StepOut", (false, new[] {
                F(0.00f, Vector3.zero, Vector3.zero, Vector3.zero, Vector3.zero),
                F(0.15f, new Vector3(0, 0.01f, -0.05f), Vector3.zero, new Vector3(0, 0.01f, -0.05f), Vector3.zero),
                F(0.42f, Vector3.zero, Vector3.zero, Vector3.zero, Vector3.zero),
            })},
            { "CircleL", (false, new[] {
                F(0.00f, Vector3.zero, Vector3.zero, Vector3.zero, Vector3.zero),
                F(0.18f, new Vector3(-0.04f, 0, 0), new Vector3(0, 0, 6), new Vector3(-0.03f, 0, 0), new Vector3(0, 0, 6)),
                F(0.45f, Vector3.zero, Vector3.zero, Vector3.zero, Vector3.zero),
            })},
            { "CircleR", (false, new[] {
                F(0.00f, Vector3.zero, Vector3.zero, Vector3.zero, Vector3.zero),
                F(0.18f, new Vector3(0.03f, 0, 0), new Vector3(0, 0, -6), new Vector3(0.04f, 0, 0), new Vector3(0, 0, -6)),
                F(0.45f, Vector3.zero, Vector3.zero, Vector3.zero, Vector3.zero),
            })},
            { "BackDash", (false, new[] {
                F(0.00f, Vector3.zero, Vector3.zero, Vector3.zero, Vector3.zero),
                F(0.12f, new Vector3(0, 0.02f, -0.09f), new Vector3(-6,0,0), new Vector3(0, 0.02f, -0.09f), new Vector3(-6,0,0)),
                F(0.40f, Vector3.zero, Vector3.zero, Vector3.zero, Vector3.zero),
            })},
            { "PivotL", (false, new[] {
                F(0.00f, Vector3.zero, Vector3.zero, Vector3.zero, Vector3.zero),
                F(0.18f, new Vector3(-0.05f, 0, 0.02f), new Vector3(0, -14, 8), new Vector3(-0.04f, 0, -0.02f), new Vector3(0, -14, 8)),
                F(0.42f, Vector3.zero, Vector3.zero, Vector3.zero, Vector3.zero),
            })},
            { "PivotR", (false, new[] {
                F(0.00f, Vector3.zero, Vector3.zero, Vector3.zero, Vector3.zero),
                F(0.18f, new Vector3(0.04f, 0, -0.02f), new Vector3(0, 14, -8), new Vector3(0.05f, 0, 0.02f), new Vector3(0, 14, -8)),
                F(0.42f, Vector3.zero, Vector3.zero, Vector3.zero, Vector3.zero),
            })},
            { "CutIn", (false, new[] {
                F(0.00f, Vector3.zero, Vector3.zero, Vector3.zero, Vector3.zero),
                F(0.14f, new Vector3(0.02f, -0.03f, 0.06f), new Vector3(6, 0, -5), new Vector3(-0.02f, -0.02f, 0.06f), new Vector3(6, 0, 5)),
                F(0.40f, Vector3.zero, Vector3.zero, Vector3.zero, Vector3.zero),
            })},
            // Crisp punch thrusts & arcs visible from FPP camera!
            { "Jab", (false, new[] {
                F(0.00f, Vector3.zero, Vector3.zero, Vector3.zero, Vector3.zero),
                F(0.09f, new Vector3(0.16f, 0.07f, 0.42f), new Vector3(8, 6, -40), new Vector3(0.02f, -0.02f, -0.04f), Vector3.zero),
                F(0.16f, new Vector3(0.14f, 0.06f, 0.36f), new Vector3(6, 4, -30), new Vector3(0, -0.01f, -0.02f), Vector3.zero),
                F(0.36f, Vector3.zero, Vector3.zero, Vector3.zero, Vector3.zero),
            })},
            { "Cross", (false, new[] {
                F(0.00f, Vector3.zero, Vector3.zero, Vector3.zero, Vector3.zero),
                F(0.08f, new Vector3(-0.04f, -0.02f, -0.04f), Vector3.zero, new Vector3(0.04f, -0.01f, -0.08f), new Vector3(0, -12, 8)),
                F(0.18f, new Vector3(-0.06f, -0.03f, -0.06f), Vector3.zero, new Vector3(-0.18f, 0.08f, 0.48f), new Vector3(10, -10, 48)),
                F(0.44f, Vector3.zero, Vector3.zero, Vector3.zero, Vector3.zero),
            })},
            { "HookL", (false, new[] {
                F(0.00f, Vector3.zero, Vector3.zero, Vector3.zero, Vector3.zero),
                F(0.10f, new Vector3(-0.18f, 0.02f, 0.06f), new Vector3(0, -34, -22), Vector3.zero, Vector3.zero),
                F(0.20f, new Vector3(0.20f, 0.08f, 0.34f), new Vector3(4, 36, -55), new Vector3(0.03f, -0.02f, -0.04f), Vector3.zero),
                F(0.45f, Vector3.zero, Vector3.zero, Vector3.zero, Vector3.zero),
            })},
            { "HookR", (false, new[] {
                F(0.00f, Vector3.zero, Vector3.zero, Vector3.zero, Vector3.zero),
                F(0.10f, Vector3.zero, Vector3.zero, new Vector3(0.18f, 0.02f, 0.06f), new Vector3(0, 34, 22)),
                F(0.20f, new Vector3(-0.03f, -0.02f, -0.04f), Vector3.zero, new Vector3(-0.20f, 0.08f, 0.34f), new Vector3(4, -36, 55)),
                F(0.45f, Vector3.zero, Vector3.zero, Vector3.zero, Vector3.zero),
            })},
            { "Uppercut", (false, new[] {
                F(0.00f, Vector3.zero, Vector3.zero, Vector3.zero, Vector3.zero),
                F(0.12f, Vector3.zero, Vector3.zero, new Vector3(-0.06f, -0.22f, 0.08f), new Vector3(42, 0, 12)),
                F(0.24f, Vector3.zero, Vector3.zero, new Vector3(-0.12f, 0.22f, 0.36f), new Vector3(-36, -8, 16)),
                F(0.48f, Vector3.zero, Vector3.zero, Vector3.zero, Vector3.zero),
            })},
            { "BodyShot", (false, new[] {
                F(0.00f, Vector3.zero, Vector3.zero, Vector3.zero, Vector3.zero),
                F(0.10f, new Vector3(-0.12f, -0.14f, 0.06f), new Vector3(16, -24, -18), Vector3.zero, Vector3.zero),
                F(0.22f, new Vector3(0.18f, -0.12f, 0.34f), new Vector3(14, 28, -32), Vector3.zero, Vector3.zero),
                F(0.45f, Vector3.zero, Vector3.zero, Vector3.zero, Vector3.zero),
            })},
            { "GuardHi", (false, new[] {
                F(0.00f, Vector3.zero, Vector3.zero, Vector3.zero, Vector3.zero),
                F(0.10f, new Vector3(0.11f, 0.14f, -0.04f), new Vector3(-12, 18, -18), new Vector3(-0.11f, 0.14f, -0.04f), new Vector3(-12, -18, 18)),
                F(0.32f, new Vector3(0.11f, 0.14f, -0.04f), new Vector3(-12, 18, -18), new Vector3(-0.11f, 0.14f, -0.04f), new Vector3(-12, -18, 18)),
            })},
            { "GuardLo", (false, new[] {
                F(0.00f, Vector3.zero, Vector3.zero, Vector3.zero, Vector3.zero),
                F(0.10f, new Vector3(0.09f, -0.11f, -0.03f), new Vector3(16, 14, -10), new Vector3(-0.09f, -0.11f, -0.03f), new Vector3(16, -14, 10)),
                F(0.32f, new Vector3(0.09f, -0.11f, -0.03f), new Vector3(16, 14, -10), new Vector3(-0.09f, -0.11f, -0.03f), new Vector3(16, -14, 10)),
            })},
            { "SlipL", (false, new[] {
                F(0.00f, Vector3.zero, Vector3.zero, Vector3.zero, Vector3.zero),
                F(0.12f, new Vector3(-0.07f, -0.03f, 0), new Vector3(0,0,12), new Vector3(-0.06f, -0.02f, 0), new Vector3(0,0,12)),
                F(0.34f, Vector3.zero, Vector3.zero, Vector3.zero, Vector3.zero),
            })},
            { "SlipR", (false, new[] {
                F(0.00f, Vector3.zero, Vector3.zero, Vector3.zero, Vector3.zero),
                F(0.12f, new Vector3(0.06f, -0.02f, 0), new Vector3(0,0,-12), new Vector3(0.07f, -0.03f, 0), new Vector3(0,0,-12)),
                F(0.34f, Vector3.zero, Vector3.zero, Vector3.zero, Vector3.zero),
            })},
            { "Duck", (false, new[] {
                F(0.00f, Vector3.zero, Vector3.zero, Vector3.zero, Vector3.zero),
                F(0.12f, new Vector3(0.04f, -0.08f, 0.04f), new Vector3(10,0,0), new Vector3(-0.04f, -0.08f, 0.04f), new Vector3(10,0,0)),
                F(0.35f, Vector3.zero, Vector3.zero, Vector3.zero, Vector3.zero),
            })},
            { "Feint", (false, new[] {
                F(0.00f, Vector3.zero, Vector3.zero, Vector3.zero, Vector3.zero),
                F(0.09f, new Vector3(0.06f, 0.03f, 0.14f), new Vector3(6, 4, -18), Vector3.zero, Vector3.zero),
                F(0.28f, Vector3.zero, Vector3.zero, Vector3.zero, Vector3.zero),
            })},
            { "Windup", (false, new[] {
                F(0.00f, Vector3.zero, Vector3.zero, Vector3.zero, Vector3.zero),
                F(0.18f, Vector3.zero, Vector3.zero, new Vector3(0.10f, -0.04f, -0.09f), new Vector3(12, 18, 16)),
                F(0.45f, Vector3.zero, Vector3.zero, new Vector3(0.10f, -0.04f, -0.09f), new Vector3(12, 18, 16)),
            })},
            { "Hitstun", (false, new[] {
                F(0.00f, Vector3.zero, Vector3.zero, Vector3.zero, Vector3.zero),
                F(0.07f, new Vector3(-0.06f, -0.09f, -0.09f), new Vector3(-16,0,18), new Vector3(0.06f, -0.09f, -0.09f), new Vector3(-16,0,-18)),
                F(0.36f, Vector3.zero, Vector3.zero, Vector3.zero, Vector3.zero),
            })},
            { "Knockdown", (false, new[] {
                F(0.00f, Vector3.zero, Vector3.zero, Vector3.zero, Vector3.zero),
                F(0.25f, new Vector3(-0.10f, -0.22f, -0.08f), new Vector3(-30,0,25), new Vector3(0.10f, -0.22f, -0.08f), new Vector3(-30,0,-25)),
                F(0.95f, new Vector3(-0.14f, -0.45f, -0.10f), new Vector3(-45,0,35), new Vector3(0.14f, -0.45f, -0.10f), new Vector3(-45,0,-35)),
            })},
        };

        foreach (var kv in clips)
        {
            var clip = new AnimationClip { name = "BlueFpp_" + kv.Key, frameRate = 30f };
            WriteTransformTrack(clip, "LeftArm", kv.Value.frames, f => f.LPos, f => f.LRot);
            WriteTransformTrack(clip, "RightArm", kv.Value.frames, f => f.RPos, f => f.RRot);
            clip.EnsureQuaternionContinuity();
            var settings = AnimationUtility.GetAnimationClipSettings(clip);
            settings.loopTime = kv.Value.loop;
            AnimationUtility.SetAnimationClipSettings(clip, settings);
            SaveClip(clip, "BlueFpp");
        }

        BuildController(FppController, "BlueFpp");
    }

    private static void WriteTransformTrack(
        AnimationClip clip,
        string path,
        FppFrame[] frames,
        System.Func<FppFrame, Vector3> getPos,
        System.Func<FppFrame, Vector3> getRot)
    {
        var px = new AnimationCurve();
        var py = new AnimationCurve();
        var pz = new AnimationCurve();
        var rx = new AnimationCurve();
        var ry = new AnimationCurve();
        var rz = new AnimationCurve();
        var rw = new AnimationCurve();

        foreach (var fr in frames)
        {
            Vector3 p = getPos(fr);
            px.AddKey(fr.T, p.x);
            py.AddKey(fr.T, p.y);
            pz.AddKey(fr.T, p.z);

            Quaternion q = Quaternion.Euler(getRot(fr));
            rx.AddKey(fr.T, q.x);
            ry.AddKey(fr.T, q.y);
            rz.AddKey(fr.T, q.z);
            rw.AddKey(fr.T, q.w);
        }

        AnimationUtility.SetEditorCurve(clip, EditorCurveBinding.FloatCurve(path, typeof(Transform), "m_LocalPosition.x"), px);
        AnimationUtility.SetEditorCurve(clip, EditorCurveBinding.FloatCurve(path, typeof(Transform), "m_LocalPosition.y"), py);
        AnimationUtility.SetEditorCurve(clip, EditorCurveBinding.FloatCurve(path, typeof(Transform), "m_LocalPosition.z"), pz);
        AnimationUtility.SetEditorCurve(clip, EditorCurveBinding.FloatCurve(path, typeof(Transform), "m_LocalRotation.x"), rx);
        AnimationUtility.SetEditorCurve(clip, EditorCurveBinding.FloatCurve(path, typeof(Transform), "m_LocalRotation.y"), ry);
        AnimationUtility.SetEditorCurve(clip, EditorCurveBinding.FloatCurve(path, typeof(Transform), "m_LocalRotation.z"), rz);
        AnimationUtility.SetEditorCurve(clip, EditorCurveBinding.FloatCurve(path, typeof(Transform), "m_LocalRotation.w"), rw);
    }

    private static void SaveClip(AnimationClip clip, string prefix)
    {
        string path = ClipFolder + "/" + prefix + "_" + clip.name.Replace(prefix + "_", "") + ".anim";
        if (AssetDatabase.LoadAssetAtPath<AnimationClip>(path) != null)
        {
            AssetDatabase.DeleteAsset(path);
        }
        AssetDatabase.CreateAsset(clip, path);
    }

    private static void BuildController(string controllerPath, string prefix)
    {
        if (AssetDatabase.LoadAssetAtPath<AnimatorController>(controllerPath) != null)
        {
            AssetDatabase.DeleteAsset(controllerPath);
        }
        var controller = AnimatorController.CreateAnimatorControllerAtPath(controllerPath);
        AnimatorStateMachine sm = controller.layers[0].stateMachine;

        AnimatorState idle = null;
        for (int i = 0; i < MoveNames.Length; i++)
        {
            string move = MoveNames[i];
            string clipPath = ClipFolder + "/" + prefix + "_" + move + ".anim";
            AnimationClip clip = AssetDatabase.LoadAssetAtPath<AnimationClip>(clipPath);
            if (clip == null)
            {
                Debug.LogWarning("[Phase6] Missing clip: " + clipPath);
                continue;
            }
            AnimatorState state = sm.AddState(move, new Vector3(320f, 50f + i * 48f, 0f));
            state.motion = clip;
            state.writeDefaultValues = false;
            if (move == "Idle") idle = state;
        }
        if (idle != null)
        {
            sm.defaultState = idle;
            foreach (ChildAnimatorState cs in sm.states)
            {
                if (cs.state == idle || cs.state.name == "Knockdown") continue;
                var back = cs.state.AddTransition(idle);
                back.hasExitTime = true;
                back.exitTime = 0.92f;
                back.duration = 0.08f;
            }
        }
        EditorUtility.SetDirty(controller);
    }
}
