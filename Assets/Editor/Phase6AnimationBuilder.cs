// Extracts the Blender-baked skeletal AnimationClips from BlueBoxer_Rigged.fbx
// and RedAtom_Rigged.fbx into Assets/Animations/Boxers/ and builds clean
// AnimatorControllers (BlueBoxer_Animator.controller, RedAtom_Animator.controller).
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

    public static readonly string[] MoveNames =
    {
        "Idle", "StepIn", "StepOut", "CircleL", "CircleR", "BackDash", "PivotL", "PivotR",
        "CutIn", "Jab", "Cross", "HookL", "HookR", "Uppercut", "BodyShot",
        "GuardHi", "GuardLo", "SlipL", "SlipR", "Duck", "Feint",
        "Windup", "Hitstun", "Knockdown",
    };

    [MenuItem("Nemesis/Phase 6/Build Animation Clips")]
    public static void BuildMenu()
    {
        Build();
        Debug.Log("[Phase6] Skeletal animation clips and controllers built.");
    }

    public static void Build()
    {
        EnsureFolder("Assets/Animations");
        EnsureFolder(ClipFolder);

        // Clean up any legacy BlueFpp_* primitive clips if present.
        foreach (string move in MoveNames)
        {
            string legacy = ClipFolder + "/BlueFpp_" + move + ".anim";
            if (AssetDatabase.LoadAssetAtPath<AnimationClip>(legacy) != null)
            {
                AssetDatabase.DeleteAsset(legacy);
            }
        }
        string legacyCtrl = ClipFolder + "/BlueFpp_Animator.controller";
        if (AssetDatabase.LoadAssetAtPath<AnimatorController>(legacyCtrl) != null)
        {
            AssetDatabase.DeleteAsset(legacyCtrl);
        }

        EnsureFbxImporterSettings(BlueModelPath);
        EnsureFbxImporterSettings(RedModelPath);

        ExtractAndBuild(BlueModelPath, BlueController, "BlueBoxer");
        ExtractAndBuild(RedModelPath, RedController, "RedAtom");

        AssetDatabase.SaveAssets();
        AssetDatabase.Refresh();
    }

    private static void EnsureFbxImporterSettings(string fbxPath)
    {
        ModelImporter importer = AssetImporter.GetAtPath(fbxPath) as ModelImporter;
        if (importer == null) return;
        bool dirty = false;
        if (importer.animationType != ModelImporterAnimationType.Generic)
        {
            importer.animationType = ModelImporterAnimationType.Generic;
            dirty = true;
        }
        if (!importer.importAnimation)
        {
            importer.importAnimation = true;
            dirty = true;
        }
        if (dirty) importer.SaveAndReimport();
    }

    private static void ExtractAndBuild(string fbxPath, string controllerPath, string prefix)
    {
        Object[] subAssets = AssetDatabase.LoadAllAssetsAtPath(fbxPath);
        var fbxClips = new Dictionary<string, AnimationClip>();
        foreach (Object obj in subAssets)
        {
            AnimationClip clip = obj as AnimationClip;
            if (clip == null || clip.name.StartsWith("__preview__")) continue;
            string cleanName = clip.name;
            int bar = cleanName.LastIndexOf('|');
            if (bar >= 0) cleanName = cleanName.Substring(bar + 1);
            fbxClips[cleanName] = clip;
        }

        int extracted = 0;
        foreach (string move in MoveNames)
        {
            AnimationClip src;
            if (!fbxClips.TryGetValue(move, out src))
            {
                Debug.LogWarning("[Phase6] Missing FBX clip '" + move + "' in " + fbxPath);
                continue;
            }
            AnimationClip copy = Object.Instantiate(src);
            copy.name = prefix + "_" + move;
            var settings = AnimationUtility.GetAnimationClipSettings(copy);
            settings.loopTime = (move == "Idle");
            AnimationUtility.SetAnimationClipSettings(copy, settings);

            string outPath = ClipFolder + "/" + prefix + "_" + move + ".anim";
            if (AssetDatabase.LoadAssetAtPath<AnimationClip>(outPath) != null)
            {
                AssetDatabase.DeleteAsset(outPath);
            }
            AssetDatabase.CreateAsset(copy, outPath);
            extracted++;
        }
        Debug.Log("[Phase6] Extracted " + extracted + " skeletal clips for " + prefix + " from " + fbxPath);
        BuildController(controllerPath, prefix);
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
            if (clip == null) continue;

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
                back.exitTime = 0.90f;
                back.duration = 0.08f;
            }
        }
        EditorUtility.SetDirty(controller);
    }

    private static void EnsureFolder(string path)
    {
        if (AssetDatabase.IsValidFolder(path)) return;
        string parent = Path.GetDirectoryName(path).Replace('\\', '/');
        string leaf = Path.GetFileName(path);
        EnsureFolder(parent);
        AssetDatabase.CreateFolder(parent, leaf);
    }
}
