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

    private static readonly string[] LocomotionMoves =
    {
        "Idle", "StepIn", "StepOut", "CircleL", "CircleR", "BackDash", "CutIn",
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
        var missing = new List<string>();
        foreach (string move in MoveNames)
        {
            AnimationClip src;
            if (!fbxClips.TryGetValue(move, out src))
            {
                missing.Add(move);
                continue;
            }
            AnimationClip copy = Object.Instantiate(src);
            copy.name = prefix + "_" + move;
            var settings = AnimationUtility.GetAnimationClipSettings(copy);
            settings.loopTime = (move == "Idle" || System.Array.IndexOf(LocomotionMoves, move) >= 0);
            AnimationUtility.SetAnimationClipSettings(copy, settings);

            string outPath = ClipFolder + "/" + prefix + "_" + move + ".anim";
            AnimationClip existing = AssetDatabase.LoadAssetAtPath<AnimationClip>(outPath);
            if (existing != null)
            {
                // Copy into the existing main asset so references and its GUID stay stable.
                EditorUtility.CopySerialized(copy, existing);
                existing.name = prefix + "_" + move;
                Object.DestroyImmediate(copy);
            }
            else
            {
                AssetDatabase.CreateAsset(copy, outPath);
            }
            extracted++;
        }
        if (missing.Count > 0)
            throw new InvalidDataException("[Phase6] FBX " + fbxPath + " is missing required clips: " + string.Join(", ", missing.ToArray()));
        Debug.Log("[Phase6] Extracted " + extracted + " skeletal clips for " + prefix + " from " + fbxPath);
        BuildController(controllerPath, prefix);
    }

    private static void BuildController(string controllerPath, string prefix)
    {
        var controller = AssetDatabase.LoadAssetAtPath<AnimatorController>(controllerPath);
        if (controller == null)
        {
            controller = AnimatorController.CreateAnimatorControllerAtPath(controllerPath);
        }
        AnimatorStateMachine sm = controller.layers[0].stateMachine;
        foreach (ChildAnimatorState child in sm.states)
            sm.RemoveState(child.state);
        foreach (ChildAnimatorStateMachine child in sm.stateMachines)
            sm.RemoveStateMachine(child.stateMachine);
        foreach (Object subAsset in AssetDatabase.LoadAllAssetsAtPath(controllerPath))
        {
            BlendTree oldTree = subAsset as BlendTree;
            if (oldTree == null) continue;
            AssetDatabase.RemoveObjectFromAsset(oldTree);
            Object.DestroyImmediate(oldTree, true);
        }
        controller.parameters = new AnimatorControllerParameter[0];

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
            // Keep the resting state as a 2D directional locomotion blend tree.
            // Runtime local input uses X=right and Y=forward, smoothly damped by
            // AnimatedBoxerVisuals. The individual move states remain addressable
            // for token-driven pivots, defense, strikes and reactions.
            var locomotion = new BlendTree
            {
                name = prefix + "_Locomotion",
                blendType = BlendTreeType.SimpleDirectional2D,
                blendParameter = "LocomotionX",
                blendParameterY = "LocomotionY",
                useAutomaticThresholds = false,
            };
            AssetDatabase.AddObjectToAsset(locomotion, controller);
            controller.AddParameter("LocomotionX", AnimatorControllerParameterType.Float);
            controller.AddParameter("LocomotionY", AnimatorControllerParameterType.Float);
            var positions = new Dictionary<string, Vector2>
            {
                { "Idle", Vector2.zero }, { "StepIn", Vector2.up },
                { "StepOut", Vector2.down }, { "CircleL", Vector2.left },
                { "CircleR", Vector2.right }, { "BackDash", Vector2.down * 0.72f + Vector2.left * 0.45f },
                { "CutIn", Vector2.up * 0.72f + Vector2.right * 0.45f },
            };
            locomotion.AddChild(AssetDatabase.LoadAssetAtPath<AnimationClip>(ClipFolder + "/" + prefix + "_Idle.anim"), Vector2.zero);
            foreach (string move in LocomotionMoves)
            {
                if (move == "Idle") continue;
                AnimationClip clip = AssetDatabase.LoadAssetAtPath<AnimationClip>(ClipFolder + "/" + prefix + "_" + move + ".anim");
                if (clip != null) locomotion.AddChild(clip, positions[move]);
            }
            idle.motion = locomotion;

            sm.defaultState = idle;
            foreach (ChildAnimatorState cs in sm.states)
            {
                if (cs.state == idle || cs.state.name == "Knockdown" ||
                    cs.state.name == "GuardHi" || cs.state.name == "GuardLo") continue;
                var back = cs.state.AddTransition(idle);
                back.hasExitTime = true;
                back.exitTime = 0.90f;
                back.duration = 0.12f;
                back.hasFixedDuration = true;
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
