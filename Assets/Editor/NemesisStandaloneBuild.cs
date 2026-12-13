#if UNITY_EDITOR
using System.IO;
using Nemesis.Boxing;
using UnityEditor;
using UnityEditor.Build.Reporting;
using UnityEditor.SceneManagement;
using UnityEngine;
using UnityEngine.SceneManagement;

namespace Nemesis.Editor
{
    /// <summary>Generates the front-end scene and builds the standalone Windows player.</summary>
    public static class NemesisStandaloneBuild
    {
        private const string MenuScenePath = "Assets/Scenes/MainMenu.unity";
        private const string ArenaScenePath = "Assets/Scenes/Phase6_NemesisArena.unity";

        [MenuItem("Nemesis/Generate Main Menu Scene")]
        public static void GenerateMainMenuScene()
        {
            Scene scene = EditorSceneManager.NewScene(NewSceneSetup.EmptyScene, NewSceneMode.Single);
            var cameraObject = new GameObject("Main Camera");
            Camera camera = cameraObject.AddComponent<Camera>();
            camera.clearFlags = CameraClearFlags.SolidColor;
            camera.backgroundColor = new Color(0.035f, 0.045f, 0.065f);
            cameraObject.AddComponent<AudioListener>();
            camera.transform.position = new Vector3(0f, 1.36f, -1.76f);
            camera.fieldOfView = 39f;
            var portrait = (GameObject)PrefabUtility.InstantiatePrefab(
                AssetDatabase.LoadAssetAtPath<GameObject>(Phase6AnimationBuilder.RedModelPath));
            portrait.transform.position = new Vector3(0.52f, 0f, 0f);
            portrait.transform.rotation = Quaternion.Euler(0f, 220f, 0f);
            var animator = portrait.GetComponent<Animator>();
            if (animator == null) animator = portrait.AddComponent<Animator>();
            animator.runtimeAnimatorController = AssetDatabase.LoadAssetAtPath<RuntimeAnimatorController>(
                Phase6AnimationBuilder.RedController);
            animator.applyRootMotion = false;
            RenderSettings.ambientMode = UnityEngine.Rendering.AmbientMode.Flat;
            RenderSettings.ambientLight = new Color(.15f, .18f, .25f);
            StudioLight("Cool key", new Vector3(30, 35, 0), new Color(.70f, .85f, 1f), 1.15f);
            StudioLight("Amber rim", new Vector3(12, -138, 0), new Color(1f, .43f, .18f), 2.1f);
            var menuObject = new GameObject("Main Menu");
            menuObject.AddComponent<MainMenu>();
            EditorSceneManager.SaveScene(scene, MenuScenePath);
            ConfigureSceneList();
            AssetDatabase.SaveAssets();
            Debug.Log("Generated " + MenuScenePath);
        }

        [MenuItem("Nemesis/Build Standalone Windows")]
        public static void BuildWindows()
        {
            if (!File.Exists(MenuScenePath)) GenerateMainMenuScene();
            ConfigureSceneList();
            string output = Path.GetFullPath("Builds/Nemesis/Nemesis.exe");
            Directory.CreateDirectory(Path.GetDirectoryName(output));
            var options = new BuildPlayerOptions
            {
                scenes = new[] { MenuScenePath, ArenaScenePath },
                locationPathName = output,
                target = BuildTarget.StandaloneWindows64,
                options = BuildOptions.None,
            };
            BuildReport report = BuildPipeline.BuildPlayer(options);
            if (report.summary.result != BuildResult.Succeeded)
                throw new System.Exception("Nemesis Windows build failed: " + report.summary.totalErrors + " errors");
            Debug.Log("Nemesis build succeeded: " + output + " (" + report.summary.totalSize + " bytes)");
        }

        private static void StudioLight(string name, Vector3 rotation, Color color, float intensity)
        {
            var light = new GameObject(name).AddComponent<Light>();
            light.type = LightType.Directional;
            light.transform.rotation = Quaternion.Euler(rotation);
            light.color = color;
            light.intensity = intensity;
        }

        private static void ConfigureSceneList()
        {
            if (!File.Exists(ArenaScenePath))
                throw new FileNotFoundException("Arena scene is missing", ArenaScenePath);
            EditorBuildSettings.scenes = new[]
            {
                new EditorBuildSettingsScene(MenuScenePath, true),
                new EditorBuildSettingsScene(ArenaScenePath, true),
            };
        }
    }
}
#endif
