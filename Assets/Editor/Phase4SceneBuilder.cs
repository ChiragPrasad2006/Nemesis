// Builds Assets/Scenes/Phase4_LiveArena.unity and the verification screenshot.
// Run from a terminal:
//   Unity.exe -batchmode -projectPath <repo> -executeMethod Phase4SceneBuilder.BuildFromCommandLine -quit -logFile -
using System.IO;
using Nemesis.Boxing;
using UnityEditor;
using UnityEditor.SceneManagement;
using UnityEngine;
using UnityEngine.SceneManagement;
using UnityEngine.UI;

public static class Phase4SceneBuilder
{
    public const string ScenePath = "Assets/Scenes/Phase4_LiveArena.unity";
    public const string ScreenshotPath = "Assets/Screenshots/phase4_live_arena.png";
    private const string RingModelPath = "Assets/Models/Ring/boxing.fbx";
    private const string BlueModelGuid = "50e117b6beade0849917115ed097971b";
    private const string RedModelGuid = "98a68cb6b92f25a46ba80c014bda32d6";

    [MenuItem("Nemesis/Phase 4/Build Live Arena Scene")]
    public static void BuildMenu()
    {
        Build();
        EditorSceneManager.OpenScene(ScenePath);
    }

    public static void BuildFromCommandLine()
    {
        try
        {
            Build();
            Debug.Log("[Phase4] scene built: " + ScenePath);
        }
        catch (System.Exception exc)
        {
            Debug.LogError("[Phase4] scene build failed: " + exc);
            EditorApplication.Exit(1);
        }
    }

    public static void BuildAndCaptureFromCommandLine()
    {
        BuildFromCommandLine();
        CaptureScreenshotFromCommandLine();
    }

    public static void CaptureScreenshotFromCommandLine()
    {
        try
        {
            CaptureScreenshot();
            Debug.Log("[Phase4] screenshot written: " + ScreenshotPath);
        }
        catch (System.Exception exc)
        {
            Debug.LogError("[Phase4] screenshot failed: " + exc);
            EditorApplication.Exit(1);
        }
    }

    private static GameObject LoadModel(string guid)
    {
        string path = AssetDatabase.GUIDToAssetPath(guid);
        if (string.IsNullOrEmpty(path))
        {
            throw new FileNotFoundException("model guid not found: " + guid);
        }
        GameObject asset = AssetDatabase.LoadAssetAtPath<GameObject>(path);
        if (asset == null)
        {
            throw new FileNotFoundException("model not loaded: " + path);
        }
        return asset;
    }

    private static Material MakeMaterial(Color color, float smoothness, float metallic)
    {
        Shader shader = Shader.Find("Standard");
        if (shader == null) shader = Shader.Find("Universal Render Pipeline/Lit");
        var mat = new Material(shader) { name = "Arena_" + ColorUtility.ToHtmlStringRGB(color) };
        mat.color = color;
        if (mat.HasProperty("_Glossiness")) mat.SetFloat("_Glossiness", smoothness);
        if (mat.HasProperty("_Metallic")) mat.SetFloat("_Metallic", metallic);
        return mat;
    }

    public static void Build()
    {
        // Import the ring first so its meta file exists in this run.
        AssetDatabase.ImportAsset(RingModelPath, ImportAssetOptions.ForceSynchronousImport);

        Scene scene = EditorSceneManager.NewScene(NewSceneSetup.EmptyScene, NewSceneMode.Single);

        // --- Floor: exactly 8.0 m x 8.0 m, centered at the origin -------------
        GameObject floor = GameObject.CreatePrimitive(PrimitiveType.Plane);
        floor.name = "RingFloor";
        floor.transform.position = new Vector3(0f, -0.01f, 0f);
        floor.transform.localScale = new Vector3(0.8f, 1f, 0.8f); // Unity plane is 10x10 units
        Renderer floorRenderer = floor.GetComponent<Renderer>();
        floorRenderer.sharedMaterial = MakeMaterial(new Color(0.12f, 0.13f, 0.16f), 0.35f, 0.05f);

        // --- Boxing ring from boxing-ring/source/boxing.fbx -------------------
        GameObject ringAsset = AssetDatabase.LoadAssetAtPath<GameObject>(RingModelPath);
        if (ringAsset != null)
        {
            var ringRoot = new GameObject("BoxingRing");
            GameObject ring = (GameObject)PrefabUtility.InstantiatePrefab(ringAsset);
            ring.name = "RingMesh";
            ring.transform.SetParent(ringRoot.transform, false);

            Renderer[] renderers = ring.GetComponentsInChildren<Renderer>();
            if (renderers.Length > 0)
            {
                // Fit the ring so its outer ropes hug the 8 m floor. The model is
                // ~21.8 m across at its authored scale and 6.8 m tall.
                Bounds bounds = renderers[0].bounds;
                for (int i = 1; i < renderers.Length; i++) bounds.Encapsulate(renderers[i].bounds);
                float footprint = Mathf.Max(bounds.size.x, bounds.size.z, 0.001f);
                const float targetFootprint = 8.6f;
                float factor = targetFootprint / footprint;
                // The FBX root carries a unit-conversion scale; keep it and only
                // apply the fitting factor on top.
                Vector3 baseScale = ring.transform.localScale;
                ring.transform.localScale = baseScale * factor;
                ring.transform.localPosition = new Vector3(
                    -bounds.center.x * factor,
                    -(bounds.center.y - bounds.extents.y) * factor + 0.01f,
                    -bounds.center.z * factor);
                // The model is a raised platform: drop it until its mat top is
                // at y = 0, so the fighters stand on the canvas.
                MeshFilter rootFilter = ring.GetComponent<MeshFilter>();
                if (rootFilter == null) rootFilter = ring.GetComponentInChildren<MeshFilter>();
                if (rootFilter != null && rootFilter.sharedMesh != null)
                {
                    MeshCollider probe = rootFilter.gameObject.AddComponent<MeshCollider>();
                    probe.sharedMesh = rootFilter.sharedMesh;
                    Physics.SyncTransforms();
                    RaycastHit hit;
                    if (Physics.Raycast(new Vector3(0f, 20f, 0f), Vector3.down, out hit, 60f))
                    {
                        ring.transform.localPosition -= new Vector3(0f, hit.point.y, 0f);
                        Debug.Log("[Phase4] ring mat top at " + hit.point.y + " -> dropped to 0");
                    }
                    Object.DestroyImmediate(probe);
                }
                Debug.Log("[Phase4] ring fitted: native=" + bounds.size + " baseScale=" + baseScale +
                          " factor=" + factor);
            }
            else
            {
                Debug.LogWarning("[Phase4] ring model has no renderers");
            }
        }
        else
        {
            Debug.LogWarning("[Phase4] ring model missing at " + RingModelPath + "; using ropes-free floor");
        }

        // --- Fighters ---------------------------------------------------------
        GameObject blueRoot = SpawnFighter("PlayerBodybuilder", BlueModelGuid, new Vector3(-0.9f, 0f, 0f), "blue");
        GameObject redRoot = SpawnFighter("AIFighterRealSteel", RedModelGuid, new Vector3(0.9f, 0f, 0f), "red");

        BoxerController blueController = blueRoot.GetComponent<BoxerController>();
        BoxerController redController = redRoot.GetComponent<BoxerController>();
        blueController.SetOpponent(redRoot.transform);
        redController.SetOpponent(blueRoot.transform);
        // Static preview facing; ProceduralBoxerVisuals takes over in play mode.
        blueRoot.transform.LookAt(new Vector3(redRoot.transform.position.x, blueRoot.transform.position.y, redRoot.transform.position.z));
        redRoot.transform.LookAt(new Vector3(blueRoot.transform.position.x, redRoot.transform.position.y, blueRoot.transform.position.z));

        PlayerInputHandler input = blueRoot.AddComponent<PlayerInputHandler>();

        // --- Arena manager + AI link -----------------------------------------
        var arena = new GameObject("ArenaManager");
        NemesisTcpClient client = arena.AddComponent<NemesisTcpClient>();
        client.host = "127.0.0.1";
        client.port = 5055;
        client.autoConnect = true;

        MatchManager match = arena.AddComponent<MatchManager>();
        match.blue = blueController;
        match.red = redController;
        match.blueInput = input;
        match.aiClient = client;
        match.redStyle = BoxingStyles.Adaptive;
        match.autoStart = true;

        // --- Camera + lights ---------------------------------------------------
        var cameraGo = new GameObject("Main Camera", typeof(Camera), typeof(AudioListener));
        cameraGo.tag = "MainCamera";
        cameraGo.transform.position = new Vector3(0.9f, 2.0f, -6.2f);
        cameraGo.transform.LookAt(new Vector3(0f, 0.95f, 0f));
        Camera cam = cameraGo.GetComponent<Camera>();
        cam.fieldOfView = 45f;
        cam.nearClipPlane = 0.05f;
        cam.farClipPlane = 200f;
        cam.clearFlags = CameraClearFlags.SolidColor;
        cam.backgroundColor = new Color(0.05f, 0.06f, 0.09f);
        cam.allowHDR = true;

        // --- HUD (rendered by the main camera so it also shows in a still) -----
        var canvasGo = new GameObject("ArenaHUD", typeof(Canvas), typeof(CanvasScaler), typeof(ArenaHud));
        Canvas canvas = canvasGo.GetComponent<Canvas>();
        canvas.renderMode = RenderMode.ScreenSpaceCamera;
        canvas.worldCamera = cam;
        canvas.planeDistance = 0.5f;
        CanvasScaler scaler = canvasGo.GetComponent<CanvasScaler>();
        scaler.uiScaleMode = CanvasScaler.ScaleMode.ScaleWithScreenSize;
        scaler.referenceResolution = new Vector2(1920, 1080);
        scaler.matchWidthOrHeight = 0.5f;
        ArenaHud hud = canvasGo.GetComponent<ArenaHud>();
        match.hud = hud;
        hud.Bind(match);

        var keyGo = new GameObject("Key Light", typeof(Light));
        Light key = keyGo.GetComponent<Light>();
        key.type = LightType.Directional;
        key.color = new Color(1f, 0.96f, 0.9f);
        key.intensity = 1.25f;
        key.shadows = LightShadows.Soft;
        keyGo.transform.rotation = Quaternion.Euler(48f, 35f, 0f);

        var fillGo = new GameObject("Fill Light", typeof(Light));
        Light fill = fillGo.GetComponent<Light>();
        fill.type = LightType.Directional;
        fill.color = new Color(0.65f, 0.78f, 1f);
        fill.intensity = 0.6f;
        fillGo.transform.rotation = Quaternion.Euler(25f, -140f, 0f);

        RenderSettings.ambientMode = UnityEngine.Rendering.AmbientMode.Flat;
        RenderSettings.ambientLight = new Color(0.22f, 0.24f, 0.3f);

        Directory.CreateDirectory("Assets/Scenes");
        EditorSceneManager.SaveScene(scene, ScenePath);
        EditorBuildSettings.scenes = new[] { new EditorBuildSettingsScene(ScenePath, true) };
        AssetDatabase.SaveAssets();
        AssetDatabase.Refresh();
    }

    private static GameObject SpawnFighter(string name, string guid, Vector3 position, string tag)
    {
        GameObject asset = LoadModel(guid);
        var root = new GameObject(name);
        root.transform.position = position;

        GameObject model = (GameObject)PrefabUtility.InstantiatePrefab(asset);
        model.name = name + "_Mesh";
        model.transform.SetParent(root.transform, false);

        var controller = root.AddComponent<BoxerController>();
        var visuals = root.AddComponent<ProceduralBoxerVisuals>();
        visuals.floorY = 0f;
        visuals.baseTint = Color.white;
        controller.visualsBehaviour = visuals;
        controller.Configure(tag, new Vector2(position.x, position.z));
        return root;
    }

    // --- Verification screenshot ---------------------------------------------
    public static void CaptureScreenshot()
    {
        Scene scene = EditorSceneManager.OpenScene(ScenePath);
        Camera cam = Camera.main;
        if (cam == null)
        {
            Camera[] cameras = Object.FindObjectsByType<Camera>();
            if (cameras.Length == 0) throw new System.Exception("no camera in scene");
            cam = cameras[0];
        }

        ArenaHud hud = Object.FindAnyObjectByType<ArenaHud>();
        if (hud != null)
        {
            MatchManager match = Object.FindAnyObjectByType<MatchManager>();
            if (match != null) hud.Bind(match);
            hud.ApplyPreviewValues();
            Canvas.ForceUpdateCanvases();
        }

        const int width = 1600;
        const int height = 900;
        RenderTexture rt = new RenderTexture(width, height, 24, RenderTextureFormat.ARGB32);
        RenderTexture previous = RenderTexture.active;
        cam.targetTexture = rt;
        cam.Render();
        RenderTexture.active = rt;

        var tex = new Texture2D(width, height, TextureFormat.RGB24, false);
        tex.ReadPixels(new Rect(0, 0, width, height), 0, 0);
        tex.Apply();

        Directory.CreateDirectory("Assets/Screenshots");
        File.WriteAllBytes(ScreenshotPath, tex.EncodeToPNG());

        cam.targetTexture = null;
        RenderTexture.active = previous;
        Object.DestroyImmediate(rt);
        Object.DestroyImmediate(tex);
        AssetDatabase.Refresh();
    }
}
