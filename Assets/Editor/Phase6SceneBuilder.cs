// Builds Assets/Scenes/Phase6_NemesisArena.unity while keeping Phase4_LiveArena.unity intact.
// Upgrades lighting (arena overhead rig + blue/red corner rims + navy fog),
// replaces overexposed white canvas & neon green ropes with matte textured ring materials,
// adds corner pads + lightweight stadium truss frame, swaps fighters to rigged FBX models
// with real AnimatorControllers, builds sculpted BlueFppArms viewmodel, and wires
// FPP/3PP camera toggle, VFX, procedural audio, and compact HUD.
using System.IO;
using Nemesis.Boxing;
using UnityEditor;
using UnityEditor.Animations;
using UnityEditor.SceneManagement;
using UnityEngine;
using UnityEngine.SceneManagement;
using UnityEngine.UI;

public static class Phase6SceneBuilder
{
    public const string ScenePath = "Assets/Scenes/Phase6_NemesisArena.unity";
    public const string FppScreenshotPath = "Assets/Screenshots/phase6_fpp_combat.png";
    public const string TppScreenshotPath = "Assets/Screenshots/phase6_tpp_arena.png";
    private const string RingModelPath = "Assets/Models/Ring/boxing.fbx";
    private const string PlayerBodyLayerName = "PlayerBody";

    [MenuItem("Nemesis/Phase 6/Build Nemesis Arena Scene")]
    public static void BuildMenu()
    {
        Build();
        EditorSceneManager.OpenScene(ScenePath);
    }

    public static void Build()
    {
        EnsureLayer(PlayerBodyLayerName);
        Phase6AnimationBuilder.Build();

        Directory.CreateDirectory("Assets/Textures");
        Directory.CreateDirectory("Assets/Materials");
        Texture2D canvasTex = BuildCanvasTexture("Assets/Textures/Phase6_RingCanvas.png");

        Material canvasMat = MakeAndSaveMaterial("Assets/Materials/Phase6_Canvas.mat", new Color(0.68f, 0.70f, 0.72f), 0.14f, 0.0f, canvasTex);
        Material ropeMat = MakeAndSaveMaterial("Assets/Materials/Phase6_Ropes.mat", new Color(0.16f, 0.20f, 0.27f), 0.35f, 0.22f, null);
        Material apronMat = MakeAndSaveMaterial("Assets/Materials/Phase6_Apron.mat", new Color(0.06f, 0.07f, 0.10f), 0.18f, 0.05f, null);
        Material trussMat = MakeAndSaveMaterial("Assets/Materials/Phase6_Truss.mat", new Color(0.11f, 0.13f, 0.17f), 0.48f, 0.72f, null);
        Material bluePadMat = MakeAndSaveMaterial("Assets/Materials/Phase6_CornerBlue.mat", new Color(0.14f, 0.36f, 0.85f), 0.35f, 0.05f, null);
        Material redPadMat = MakeAndSaveMaterial("Assets/Materials/Phase6_CornerRed.mat", new Color(0.82f, 0.16f, 0.14f), 0.35f, 0.05f, null);
        Material neutralPadMat = MakeAndSaveMaterial("Assets/Materials/Phase6_CornerNeutral.mat", new Color(0.72f, 0.74f, 0.76f), 0.28f, 0.05f, null);

        Scene scene = EditorSceneManager.NewScene(NewSceneSetup.EmptyScene, NewSceneMode.Single);

        // --- Atmospheric dark-navy arena backdrop & fog (iGPU friendly) --------
        RenderSettings.ambientMode = UnityEngine.Rendering.AmbientMode.Flat;
        RenderSettings.ambientLight = new Color(0.11f, 0.13f, 0.19f);
        RenderSettings.fog = true;
        RenderSettings.fogMode = FogMode.ExponentialSquared;
        RenderSettings.fogColor = new Color(0.03f, 0.045f, 0.08f);
        RenderSettings.fogDensity = 0.032f;

        // --- Arena floor (matte dark skirt below canvas) -----------------------
        GameObject outerFloor = GameObject.CreatePrimitive(PrimitiveType.Plane);
        outerFloor.name = "ArenaOuterFloor";
        outerFloor.transform.position = new Vector3(0f, -0.04f, 0f);
        outerFloor.transform.localScale = new Vector3(6f, 1f, 6f);
        outerFloor.GetComponent<Renderer>().sharedMaterial = apronMat;

        GameObject canvasFloor = GameObject.CreatePrimitive(PrimitiveType.Plane);
        canvasFloor.name = "RingCanvasFloor";
        canvasFloor.transform.position = new Vector3(0f, -0.005f, 0f);
        canvasFloor.transform.localScale = new Vector3(0.80f, 1f, 0.80f);
        canvasFloor.GetComponent<Renderer>().sharedMaterial = canvasMat;

        // --- Boxing ring model with upgraded materials -------------------------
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
                Bounds bounds = renderers[0].bounds;
                for (int i = 1; i < renderers.Length; i++) bounds.Encapsulate(renderers[i].bounds);
                float footprint = Mathf.Max(bounds.size.x, bounds.size.z, 0.001f);
                const float targetFootprint = 8.6f;
                float factor = targetFootprint / footprint;
                ring.transform.localScale = ring.transform.localScale * factor;
                ring.transform.localPosition = new Vector3(
                    -bounds.center.x * factor,
                    -(bounds.center.y - bounds.extents.y) * factor + 0.01f,
                    -bounds.center.z * factor);

                MeshFilter rf = ring.GetComponentInChildren<MeshFilter>();
                if (rf != null && rf.sharedMesh != null)
                {
                    MeshCollider probe = rf.gameObject.AddComponent<MeshCollider>();
                    probe.sharedMesh = rf.sharedMesh;
                    Physics.SyncTransforms();
                    RaycastHit hit;
                    if (Physics.Raycast(new Vector3(0f, 20f, 0f), Vector3.down, out hit, 60f))
                    {
                        ring.transform.localPosition -= new Vector3(0f, hit.point.y, 0f);
                    }
                    Object.DestroyImmediate(probe);
                }

                // Override flat white canvas & neon green ropes materials!
                foreach (var r in renderers)
                {
                    var mats = r.sharedMaterials;
                    for (int i = 0; i < mats.Length; i++)
                    {
                        if (mats[i] == null) continue;
                        string mn = mats[i].name.ToLowerInvariant();
                        if (mn.Contains("ring")) mats[i] = canvasMat;
                        else if (mn.Contains("amod")) mats[i] = ropeMat;
                        else mats[i] = apronMat;
                    }
                    r.sharedMaterials = mats;
                }
            }
        }

        // --- Colored corner pads (Blue, Red, 2 Neutral) ------------------------
        BuildCornerPads(bluePadMat, redPadMat, neutralPadMat);

        // --- Lightweight stadium steel truss & overhead light rig --------------
        BuildOverheadRig(trussMat);

        // --- Fighters (clean OBJ models + root/torso pose AnimatorControllers) -
        GameObject blueRoot = SpawnRiggedFighter(
            "PlayerBodybuilder",
            "Assets/Models/Boxers/PlayerOBJ/PlayerBodybuilder.obj",
            Phase6AnimationBuilder.BlueController,
            new Vector3(-0.9f, 0f, 0f),
            "blue",
            1.80f);
        GameObject redRoot = SpawnRiggedFighter(
            "AIFighterRealSteel",
            "Assets/Models/Boxers/AIOBJ/AIFighterRealSteel.obj",
            Phase6AnimationBuilder.RedController,
            new Vector3(0.9f, 0f, 0f),
            "red",
            1.82f);

        // Assign Blue's 3rd-person body renderers to PlayerBody layer so FPP camera hides them.
        int bodyLayer = LayerMask.NameToLayer(PlayerBodyLayerName);
        if (bodyLayer >= 0) SetLayerRecursive(blueRoot.transform.GetChild(0).gameObject, bodyLayer);

        BoxerController blueCtrl = blueRoot.GetComponent<BoxerController>();
        BoxerController redCtrl = redRoot.GetComponent<BoxerController>();
        blueCtrl.SetOpponent(redRoot.transform);
        redCtrl.SetOpponent(blueRoot.transform);
        blueRoot.transform.LookAt(new Vector3(redRoot.transform.position.x, 0f, redRoot.transform.position.z));
        redRoot.transform.LookAt(new Vector3(blueRoot.transform.position.x, 0f, blueRoot.transform.position.z));
        PlayerInputHandler input = blueRoot.AddComponent<PlayerInputHandler>();

        // --- Main Camera + FPP Viewmodel (BlueFppArms) -------------------------
        var cameraGo = new GameObject("Main Camera", typeof(Camera), typeof(AudioListener), typeof(BoxerCameraController));
        cameraGo.tag = "MainCamera";
        Camera cam = cameraGo.GetComponent<Camera>();
        cam.fieldOfView = 64f;
        cam.nearClipPlane = 0.03f;
        cam.farClipPlane = 120f;
        cam.clearFlags = CameraClearFlags.SolidColor;
        cam.backgroundColor = new Color(0.03f, 0.045f, 0.08f);
        cam.allowHDR = true;

        GameObject fppArms = BuildFppArms(cameraGo.transform);
        AnimatedBoxerVisuals blueVis = blueRoot.GetComponent<AnimatedBoxerVisuals>();
        if (blueVis != null) blueVis.fppAnimator = fppArms.GetComponent<Animator>();

        BoxerCameraController camCtrl = cameraGo.GetComponent<BoxerCameraController>();
        camCtrl.blue = blueCtrl;
        camCtrl.red = redCtrl;
        camCtrl.fppArmsRoot = fppArms;
        camCtrl.playerBodyLayerName = PlayerBodyLayerName;
        camCtrl.startInFpp = true;
        camCtrl.SetMode(true, true);

        // --- Arena Manager + VFX + Audio + TCP Client --------------------------
        var arena = new GameObject("ArenaManager");
        NemesisTcpClient client = arena.AddComponent<NemesisTcpClient>();
        client.host = "127.0.0.1";
        client.port = 5055;
        client.autoConnect = true;

        ImpactVfxController vfx = arena.AddComponent<ImpactVfxController>();
        BoxingAudioController audioCtrl = arena.AddComponent<BoxingAudioController>();

        MatchManager match = arena.AddComponent<MatchManager>();
        match.blue = blueCtrl;
        match.red = redCtrl;
        match.blueInput = input;
        match.aiClient = client;
        match.vfx = vfx;
        match.audioController = audioCtrl;
        match.cameraController = camCtrl;
        match.redStyle = BoxingStyles.Adaptive;
        match.autoStart = true;

        // --- HUD ---------------------------------------------------------------
        var canvasGo = new GameObject("ArenaHUD", typeof(Canvas), typeof(CanvasScaler), typeof(ArenaHud));
        Canvas canvas = canvasGo.GetComponent<Canvas>();
        canvas.renderMode = RenderMode.ScreenSpaceCamera;
        canvas.worldCamera = cam;
        canvas.planeDistance = 0.12f;
        CanvasScaler scaler = canvasGo.GetComponent<CanvasScaler>();
        scaler.uiScaleMode = CanvasScaler.ScaleMode.ScaleWithScreenSize;
        scaler.referenceResolution = new Vector2(1920, 1080);
        scaler.matchWidthOrHeight = 0.5f;
        ArenaHud hud = canvasGo.GetComponent<ArenaHud>();
        match.hud = hud;
        hud.Bind(match);
        hud.ApplyPreviewValues();

        Directory.CreateDirectory("Assets/Scenes");
        EditorSceneManager.SaveScene(scene, ScenePath);
        AssetDatabase.SaveAssets();
        AssetDatabase.Refresh();
        Debug.Log("[Phase6] Scene built and saved: " + ScenePath);
    }

    public static void CaptureScreenshots()
    {
        Scene scene = EditorSceneManager.OpenScene(ScenePath);
        Camera cam = Camera.main;
        BoxerCameraController camCtrl = Object.FindAnyObjectByType<BoxerCameraController>();
        ArenaHud hud = Object.FindAnyObjectByType<ArenaHud>();
        MatchManager match = Object.FindAnyObjectByType<MatchManager>();
        if (hud != null && match != null) hud.Bind(match);

        if (camCtrl != null)
        {
            camCtrl.SetMode(true, true);
            if (hud != null) hud.ApplyPreviewValues();
            RenderToPng(cam, FppScreenshotPath, 1600, 900);

            camCtrl.SetMode(false, true);
            if (hud != null) hud.ApplyPreviewValues();
            RenderToPng(cam, TppScreenshotPath, 1600, 900);

            camCtrl.SetMode(true, true);
        }
        AssetDatabase.Refresh();
    }

    public static void RenderToPng(Camera cam, string path, int width, int height)
    {
        Canvas.ForceUpdateCanvases();
        RenderTexture rt = new RenderTexture(width, height, 24, RenderTextureFormat.ARGB32);
        RenderTexture prev = RenderTexture.active;
        cam.targetTexture = rt;
        cam.Render();
        RenderTexture.active = rt;
        var tex = new Texture2D(width, height, TextureFormat.RGB24, false);
        tex.ReadPixels(new Rect(0, 0, width, height), 0, 0);
        tex.Apply();
        Directory.CreateDirectory(Path.GetDirectoryName(path));
        File.WriteAllBytes(path, tex.EncodeToPNG());
        cam.targetTexture = null;
        RenderTexture.active = prev;
        Object.DestroyImmediate(rt);
        Object.DestroyImmediate(tex);
    }

    private static void BuildCornerPads(Material blueMat, Material redMat, Material neutralMat)
    {
        var root = new GameObject("CornerPads");
        Vector3[] positions =
        {
            new Vector3(-3.82f, 0.78f, -3.82f),
            new Vector3( 3.82f, 0.78f,  3.82f),
            new Vector3(-3.82f, 0.78f,  3.82f),
            new Vector3( 3.82f, 0.78f, -3.82f),
        };
        Material[] mats = { blueMat, redMat, neutralMat, neutralMat };
        string[] names = { "BlueCornerPad", "RedCornerPad", "NeutralCornerPad_A", "NeutralCornerPad_B" };

        for (int i = 0; i < 4; i++)
        {
            GameObject pad = GameObject.CreatePrimitive(PrimitiveType.Cylinder);
            pad.name = names[i];
            pad.transform.SetParent(root.transform, false);
            pad.transform.position = positions[i];
            pad.transform.localScale = new Vector3(0.24f, 0.68f, 0.24f);
            pad.GetComponent<Renderer>().sharedMaterial = mats[i];
            Object.DestroyImmediate(pad.GetComponent<Collider>());
        }
    }

    private static void BuildOverheadRig(Material trussMat)
    {
        var rig = new GameObject("OverheadLightingRig");

        // Square steel truss frame floating above the ring.
        float y = 5.4f;
        float half = 4.0f;
        float thick = 0.16f;
        Vector3[] barPos =
        {
            new Vector3(0f, y, -half), new Vector3(0f, y, half),
            new Vector3(-half, y, 0f), new Vector3(half, y, 0f),
        };
        Vector3[] barScale =
        {
            new Vector3(half * 2f, thick, thick), new Vector3(half * 2f, thick, thick),
            new Vector3(thick, thick, half * 2f), new Vector3(thick, thick, half * 2f),
        };
        for (int i = 0; i < 4; i++)
        {
            GameObject bar = GameObject.CreatePrimitive(PrimitiveType.Cube);
            bar.name = "TrussBar_" + i;
            bar.transform.SetParent(rig.transform, false);
            bar.transform.position = barPos[i];
            bar.transform.localScale = barScale[i];
            bar.GetComponent<Renderer>().sharedMaterial = trussMat;
            Object.DestroyImmediate(bar.GetComponent<Collider>());
        }

        // Primary warm overhead spotlight centered on the fighters.
        var mainSpotGo = new GameObject("MainRingSpot", typeof(Light));
        mainSpotGo.transform.SetParent(rig.transform, false);
        mainSpotGo.transform.position = new Vector3(0f, 5.2f, 0f);
        mainSpotGo.transform.rotation = Quaternion.Euler(90f, 0f, 0f);
        Light mainSpot = mainSpotGo.GetComponent<Light>();
        mainSpot.type = LightType.Spot;
        mainSpot.color = new Color(1f, 0.94f, 0.84f);
        mainSpot.intensity = 4.2f;
        mainSpot.range = 16f;
        mainSpot.spotAngle = 82f;
        mainSpot.innerSpotAngle = 36f;
        mainSpot.shadows = LightShadows.Soft;

        // Secondary soft fill directional (low intensity so ring never washes out).
        var fillGo = new GameObject("ArenaSoftFill", typeof(Light));
        fillGo.transform.SetParent(rig.transform, false);
        fillGo.transform.rotation = Quaternion.Euler(42f, -35f, 0f);
        Light fill = fillGo.GetComponent<Light>();
        fill.type = LightType.Directional;
        fill.color = new Color(0.72f, 0.80f, 0.96f);
        fill.intensity = 0.48f;
        fill.shadows = LightShadows.None;

        // Cool-blue rim light on Blue's corner.
        var blueRimGo = new GameObject("BlueCornerRim", typeof(Light));
        blueRimGo.transform.SetParent(rig.transform, false);
        blueRimGo.transform.position = new Vector3(-3.8f, 3.1f, -2.2f);
        blueRimGo.transform.LookAt(new Vector3(-0.6f, 1.1f, 0f));
        Light blueRim = blueRimGo.GetComponent<Light>();
        blueRim.type = LightType.Spot;
        blueRim.color = new Color(0.32f, 0.62f, 1f);
        blueRim.intensity = 3.2f;
        blueRim.range = 11f;
        blueRim.spotAngle = 58f;
        blueRim.shadows = LightShadows.None;

        // Subtle red rim light on Red's corner.
        var redRimGo = new GameObject("RedCornerRim", typeof(Light));
        redRimGo.transform.SetParent(rig.transform, false);
        redRimGo.transform.position = new Vector3(3.8f, 3.1f, 2.2f);
        redRimGo.transform.LookAt(new Vector3(0.6f, 1.1f, 0f));
        Light redRim = redRimGo.GetComponent<Light>();
        redRim.type = LightType.Spot;
        redRim.color = new Color(1f, 0.30f, 0.24f);
        redRim.intensity = 3.6f;
        redRim.range = 11f;
        redRim.spotAngle = 58f;
        redRim.shadows = LightShadows.None;
    }

    private static GameObject SpawnRiggedFighter(
        string name,
        string modelPath,
        string controllerPath,
        Vector3 position,
        string tag,
        float targetHeight)
    {
        GameObject asset = AssetDatabase.LoadAssetAtPath<GameObject>(modelPath);
        if (asset == null) throw new FileNotFoundException("Rigged model not found: " + modelPath);

        var root = new GameObject(name);
        root.transform.position = position;

        GameObject model = (GameObject)PrefabUtility.InstantiatePrefab(asset);
        model.name = name + "_Rig";
        model.transform.SetParent(root.transform, false);

        // Normalize model height to ~targetHeight and plant feet at y = 0.
        Renderer[] rends = model.GetComponentsInChildren<Renderer>(true);
        if (rends.Length > 0)
        {
            Bounds b = rends[0].bounds;
            for (int i = 1; i < rends.Length; i++) b.Encapsulate(rends[i].bounds);
            float h = Mathf.Max(b.size.y, 0.001f);
            float s = targetHeight / h;
            model.transform.localScale = model.transform.localScale * s;

            // Recompute bounds after scaling to plant feet cleanly.
            b = rends[0].bounds;
            for (int i = 1; i < rends.Length; i++) b.Encapsulate(rends[i].bounds);
            model.transform.localPosition -= new Vector3(0f, b.min.y, 0f);
        }

        Animator anim = model.GetComponent<Animator>();
        if (anim == null) anim = model.AddComponent<Animator>();
        anim.runtimeAnimatorController = AssetDatabase.LoadAssetAtPath<AnimatorController>(controllerPath);
        anim.applyRootMotion = false;
        anim.cullingMode = AnimatorCullingMode.AlwaysAnimate;

        var controller = root.AddComponent<BoxerController>();
        var visuals = root.AddComponent<AnimatedBoxerVisuals>();
        visuals.bodyAnimator = anim;
        visuals.floorY = 0f;
        visuals.baseTint = Color.white;
        controller.visualsBehaviour = visuals;
        controller.Configure(tag, new Vector2(position.x, position.z));
        return root;
    }

    private static GameObject BuildFppArms(Transform camTransform)
    {
        var root = new GameObject("BlueFppArms");
        root.transform.SetParent(camTransform, false);
        root.transform.localPosition = Vector3.zero;
        root.transform.localRotation = Quaternion.identity;

        Material skinMat = MakeAndSaveMaterial("Assets/Materials/Phase6_FppSkin.mat", new Color(0.56f, 0.37f, 0.26f), 0.26f, 0.02f, null);
        Material gloveMat = MakeAndSaveMaterial("Assets/Materials/Phase6_FppGloveBlue.mat", new Color(0.11f, 0.34f, 0.88f), 0.52f, 0.10f, null);
        Material wrapMat = MakeAndSaveMaterial("Assets/Materials/Phase6_FppWrap.mat", new Color(0.86f, 0.88f, 0.92f), 0.18f, 0.0f, null);

        BuildSingleFppArm(root.transform, "LeftArm", new Vector3(-0.24f, -0.22f, 0.44f), skinMat, gloveMat, wrapMat, true);
        BuildSingleFppArm(root.transform, "RightArm", new Vector3(0.24f, -0.23f, 0.42f), skinMat, gloveMat, wrapMat, false);

        Animator anim = root.AddComponent<Animator>();
        anim.runtimeAnimatorController = AssetDatabase.LoadAssetAtPath<AnimatorController>(Phase6AnimationBuilder.FppController);
        anim.applyRootMotion = false;
        anim.cullingMode = AnimatorCullingMode.AlwaysAnimate;
        return root;
    }

    private static void BuildSingleFppArm(
        Transform parent,
        string name,
        Vector3 localPos,
        Material skinMat,
        Material gloveMat,
        Material wrapMat,
        bool isLeft)
    {
        var arm = new GameObject(name);
        arm.transform.SetParent(parent, false);
        arm.transform.localPosition = localPos;
        arm.transform.localRotation = Quaternion.identity;

        // Muscular forearm leading backward toward the camera.
        GameObject forearm = GameObject.CreatePrimitive(PrimitiveType.Capsule);
        forearm.name = name + "_Forearm";
        forearm.transform.SetParent(arm.transform, false);
        forearm.transform.localPosition = new Vector3(isLeft ? -0.04f : 0.04f, -0.10f, -0.16f);
        forearm.transform.localRotation = Quaternion.Euler(68f, isLeft ? 16f : -16f, 0f);
        forearm.transform.localScale = new Vector3(0.088f, 0.165f, 0.095f);
        forearm.GetComponent<Renderer>().sharedMaterial = skinMat;
        Object.DestroyImmediate(forearm.GetComponent<Collider>());

        // Wrist wrap cuff.
        GameObject wrap = GameObject.CreatePrimitive(PrimitiveType.Cylinder);
        wrap.name = name + "_Wrap";
        wrap.transform.SetParent(arm.transform, false);
        wrap.transform.localPosition = new Vector3(0f, -0.02f, -0.04f);
        wrap.transform.localRotation = Quaternion.Euler(82f, 0f, 0f);
        wrap.transform.localScale = new Vector3(0.095f, 0.036f, 0.095f);
        wrap.GetComponent<Renderer>().sharedMaterial = wrapMat;
        Object.DestroyImmediate(wrap.GetComponent<Collider>());

        // Padded Blue boxing glove.
        GameObject glove = GameObject.CreatePrimitive(PrimitiveType.Sphere);
        glove.name = name + "_Glove";
        glove.transform.SetParent(arm.transform, false);
        glove.transform.localPosition = new Vector3(0f, 0.01f, 0.045f);
        glove.transform.localScale = new Vector3(0.145f, 0.135f, 0.175f);
        glove.GetComponent<Renderer>().sharedMaterial = gloveMat;
        Object.DestroyImmediate(glove.GetComponent<Collider>());

        // Thumb lobe for unmistakable boxing glove silhouette.
        GameObject thumb = GameObject.CreatePrimitive(PrimitiveType.Sphere);
        thumb.name = name + "_Thumb";
        thumb.transform.SetParent(glove.transform, false);
        thumb.transform.localPosition = new Vector3(isLeft ? 0.36f : -0.36f, -0.10f, -0.06f);
        thumb.transform.localScale = new Vector3(0.45f, 0.42f, 0.56f);
        thumb.GetComponent<Renderer>().sharedMaterial = gloveMat;
        Object.DestroyImmediate(thumb.GetComponent<Collider>());
    }

    private static Texture2D BuildCanvasTexture(string assetPath)
    {
        const int sz = 512;
        var tex = new Texture2D(sz, sz, TextureFormat.RGB24, true);
        var rng = new System.Random(42);
        Color baseCol = new Color(0.66f, 0.68f, 0.71f);
        Color lineCol = new Color(0.22f, 0.28f, 0.38f);
        Color redRing = new Color(0.58f, 0.20f, 0.18f);

        for (int y = 0; y < sz; y++)
        {
            for (int x = 0; x < sz; x++)
            {
                float grain = ((float)rng.NextDouble() - 0.5f) * 0.035f;
                float weave = ((x % 4 == 0) || (y % 4 == 0)) ? -0.012f : 0.008f;
                Color c = new Color(
                    Mathf.Clamp01(baseCol.r + grain + weave),
                    Mathf.Clamp01(baseCol.g + grain + weave),
                    Mathf.Clamp01(baseCol.b + grain + weave));

                float nx = (x / (float)sz) - 0.5f;
                float ny = (y / (float)sz) - 0.5f;
                float r = Mathf.Sqrt(nx * nx + ny * ny);
                if (r > 0.21f && r < 0.222f) c = Color.Lerp(c, lineCol, 0.65f);
                if (r > 0.16f && r < 0.168f) c = Color.Lerp(c, redRing, 0.45f);
                // Subtle outer border line.
                if (Mathf.Abs(nx) > 0.46f || Mathf.Abs(ny) > 0.46f) c = Color.Lerp(c, lineCol, 0.45f);

                tex.SetPixel(x, y, c);
            }
        }
        tex.Apply();
        File.WriteAllBytes(assetPath, tex.EncodeToPNG());
        Object.DestroyImmediate(tex);
        AssetDatabase.ImportAsset(assetPath, ImportAssetOptions.ForceSynchronousImport);
        return AssetDatabase.LoadAssetAtPath<Texture2D>(assetPath);
    }

    private static Material MakeAndSaveMaterial(string path, Color color, float smoothness, float metallic, Texture2D tex)
    {
        Material mat = AssetDatabase.LoadAssetAtPath<Material>(path);
        if (mat == null)
        {
            Shader shader = Shader.Find("Standard");
            if (shader == null) shader = Shader.Find("Universal Render Pipeline/Lit");
            mat = new Material(shader);
            AssetDatabase.CreateAsset(mat, path);
        }
        mat.color = color;
        if (mat.HasProperty("_Glossiness")) mat.SetFloat("_Glossiness", smoothness);
        if (mat.HasProperty("_Metallic")) mat.SetFloat("_Metallic", metallic);
        if (tex != null) mat.mainTexture = tex;
        EditorUtility.SetDirty(mat);
        return mat;
    }

    private static void EnsureLayer(string layerName)
    {
        SerializedObject tagManager = new SerializedObject(AssetDatabase.LoadAllAssetsAtPath("ProjectSettings/TagManager.asset")[0]);
        SerializedProperty layers = tagManager.FindProperty("layers");
        for (int i = 8; i < layers.arraySize; i++)
        {
            if (layers.GetArrayElementAtIndex(i).stringValue == layerName) return;
        }
        for (int i = 8; i < layers.arraySize; i++)
        {
            SerializedProperty sp = layers.GetArrayElementAtIndex(i);
            if (string.IsNullOrEmpty(sp.stringValue))
            {
                sp.stringValue = layerName;
                tagManager.ApplyModifiedProperties();
                return;
            }
        }
    }

    private static void SetLayerRecursive(GameObject go, int layer)
    {
        go.layer = layer;
        foreach (Transform child in go.transform)
        {
            SetLayerRecursive(child.gameObject, layer);
        }
    }
}
