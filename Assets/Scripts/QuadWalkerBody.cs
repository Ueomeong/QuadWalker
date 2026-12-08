using UnityEngine;
#if ENABLE_INPUT_SYSTEM
using UnityEngine.InputSystem;
#endif

/// <summary>
/// 4족 로봇(몸통 + 엉덩이 관절 4개 + 다리 4개)을 Play 시 자동으로 생성하고,
/// 키보드로 관절을 직접 움직여 볼 수 있게 하는 스크립트.
/// 나중에 ML-Agents Agent 스크립트가 이 컴포넌트를 통해 관측/행동을 주고받는다.
///
/// 좌표 규칙: 이 오브젝트의 위치 = 바닥 높이의 스폰 지점, 이 오브젝트의 +Z = 전진 방향.
/// 관절 축: 몸통의 X축(좌우축) → 다리가 앞뒤로 흔들린다.
/// </summary>
public class QuadWalkerBody : MonoBehaviour
{
    [Header("몸통")]
    public Vector3 bodySize = new Vector3(1.0f, 0.2f, 1.0f);
    public float bodyMass = 5f;

    [Header("다리")]
    public float legLength = 0.8f;
    public float legRadius = 0.08f;
    public float legMass = 1f;
    [Tooltip("다리를 바깥쪽으로 벌리는 각도 (드라군 느낌, 옆으로 넘어지는 것 방지)")]
    public float splayDeg = 15f;
    [Tooltip("관절 가동 범위: ±이 각도")]
    public float jointLimitDeg = 45f;

    [Header("관절 드라이브 (목표 각도를 따라가는 스프링)")]
    public float stiffness = 1000f;
    public float damping = 100f;
    public float forceLimit = 300f;

    [Header("수동 테스트")]
    public bool manualControl = true;
    public float keySpeedDegPerSec = 90f;
    [Tooltip("T키 자동 걸음의 진폭. 로봇이 뒤로 가면 음수로 바꿔볼 것")]
    public float gaitAmpDeg = 30f;
    public float gaitFreqHz = 1.5f;
    [Tooltip("두 대각선 다리 쌍(FL+BR, FR+BL) 사이의 위상 차이")]
    public float gaitPhaseOffsetDeg = 90f;
    public bool cameraFollow = true;
    public bool showHud = true;

    // ---- 외부(Agent)에서 쓸 것들 ----
    public ArticulationBody Root { get; private set; }
    public ArticulationBody[] Legs { get; private set; } // 0:FL 1:FR 2:BL 3:BR

    public float ForwardSpeed => Vector3.Dot(Root.linearVelocity, forwardDir);
    public float ForwardProgress => Vector3.Dot(Root.transform.position - spawnPos, forwardDir);
    public float LateralOffset => Vector3.Dot(Root.transform.position - spawnPos, spawnRot * Vector3.right); // +: 오른쪽으로 벗어남
    public float HeadingCos => Vector3.Dot(Root.transform.forward, forwardDir); // 1: 정면, 0: 옆을 봄, -1: 뒤를 봄
    public float Height => Root.transform.position.y - transform.position.y;
    public float Uprightness => Root.transform.up.y; // 1: 똑바로, 0: 옆으로 누움, -1: 뒤집힘
    public float JointAngleDeg(int i) => Legs[i].jointPosition[0] * Mathf.Rad2Deg; // jointPosition은 라디안
    public float JointVelocityRad(int i) => Legs[i].jointVelocity[0];

    /// <summary>트랙 방향 대비 몸통이 돌아간 각도 (라디안, +: 오른쪽으로 돎)</summary>
    public float YawErrorRad
    {
        get
        {
            Vector3 f = Root.transform.forward; f.y = 0f;
            if (f.sqrMagnitude < 1e-6f) return 0f;
            return Vector3.SignedAngle(forwardDir, f, Vector3.up) * Mathf.Deg2Rad;
        }
    }

    /// <summary>i번 다리 발끝이 바닥에 닿았는지 (발끝 반구 중심 높이로 판정)</summary>
    public bool FootContact(int i)
    {
        var m = LegMeshes[i];
        Vector3 tipCenter = m.TransformPoint(Vector3.down) + m.up * legRadius; // 캡슐 메시 바닥(로컬 y=-1)에서 반지름만큼 위
        return tipCenter.y - transform.position.y < legRadius + 0.02f;
    }

    public Transform[] LegMeshes { get; private set; }

    static readonly string[] LegNames = { "Leg_FL", "Leg_FR", "Leg_BL", "Leg_BR" };

    readonly float[] targetDeg = new float[4];
    Vector3 spawnPos;
    Quaternion spawnRot;
    Vector3 forwardDir;
    bool gaitOn;
    float gaitTime;

    // ---- 키 설정 (새 Input System / 구 Input Manager 둘 다 지원) ----
#if ENABLE_INPUT_SYSTEM
    static bool Held(Key k) => Keyboard.current != null && Keyboard.current[k].isPressed;
    static bool Pressed(Key k) => Keyboard.current != null && Keyboard.current[k].wasPressedThisFrame;
    static readonly Key[] UpKeys = { Key.Q, Key.W, Key.E, Key.R };
    static readonly Key[] DownKeys = { Key.A, Key.S, Key.D, Key.F };
    const Key GaitKey = Key.T;
    const Key ResetKey = Key.Backspace;
#else
    static bool Held(KeyCode k) => Input.GetKey(k);
    static bool Pressed(KeyCode k) => Input.GetKeyDown(k);
    static readonly KeyCode[] UpKeys = { KeyCode.Q, KeyCode.W, KeyCode.E, KeyCode.R };
    static readonly KeyCode[] DownKeys = { KeyCode.A, KeyCode.S, KeyCode.D, KeyCode.F };
    const KeyCode GaitKey = KeyCode.T;
    const KeyCode ResetKey = KeyCode.Backspace;
#endif

    void Awake()
    {
        Build();
    }

    /// <summary>Agent가 먼저 초기화될 수 있으므로, 필요할 때 로봇을 확실히 만들어 둔다</summary>
    public void EnsureBuilt() => Build();

    // ================= 로봇 생성 =================
    void Build()
    {
        if (Root != null) return;

        var footMat = new PhysicsMaterial("Foot")
        {
            dynamicFriction = 1f,
            staticFriction = 1f,
            frictionCombine = PhysicsMaterialCombine.Maximum
        };

        // 발끝이 바닥에서 살짝 뜬 높이에서 시작
        float bodyY = legLength + bodySize.y * 0.5f + 0.05f;
        forwardDir = transform.forward;
        spawnRot = transform.rotation;
        spawnPos = transform.position + transform.rotation * (Vector3.up * bodyY);

        // --- 몸통 (ArticulationBody 루트) ---
        // 스케일은 자식 메시에만 준다. 부모에 스케일을 주면 다리까지 찌그러짐.
        var body = new GameObject("Body");
        body.transform.SetParent(transform, false);
        body.transform.localPosition = Vector3.up * bodyY;

        var bodyMesh = GameObject.CreatePrimitive(PrimitiveType.Cube);
        bodyMesh.name = "BodyMesh";
        bodyMesh.transform.SetParent(body.transform, false);
        bodyMesh.transform.localScale = bodySize;
        SetColor(bodyMesh, new Color(0.85f, 0.65f, 0.2f));

        Root = body.AddComponent<ArticulationBody>();
        Root.mass = bodyMass;

        // --- 다리 4개 ---
        float hx = bodySize.x * 0.5f - legRadius;
        float hz = bodySize.z * 0.5f - legRadius;
        float hy = -bodySize.y * 0.5f;
        Vector3[] hips =
        {
            new Vector3(-hx, hy,  hz), // FL
            new Vector3( hx, hy,  hz), // FR
            new Vector3(-hx, hy, -hz), // BL
            new Vector3( hx, hy, -hz), // BR
        };

        Legs = new ArticulationBody[4];
        LegMeshes = new Transform[4];
        for (int i = 0; i < 4; i++)
        {
            // 관절 위치(엉덩이)에 회전 없는 빈 오브젝트 → 관절 축이 몸통 X축과 일치
            var leg = new GameObject(LegNames[i]);
            leg.transform.SetParent(body.transform, false);
            leg.transform.localPosition = hips[i];

            // 보이는 다리(캡슐)는 자식으로. 바깥쪽으로 splayDeg만큼 벌림
            var mesh = GameObject.CreatePrimitive(PrimitiveType.Capsule);
            mesh.name = "LegMesh";
            mesh.transform.SetParent(leg.transform, false);
            float side = Mathf.Sign(hips[i].x); // 오른쪽 다리 +1, 왼쪽 다리 -1
            mesh.transform.localRotation = Quaternion.Euler(0f, 0f, side * splayDeg);
            mesh.transform.localPosition = mesh.transform.localRotation * (Vector3.down * legLength * 0.5f);
            // 기본 캡슐: 높이 2, 반지름 0.5
            mesh.transform.localScale = new Vector3(legRadius * 2f, legLength * 0.5f, legRadius * 2f);
            mesh.GetComponent<Collider>().sharedMaterial = footMat;
            SetColor(mesh, new Color(0.25f, 0.3f, 0.4f));
            LegMeshes[i] = mesh.transform;

            var ab = leg.AddComponent<ArticulationBody>();
            ab.mass = legMass;
            ab.jointType = ArticulationJointType.RevoluteJoint;
            ab.twistLock = ArticulationDofLock.LimitedMotion;

            var d = ab.xDrive;
            d.lowerLimit = -jointLimitDeg;
            d.upperLimit = jointLimitDeg;
            d.stiffness = stiffness;
            d.damping = damping;
            d.forceLimit = forceLimit;
            d.target = 0f;
            ab.xDrive = d;

            Legs[i] = ab;
        }
    }

    static void SetColor(GameObject go, Color c)
    {
        var r = go.GetComponent<Renderer>();
        if (r != null) r.material.color = c;
    }

    // ================= Agent가 쓸 함수 =================

    /// <summary>행동 [-1,1] 4개 → 각 관절 목표 각도로 변환</summary>
    public void SetTargetsNormalized(float[] action)
    {
        for (int i = 0; i < 4; i++)
            targetDeg[i] = Mathf.Clamp(action[i], -1f, 1f) * jointLimitDeg;
        ApplyTargets();
    }

    /// <summary>에피소드 시작 시 초기 자세로 되돌림</summary>
    public void ResetPose()
    {
        Root.TeleportRoot(spawnPos, spawnRot);
        Root.linearVelocity = Vector3.zero;
        Root.angularVelocity = Vector3.zero;
        for (int i = 0; i < 4; i++)
        {
            targetDeg[i] = 0f;
            Legs[i].jointPosition = new ArticulationReducedSpace(0f);
            Legs[i].jointVelocity = new ArticulationReducedSpace(0f);
        }
        ApplyTargets();
        gaitTime = 0f;
    }

    void ApplyTargets()
    {
        for (int i = 0; i < 4; i++)
        {
            // Inspector에서 Play 중에 바꾼 값도 바로 반영되도록 매번 다시 설정
            var d = Legs[i].xDrive;
            d.lowerLimit = -jointLimitDeg;
            d.upperLimit = jointLimitDeg;
            d.stiffness = stiffness;
            d.damping = damping;
            d.forceLimit = forceLimit;
            d.target = Mathf.Clamp(targetDeg[i], -jointLimitDeg, jointLimitDeg);
            Legs[i].xDrive = d;
        }
    }

    // ================= 수동 테스트 =================
    void Update()
    {
        if (!manualControl) return;
        if (Pressed(GaitKey)) { gaitOn = !gaitOn; gaitTime = 0f; }
        if (Pressed(ResetKey)) { gaitOn = false; ResetPose(); }
    }

    void FixedUpdate()
    {
        if (!manualControl) return;

        if (gaitOn)
        {
            // 대각선 쌍 FL+BR / FR+BL 을 위상차를 두고 흔드는 단순 걸음
            gaitTime += Time.fixedDeltaTime;
            float ph = 2f * Mathf.PI * gaitFreqHz * gaitTime;
            float a = gaitAmpDeg * Mathf.Sin(ph);
            float b = gaitAmpDeg * Mathf.Sin(ph + gaitPhaseOffsetDeg * Mathf.Deg2Rad);
            targetDeg[0] = a; targetDeg[3] = a;
            targetDeg[1] = b; targetDeg[2] = b;
        }
        else
        {
            float step = keySpeedDegPerSec * Time.fixedDeltaTime;
            for (int i = 0; i < 4; i++)
            {
                if (Held(UpKeys[i])) targetDeg[i] += step;
                if (Held(DownKeys[i])) targetDeg[i] -= step;
                targetDeg[i] = Mathf.Clamp(targetDeg[i], -jointLimitDeg, jointLimitDeg);
            }
        }
        ApplyTargets();
    }

    void LateUpdate()
    {
        if (!cameraFollow || Camera.main == null || Root == null) return;
        var p = Root.transform.position;
        var cam = Camera.main.transform;
        cam.position = Vector3.Lerp(cam.position, p + spawnRot * new Vector3(2.5f, 2f, -3.5f), 5f * Time.deltaTime);
        cam.LookAt(p);
    }

    GUIStyle guiStyle;
    void OnGUI()
    {
        if (!showHud || Root == null) return;
        if (guiStyle == null) guiStyle = new GUIStyle(GUI.skin.label) { fontSize = 16 };
        GUI.Label(new Rect(10, 10, 900, 140),
            $"[T] 자동걸음: {(gaitOn ? "ON" : "OFF")}   [Backspace] 리셋   [Q/A W/S E/D R/F] FL/FR/BL/BR 관절\n" +
            $"전진속도 {ForwardSpeed:F2} m/s   전진거리 {ForwardProgress:F2} m   높이 {Height:F2}   똑바름 {Uprightness:F2}\n" +
            $"목표각 FL {targetDeg[0]:F0}  FR {targetDeg[1]:F0}  BL {targetDeg[2]:F0}  BR {targetDeg[3]:F0}\n" +
            $"실제각 FL {JointAngleDeg(0):F0}  FR {JointAngleDeg(1):F0}  BL {JointAngleDeg(2):F0}  BR {JointAngleDeg(3):F0}",
            guiStyle);
    }
}