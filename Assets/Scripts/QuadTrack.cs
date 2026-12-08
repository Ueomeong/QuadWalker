using UnityEngine;

/// <summary>
/// QuadWalker 앞쪽(+Z)으로 직선 트랙, 출발선, 결승선을 Play 시 자동 생성한다.
/// 트랙 그림에는 콜라이더가 없다(로봇은 아래 Plane 위를 걷는다).
/// 도착/코스이탈 판정은 위치로 계산하므로 트리거가 필요 없다.
///
/// QuadWalkerBody와 같은 오브젝트에 붙인다. → 이 오브젝트 하나 = 환경 1개.
/// 나중에 병렬 학습할 때는 이 오브젝트를 복제해서 옆으로 나란히 놓으면 된다.
/// </summary>
[RequireComponent(typeof(QuadWalkerBody))]
public class QuadTrack : MonoBehaviour
{
    [Header("트랙")]
    public float trackLength = 10f;
    public float trackWidth = 3f;
    public float lineWidth = 0.1f;

    [Header("색상")]
    public Color surfaceColor = new Color(0.35f, 0.35f, 0.38f);
    public Color lineColor = Color.white;
    public Color finishColor = new Color(0.9f, 0.2f, 0.2f);

    public bool showHud = true;

    public float HalfWidth => trackWidth * 0.5f;
    public bool ReachedFinish => walker.ForwardProgress >= trackLength;
    public bool OffTrack => Mathf.Abs(walker.LateralOffset) > HalfWidth;
    public float DistanceToFinish => trackLength - walker.ForwardProgress;

    QuadWalkerBody walker;

    void Awake()
    {
        walker = GetComponent<QuadWalkerBody>();
        Build();
    }

    void Build()
    {
        var root = new GameObject("Track");
        root.transform.SetParent(transform, false);

        // 출발선 1m 뒤 ~ 결승선 1m 뒤까지 회색 노면
        float zStart = -1f, zEnd = trackLength + 1f;
        float zMid = (zStart + zEnd) * 0.5f, len = zEnd - zStart;

        // 바닥(Plane)과 겹쳐 깜빡이지 않도록 살짝 띄움
        MakeBox(root, "Surface", new Vector3(0f, 0.005f, zMid), new Vector3(trackWidth, 0.002f, len), surfaceColor);
        MakeBox(root, "LeftLine", new Vector3(-HalfWidth, 0.01f, zMid), new Vector3(lineWidth, 0.002f, len), lineColor);
        MakeBox(root, "RightLine", new Vector3(HalfWidth, 0.01f, zMid), new Vector3(lineWidth, 0.002f, len), lineColor);
        MakeBox(root, "StartLine", new Vector3(0f, 0.01f, 0f), new Vector3(trackWidth, 0.002f, lineWidth), lineColor);
        MakeBox(root, "FinishLine", new Vector3(0f, 0.01f, trackLength), new Vector3(trackWidth, 0.002f, 0.3f), finishColor);

        // 결승 게이트 (보기용, 통과 가능)
        MakeBox(root, "GatePostL", new Vector3(-HalfWidth, 0.75f, trackLength), new Vector3(0.1f, 1.5f, 0.1f), finishColor);
        MakeBox(root, "GatePostR", new Vector3(HalfWidth, 0.75f, trackLength), new Vector3(0.1f, 1.5f, 0.1f), finishColor);
        MakeBox(root, "GateTop", new Vector3(0f, 1.5f, trackLength), new Vector3(trackWidth + 0.1f, 0.1f, 0.1f), finishColor);
    }

    static void MakeBox(GameObject parent, string name, Vector3 localPos, Vector3 size, Color color)
    {
        var go = GameObject.CreatePrimitive(PrimitiveType.Cube);
        go.name = name;
        // 콜라이더 제거: 첫 물리 스텝 전에 확실히 없애기 위해 DestroyImmediate 사용
        Object.DestroyImmediate(go.GetComponent<Collider>());
        go.transform.SetParent(parent.transform, false);
        go.transform.localPosition = localPos;
        go.transform.localScale = size;
        go.GetComponent<Renderer>().material.color = color;
    }

    GUIStyle style;
    void OnGUI()
    {
        if (!showHud || walker == null || walker.Root == null) return;
        if (style == null) style = new GUIStyle(GUI.skin.label) { fontSize = 16 };

        string status = ReachedFinish ? "<color=lime>도착!</color>"
                      : OffTrack ? "<color=red>코스 이탈</color>"
                      : walker.Uprightness < 0.3f ? "<color=red>넘어짐</color>"
                      : "주행 중";
        style.richText = true;
        GUI.Label(new Rect(10, 120, 900, 60),
            $"트랙 진행 {walker.ForwardProgress:F2} / {trackLength:F0} m   좌우 이탈 {walker.LateralOffset:F2} m (한계 ±{HalfWidth:F1})   " +
            $"방향 {walker.HeadingCos:F2}\n상태: {status}",
            style);
    }
}