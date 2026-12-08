using UnityEngine;
using Unity.MLAgents;
using Unity.MLAgents.Actuators;
using Unity.MLAgents.Sensors;

/// <summary>
/// QuadWalker의 ML-Agents Agent.
/// - 관측 30차원, 행동 연속 4차원(각 관절 목표 각도, [-1,1])
/// - 보상: 전진 거리 + 도착 보너스 - 좌우 이탈 - 행동 크기 - (선택) 시간
/// - 종료: 도착 / 코스 이탈 / 넘어짐 / 시간 초과(MaxStep)
/// 학습 알고리즘은 Python 쪽(직접 구현)에서 돌아간다. Unity는 환경 역할만 한다.
///
/// 같은 오브젝트에 필요한 컴포넌트: QuadWalkerBody, QuadTrack, Behavior Parameters, Decision Requester
/// </summary>
[RequireComponent(typeof(QuadWalkerBody))]
[RequireComponent(typeof(QuadTrack))]
public class QuadWalkerAgent : Agent
{
    public const int ObservationSize = 30;

    [Header("보상 가중치 (실험할 때 바꿀 값들)")]
    [Tooltip("전진한 거리 1m당 보상")]
    public float progressWeight = 1f;
    [Tooltip("결승선 도착 시 보너스")]
    public float finishBonus = 5f;
    [Tooltip("넘어짐/코스 이탈 시 페널티 (양수로 입력, 빼서 적용)")]
    public float failPenalty = 2f;
    // 아래 세 페널티는 '1초당' 크기 (물리 스텝마다 × Δt 해서 적용)
    // → 에피소드(최대 50초) 동안 쌓이는 최대치 = 가중치 × 50
    [Tooltip("1초당 -(좌우이탈/반폭)^2 × 이 값")]
    public float lateralWeight = 0.03f;
    [Tooltip("1초당 -sum(행동^2) × 이 값")]
    public float actionWeight = 0.01f;
    [Tooltip("1초당 -이 값")]
    public float timePenalty = 0f;
    [Tooltip("1초당 -(몸통 기울기[rad])^2 × 이 값. 0이면 자세 제약 없음 (기본 실험)")]
    public float postureWeight = 0f;

    [Header("종료 조건")]
    [Tooltip("몸통 똑바름(up.y)이 이 값보다 작으면 넘어짐")]
    public float minUpright = 0.3f;
    [Tooltip("몸통 중심 높이가 이 값보다 낮으면 넘어짐(배를 끌고 가는 꼼수 방지)")]
    public float minBodyHeight = 0.35f;

    QuadWalkerBody body;
    QuadTrack track;
    readonly float[] lastAction = new float[4];
    float prevProgress;
    bool episodeStarted, episodeRecorded;
    int episodeCount, successCount;
    string lastEndReason = "-";

    // 걸음걸이 측정용 (에피소드 단위로 누적 → 끝날 때 Python으로 전송)
    readonly int[] contactSteps = new int[4];
    int physSteps;
    float tiltSumDeg, pitchSumDeg;
    static readonly string[] LegKeys = { "FL", "FR", "BL", "BR" };

    enum EndReason { Success, Fell, OffTrack, Timeout }

    public override void Initialize()
    {
        body = GetComponent<QuadWalkerBody>();
        track = GetComponent<QuadTrack>();
        body.EnsureBuilt();
        body.manualControl = false; // 키보드 테스트 끄기 (Agent가 관절을 조종)
        if (MaxStep == 0) MaxStep = 2500; // FixedUpdate 2500번 = 50초 (0.02s 기준)
    }

    public override void OnEpisodeBegin()
    {
        // MaxStep에 걸려 끝난 에피소드는 여기서 기록
        if (episodeStarted && !episodeRecorded) Record(EndReason.Timeout);
        episodeStarted = true;
        episodeRecorded = false;

        body.ResetPose();
        prevProgress = 0f;
        System.Array.Clear(lastAction, 0, lastAction.Length);
        System.Array.Clear(contactSteps, 0, contactSteps.Length);
        physSteps = 0;
        tiltSumDeg = pitchSumDeg = 0f;
    }

    public override void CollectObservations(VectorSensor sensor)
    {
        Transform t = body.Root.transform;

        sensor.AddObservation(t.InverseTransformDirection(Vector3.down));                    // 3  중력 방향(몸 기준) = 기울기
        sensor.AddObservation(t.InverseTransformDirection(body.Root.linearVelocity) / 2f);   // 3  선속도(몸 기준)
        sensor.AddObservation(t.InverseTransformDirection(body.Root.angularVelocity) / 5f);  // 3  각속도(몸 기준)
        for (int i = 0; i < 4; i++)
            sensor.AddObservation(body.JointAngleDeg(i) / body.jointLimitDeg);               // 4  관절 각도 [-1,1]
        for (int i = 0; i < 4; i++)
            sensor.AddObservation(body.JointVelocityRad(i) / 10f);                           // 4  관절 각속도
        for (int i = 0; i < 4; i++)
            sensor.AddObservation(body.FootContact(i) ? 1f : 0f);                            // 4  발 접촉
        sensor.AddObservation(body.Height);                                                  // 1  몸통 높이
        sensor.AddObservation(body.LateralOffset / track.HalfWidth);                         // 1  좌우 이탈 [-1,1]
        float yaw = body.YawErrorRad;
        sensor.AddObservation(Mathf.Sin(yaw));                                               // 1  방향 오차
        sensor.AddObservation(Mathf.Cos(yaw));                                               // 1
        sensor.AddObservation(body.ForwardProgress / track.trackLength);                     // 1  진행률
        sensor.AddObservation(lastAction);                                                   // 4  직전 행동
        // 합계 30 = ObservationSize
    }

    public override void OnActionReceived(ActionBuffers actions)
    {
        var a = actions.ContinuousActions;
        float actSq = 0f;
        for (int i = 0; i < 4; i++)
        {
            lastAction[i] = Mathf.Clamp(a[i], -1f, 1f);
            actSq += lastAction[i] * lastAction[i];
        }
        body.SetTargetsNormalized(lastAction);

        // ---- 보상 ----
        float progress = body.ForwardProgress;
        float lat = body.LateralOffset / track.HalfWidth;

        float dt = Time.fixedDeltaTime;
        float tilt = Mathf.Acos(Mathf.Clamp(body.Uprightness, -1f, 1f));      // 몸통 기울기 [rad] (앞뒤+좌우)
        float pw = CurrentPostureWeight();
        float r = progressWeight * (progress - prevProgress); // 에피소드 합 = 총 전진 거리
        r -= (lateralWeight * lat * lat + actionWeight * actSq + timePenalty + pw * tilt * tilt) * dt;
        AddReward(r);
        prevProgress = progress;

        // ---- 걸음걸이 측정 ----
        physSteps++;
        tiltSumDeg += tilt * Mathf.Rad2Deg;
        pitchSumDeg += Mathf.Asin(Mathf.Clamp(body.Root.transform.forward.y, -1f, 1f)) * Mathf.Rad2Deg; // +: 머리 듦
        for (int i = 0; i < 4; i++)
            if (body.FootContact(i)) contactSteps[i]++;

        // ---- 종료 판정 ----
        if (progress >= track.trackLength)
        {
            AddReward(finishBonus);
            End(EndReason.Success);
        }
        else if (Mathf.Abs(lat) > 1f)
        {
            AddReward(-failPenalty);
            End(EndReason.OffTrack);
        }
        else if (body.Uprightness < minUpright || body.Height < minBodyHeight)
        {
            AddReward(-failPenalty);
            End(EndReason.Fell);
        }
    }

    /// <summary>Python이 --posture-weight 로 값을 보냈으면 그 값, 아니면 Inspector 값</summary>
    float CurrentPostureWeight() =>
        Academy.Instance.EnvironmentParameters.GetWithDefault("posture_weight", postureWeight);

    void End(EndReason reason)
    {
        Record(reason);
        EndEpisode();
    }

    /// <summary>에피소드 결과를 Python으로 보냄 (StatsSideChannel로 받음)</summary>
    void Record(EndReason reason)
    {
        var sr = Academy.Instance.StatsRecorder;
        sr.Add("Quad/Success", reason == EndReason.Success ? 1f : 0f);
        sr.Add("Quad/Fell", reason == EndReason.Fell ? 1f : 0f);
        sr.Add("Quad/OffTrack", reason == EndReason.OffTrack ? 1f : 0f);
        sr.Add("Quad/Timeout", reason == EndReason.Timeout ? 1f : 0f);
        sr.Add("Quad/FinalProgress", body.ForwardProgress);
        sr.Add("Quad/PostureWeight", CurrentPostureWeight()); // 설정이 실제로 적용됐는지 확인용

        int n = Mathf.Max(1, physSteps);
        if (reason == EndReason.Success)
            sr.Add("Quad/FinishTime", physSteps * Time.fixedDeltaTime);          // 도착한 에피소드만 평균
        sr.Add("Quad/TiltDeg", tiltSumDeg / n);                                  // 평균 몸통 기울기
        sr.Add("Quad/PitchDeg", pitchSumDeg / n);                                // 평균 앞뒤 기울기 (+: 머리 듦)
        for (int i = 0; i < 4; i++)
            sr.Add("Quad/Contact" + LegKeys[i], contactSteps[i] / (float)n);     // 발이 땅에 닿아 있던 시간 비율

        episodeRecorded = true;
        episodeCount++;
        if (reason == EndReason.Success) successCount++;
        lastEndReason = reason.ToString();
    }

    /// <summary>Python이 연결 안 됐을 때(에디터에서 그냥 Play) 쓰는 행동: T키 걸음과 같은 사인파</summary>
    public override void Heuristic(in ActionBuffers actionsOut)
    {
        var c = actionsOut.ContinuousActions;
        float ph = 2f * Mathf.PI * body.gaitFreqHz * Time.time;
        float amp = body.gaitAmpDeg / body.jointLimitDeg;
        float x = amp * Mathf.Sin(ph);
        float y = amp * Mathf.Sin(ph + body.gaitPhaseOffsetDeg * Mathf.Deg2Rad);
        c[0] = x; c[3] = x;
        c[1] = y; c[2] = y;
    }

    GUIStyle style;
    void OnGUI()
    {
        if (body == null || !body.showHud || body.Root == null) return;
        if (style == null) style = new GUIStyle(GUI.skin.label) { fontSize = 16 };
        GUI.Label(new Rect(10, 175, 900, 30),
            $"에피소드 {episodeCount}  성공 {successCount}  직전 종료: {lastEndReason}   " +
            $"스텝 {StepCount}/{MaxStep}  누적보상 {GetCumulativeReward():F2}",
            style);
    }
}