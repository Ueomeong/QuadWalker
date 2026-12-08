# QuadWalker: 관절 4개짜리 4족 로봇의 직선 트랙 주행 강화학습

> 강화학습개론 기말 프로젝트 · `<20221625> <최주호>` · 보고서: [PPTX](report/QuadWalker_report.pptx)

Unity에서 직접 만든 4족 로봇(몸통 + 엉덩이 관절 4개 + 다리 4개)이 10m 직선 트랙의 결승선까지 가도록
**REINFORCE / A2C / PPO를 구현**하여 학습시켰습니다. (ML-Agents의 내장 학습기 `mlagents-learn`은 사용하지 않고,
Unity는 환경으로만 사용합니다.)

**시연 영상** (학습된 정책, 실제 속도)

| PPO · 자세 페널티 없음 (w = 0) | PPO · 자세 페널티 있음 (w = 30) | A2C (w = 30) | REINFORCE (w = 30) |
|---|---|---|---|
| 깽깽이 걸음 | 네 발 걷기 | 도착하지만 더 느림 | 제자리에 서 있음 |
| [`media/PPO_W0.mp4`](media/PPO_W0.mp4) | [`media/PPO_W30.mp4`](media/PPO_W30.mp4) | [`media/A2C.mp4`](media/A2C.mp4) | [`media/REINFORCE.mp4`](media/REINFORCE.mp4) |

---

## 1. 주요 결과

### 실험 1. 자세 페널티 세기에 따른 걸음걸이 변화 (PPO, 시드 5개)
보상에 걸음 모양 조건이 없으면(w = 0) 앞발을 들고 뒷발로 차는 **깽깽이 걸음**이 나타납니다.
몸통 기울기 페널티를 키울수록 앞발 접촉이 늘고 몸이 수평에 가까워지며(**걷기**), 대신 완주 시간이 약 11% 늘어납니다.

| 자세 페널티 w | 성공률 | 완주 시간 (초) | 앞발 접촉 | 뒷발 접촉 | 몸통 기울기 (°) | 90% 성공 도달 스텝 |
|---|---|---|---|---|---|---|
| 0  | 100% | 9.42 ± 0.38 | 0.35 ± 0.03 | 0.62 ± 0.03 | 6.17 ± 0.98 | 117k ± 12k |
| 2  | 100% | 9.87 ± 0.37 | 0.41 ± 0.02 | 0.71 ± 0.05 | 3.95 ± 1.14 | 99k ± 15k |
| 10 | 100% | 10.21 ± 0.33 | 0.46 ± 0.05 | 0.82 ± 0.11 | 2.28 ± 0.62 | 125k ± 11k |
| 30 | 100% | 10.45 ± 0.30 | 0.53 ± 0.04 | 0.97 ± 0.03 | 1.39 ± 0.32 | 129k ± 16k |

![posture curves](python/figures/posture_curves.png)
![posture eval](python/figures/posture_eval.png)

### 실험 2. 알고리즘 비교 (자세 페널티 w = 30, 시드 5개, 각 40만 스텝)

| 알고리즘 | 최종 성공률 | 완주 시간 (초) | 90% 성공 도달 스텝 |
|---|---|---|---|
| REINFORCE (+baseline) | 0% | – (도착 없음) | 도달 못함 (0/5) |
| A2C | 98.8% | 12.84 ± 1.92 | 255k ± 106k |
| **PPO** | **100%** | **10.45 ± 0.30** | **129k ± 16k** |

![algo curves](python/figures/algo_curves.png)
![algo eval](python/figures/algo_eval.png)

- 표의 ± 는 시드 5개의 **95% 신뢰구간**(t 분포)입니다.
- 최종 평가는 학습된 정책의 평균 행동(결정론적)으로 시드당 64 에피소드를 실행한 결과입니다.
- 하이퍼파라미터는 알고리즘별 일반적인 기본값을 사용했고 별도 튜닝은 하지 않았습니다(아래 표 참고).

---

## 2. 환경 설계

| 항목 | 내용 |
|---|---|
| 엔진 | Unity 6000.3.14f1 (URP), ML-Agents 4.2.0 (`mlagents_envs` 1.1.0으로 Python 연결) |
| 로봇 | 몸통 1 × 0.2 × 1 m (5 kg), 다리 길이 1 m (각 1 kg), 바깥쪽 15° 벌림, `ArticulationBody` 회전 관절 4개 (앞뒤 ±60°) |
| 트랙 | 직선 10 m × 폭 3 m, 한 씬에 16개 환경 병렬 배치 |
| 시간 | 물리 0.02 s, 결정 주기 5 스텝 (0.1 s), 최대 2500 물리 스텝 (50 s) |

**State (30차원)**: 몸 기준 중력 방향(3), 몸 기준 선속도(3)·각속도(3), 관절 각도(4)·각속도(4), 발 접촉(4),
몸통 높이(1), 좌우 이탈(1), 방향 오차 sin/cos(2), 진행률(1), 직전 행동(4)

**Action (연속 4차원)**: 각 관절의 목표 각도 ∈ [−1, 1] × 60° (관절 드라이브가 목표 각도를 추종)

**Reward**
| 항목 | 값 |
|---|---|
| 전진 | +1 × (이번 스텝 전진 거리 m) → 에피소드 합 = 총 전진 거리 |
| 도착 | +5 (종료) |
| 넘어짐 / 코스 이탈 | −2 (종료) |
| 좌우 이탈 | −0.03 × (이탈/반폭)² × Δt |
| 행동 크기 | −0.01 × Σa² × Δt |
| 자세 (실험 변수) | −w × (몸통 기울기 rad)² × Δt |

**종료 조건**: 도착(10 m) / 넘어짐(몸통 up.y < 0.3 또는 몸통 높이 < 0.35 m) / 코스 이탈(|좌우| > 1.5 m) → *terminated*,
50초 경과 → *truncated* (가치 함수로 bootstrap)

---

## 3. 알고리즘

세 알고리즘 모두 같은 신경망(관측 → 128 → 128 → 행동 평균, 별도 critic, 상태 무관 log σ)과
같은 데이터 수집 코드를 쓰고 **업데이트 규칙만 다릅니다** ([`python/train.py`](python/train.py)).

| | REINFORCE | A2C | PPO |
|---|---|---|---|
| 이점 추정 | Monte Carlo return − V(s) (λ = 1) | GAE (λ = 0.95) | GAE (λ = 0.95) |
| 롤아웃 크기 | 4096 (끝난 에피소드만) | 512 | 4096 |
| 업데이트 | 1 step / 롤아웃 | 1 step / 롤아웃 | 10 epoch × minibatch 256 |
| 목적함수 | −log π · Â | −log π · Â | clipped surrogate (ε = 0.2) |
| 학습률 (Adam) | 1e-3 | 7e-4 | 3e-4 |

공통: γ = 0.99, value loss 계수 0.5, gradient clip 0.5, 이점 정규화, 관측 running mean/std 정규화,
terminated / truncated 구분.

---

## 4. 폴더 구조
```
QuadWalker/
├─ Assets/Scripts/
│   ├─ QuadWalkerBody.cs    로봇 자동 생성, 관절 제어, 키보드 테스트
│   ├─ QuadTrack.cs         트랙·결승선 생성, 도착/이탈 판정
│   └─ QuadWalkerAgent.cs   ML-Agents Agent: 관측·행동·보상·종료·통계
├─ python/
│   ├─ train.py             REINFORCE / A2C / PPO 학습
│   ├─ play_policy.py       학습된 모델 재생·평가 (eval.json 저장)
│   ├─ run_experiments.py   실험 일괄 실행 (설정 × 시드)
│   ├─ plot_results.py      학습 곡선·평가 그래프·요약 표
│   ├─ test_env.py          Unity 연결 테스트 (랜덤 행동)
│   ├─ requirements.txt
│   ├─ runs/                학습 결과 (모델, 로그, 평가)
│   └─ figures/             그래프, 요약 표
├─ media/                   시연 영상
└─ report/                  발표 자료 (PPT)
```

---

## 5. 실행 방법

### 5-1. 설치
```bash
conda create -n quadrl python=3.10.12 -y
conda activate quadrl
cd python
pip install -r requirements.txt
```
Unity 6000.3 이상에서 이 폴더를 프로젝트로 열고, Package Manager에서 `com.unity.ml-agents`(4.2.0)를 설치합니다.

### 5-2. 실행 파일 빌드
`File → Build Profiles → Windows → Build` 로 `Build/QuadWalker.exe` 생성
(Player Settings에서 Run In Background ✓, Fullscreen Mode = Windowed)

### 5-3. 학습
```bash
# 에디터에서 학습 (실행 후 Unity에서 Play)
python train.py --algo ppo --run-name ppo_pw30 --posture-weight 30 --seed 0

# 빌드한 실행 파일로 학습 (화면 없이)
python train.py --algo ppo --run-name ppo_pw30 --posture-weight 30 --seed 0 \
    --env-path ../Build/QuadWalker.exe --no-graphics

# 보고서의 실험 전체 (자세 페널티 4종 + 알고리즘 3종, 시드 5개씩 = 30회)
python run_experiments.py --env-path ../Build/QuadWalker.exe --parallel 3
```

### 5-4. 학습된 모델 재생 / 평가
```bash
# 실제 속도로 걷는 모습 보기 (실행 후 Unity에서 Play)
python play_policy.py runs/ppo_pw30_s0/model_final.pt --episodes 3

# 빠르게 평가해서 eval.json 저장
python play_policy.py runs/ppo_pw30_s0/model_final.pt --episodes 64 --time-scale 20 --save
```

### 5-5. 그래프
```bash
python plot_results.py      # → figures/
```

---

## 6. 학습된 모델

모든 실험의 최종 모델과 학습 로그는 [`python/runs/`](python/runs/) 에 있습니다.
폴더 이름은 `<알고리즘>_pw<자세 페널티>_s<시드>` 입니다.

| 파일 | 내용 |
|---|---|
| `model_final.pt` | 최종 모델 (정책·가치 신경망 가중치 + 관측 정규화 통계 + 학습 설정) |
| `progress.csv` | 학습 곡선 (4096 스텝마다) |
| `eval.json` | 결정론적 평가 64 에피소드 결과 |
| `config.json` | 하이퍼파라미터 |

예) PPO, w = 30, 시드 0: [`python/runs/ppo_pw30_s0/model_final.pt`](python/runs/ppo_pw30_s0/model_final.pt)
