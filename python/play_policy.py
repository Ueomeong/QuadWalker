"""
학습된 모델 재생 + 평가

사용 예 (python 폴더에서)
  python play_policy.py runs\\base_s0\\model_final.pt
      → "Play 버튼을 누르세요" 가 뜨면 Unity에서 ▶. 실제 속도(time scale 1)로 걷는 모습을 볼 수 있음
  python play_policy.py runs\\base_s0\\model_final.pt --episodes 64 --time-scale 20
      → 빠르게 돌려서 성공률/완주 시간만 측정

기본은 결정론적 행동(정책의 평균 μ를 그대로 사용). --stochastic 을 주면 학습 때처럼 샘플링.
"""
import argparse
import json
import os
from collections import defaultdict

import numpy as np
import torch

from train import ActorCritic


def parse_args(argv=None):
    p = argparse.ArgumentParser()
    p.add_argument("model", help="model_*.pt 경로")
    p.add_argument("--episodes", type=int, default=32, help="평가할 에피소드 수 (모든 에이전트 합)")
    p.add_argument("--time-scale", type=float, default=1.0, help="1 = 실제 속도 (영상 녹화용)")
    p.add_argument("--stochastic", action="store_true", help="평균 대신 샘플링한 행동 사용")
    p.add_argument("--env-path", default=None)
    p.add_argument("--no-graphics", action="store_true")
    p.add_argument("--worker-id", type=int, default=0)
    p.add_argument("--seed", type=int, default=12345)
    p.add_argument("--decision-dt", type=float, default=0.1,
                   help="결정 1번 = 몇 초인지 (Decision Period 5 × Fixed Timestep 0.02)")
    p.add_argument("--success-threshold", type=float, default=2.5,
                   help="에피소드 마지막 보상이 이 값보다 크면 '도착'으로 판정 (도착 보너스 5 기준)")
    p.add_argument("--save", action="store_true", help="결과를 모델 폴더의 eval.json 으로 저장")
    return p.parse_args(argv)


def run(args, env, stats, action_tuple_cls):
    ckpt = torch.load(args.model, map_location="cpu", weights_only=False)
    targs = ckpt["args"]
    mean, var = np.asarray(ckpt["obs_mean"]), np.asarray(ckpt["obs_var"])

    env.reset()
    behavior = list(env.behavior_specs)[0]
    spec = env.behavior_specs[behavior]
    obs_dim = spec.observation_specs[0].shape[0]
    act_dim = spec.action_spec.continuous_size

    model = ActorCritic(obs_dim, act_dim, targs["hidden"], targs["init_log_std"])
    model.load_state_dict(ckpt["model"])
    model.eval()
    print(f"모델: {args.model}  (학습 스텝 {ckpt.get('global_step', '?'):,})  "
          f"행동: {'샘플링' if args.stochastic else '평균(결정론적)'}")

    def normalize(x):
        # 학습 때 저장해 둔 평균/분산으로만 정규화 (평가 중에는 갱신하지 않음)
        return np.clip((x - mean) / np.sqrt(var + 1e-8), -10, 10).astype(np.float32)

    ep_len = defaultdict(int)
    results = []  # (결과, 걸린 시간 초)
    dec, term = env.get_steps(behavior)

    while len(results) < args.episodes:
        for i, aid in enumerate(term.agent_id):
            n = ep_len.pop(aid, 0)
            r = float(term.reward[i])
            if term.interrupted[i]:
                kind = "시간초과"
            elif r > args.success_threshold:
                kind = "도착"
            else:
                kind = "실패"
            secs = n * args.decision_dt
            results.append((kind, secs))
            print(f"  에피소드 {len(results):3d}  agent {aid:2d}  {kind:4s}  {secs:5.1f}초")

        if len(dec) > 0:
            for aid in dec.agent_id:
                ep_len[aid] += 1
            with torch.no_grad():
                o = torch.as_tensor(normalize(dec.obs[0]))
                a = model.dist(o).sample() if args.stochastic else model.actor(o)
            env.set_actions(behavior, action_tuple_cls(continuous=np.clip(a.numpy(), -1, 1).astype(np.float32)))

        env.step()
        dec, term = env.get_steps(behavior)

    # ---------------- 요약 ----------------
    results = results[:args.episodes]
    kinds = [k for k, _ in results]
    times = np.array([t for k, t in results if k == "도착"])
    n = len(results)
    print("\n================ 평가 결과 ================")
    print(f"에피소드 {n}개")
    print(f"  도착     {kinds.count('도착'):3d}  ({kinds.count('도착') / n:.0%})")
    print(f"  실패     {kinds.count('실패'):3d}  (넘어짐/코스이탈)")
    print(f"  시간초과 {kinds.count('시간초과'):3d}")
    if len(times):
        print(f"  완주 시간: 평균 {times.mean():.2f}초 ± {times.std():.2f}  (최소 {times.min():.1f}, 최대 {times.max():.1f})")
        print(f"  평균 속도: {10.0 / times.mean():.2f} m/s  (트랙 10m 기준)")
    unity_stats = {key.split("/")[-1]: float(np.mean([v[0] for v in vals]))
                   for key, vals in stats.get_and_reset_stats().items()}
    for key, val in unity_stats.items():
        print(f"  [Unity] {key:20s} 평균 {val:.3f}")
    env.close()

    if args.save:
        out = {
            "model": args.model,
            "global_step": ckpt.get("global_step"),
            "episodes": n,
            "success_rate": kinds.count("도착") / n,
            "finish_time_mean": float(times.mean()) if len(times) else None,
            "finish_time_std": float(times.std()) if len(times) else None,
            "deterministic": not args.stochastic,
            **unity_stats,
        }
        path = os.path.join(os.path.dirname(args.model), "eval.json")
        with open(path, "w", encoding="utf-8") as f:
            json.dump(out, f, indent=2, ensure_ascii=False)
        print(f"저장: {path}")


def main():
    args = parse_args()
    from mlagents_envs.environment import ActionTuple, UnityEnvironment
    from mlagents_envs.side_channel.engine_configuration_channel import EngineConfigurationChannel
    from mlagents_envs.side_channel.stats_side_channel import StatsSideChannel

    engine, stats = EngineConfigurationChannel(), StatsSideChannel()
    if args.env_path is None:
        print("Unity 에디터에서 Play 버튼을 누르세요...")
    env = UnityEnvironment(file_name=args.env_path, worker_id=args.worker_id, seed=args.seed,
                           no_graphics=args.no_graphics, side_channels=[engine, stats], timeout_wait=120)
    engine.set_configuration_parameters(time_scale=args.time_scale)
    run(args, env, stats, ActionTuple)


if __name__ == "__main__":
    main()
