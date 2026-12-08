"""
Unity 환경 연결 테스트: 랜덤 행동으로 몇 에피소드 돌려 본다.

사용법
  1) Anaconda PowerShell Prompt에서
       conda activate quadrl
       python test_env.py
  2) "Unity 에디터에서 Play 버튼을 누르세요..." 가 뜨면 Unity에서 ▶ Play
"""
import time

import numpy as np
from mlagents_envs.environment import ActionTuple, UnityEnvironment
from mlagents_envs.side_channel.engine_configuration_channel import EngineConfigurationChannel
from mlagents_envs.side_channel.stats_side_channel import StatsSideChannel


def main(total_steps: int = 1500, time_scale: float = 1.0, verbose: bool = False) -> None:
    engine = EngineConfigurationChannel()  # 시뮬레이션 속도 등 설정
    stats = StatsSideChannel()             # Unity가 보내는 에피소드 결과(성공/넘어짐 등)

    print("Unity 에디터에서 Play 버튼을 누르세요...")
    env = UnityEnvironment(file_name=None, side_channels=[engine, stats], timeout_wait=120)
    engine.set_configuration_parameters(time_scale=time_scale)
    env.reset()

    behavior = list(env.behavior_specs)[0]
    spec = env.behavior_specs[behavior]
    n_act = spec.action_spec.continuous_size
    print(f"behavior 이름 : {behavior}")
    print(f"관측 shape    : {spec.observation_specs[0].shape}")
    print(f"행동          : 연속 {n_act}개, 이산 {spec.action_spec.discrete_branches}")

    ep_return: dict[int, float] = {}
    ep_len: dict[int, int] = {}
    returns = []
    t0 = time.time()

    for step in range(total_steps):
        dec, term = env.get_steps(behavior)

        # 끝난 에피소드 (같은 스텝에 dec에도 새 에피소드로 다시 나타날 수 있음)
        for aid in term.agent_id:
            ts = term[aid]
            ret = ep_return.pop(aid, 0.0) + ts.reward
            n = ep_len.pop(aid, 0) + 1
            returns.append(ret)
            if verbose:
                print(f"[에피소드 끝] agent {aid}: return={ret:7.3f}  결정횟수={n:4d}  시간초과={ts.interrupted}")

        for aid in dec.agent_id:
            ep_return[aid] = ep_return.get(aid, 0.0) + dec[aid].reward
            ep_len[aid] = ep_len.get(aid, 0) + 1

        if step == 0 and len(dec) > 0:
            print("첫 관측값:", np.round(dec.obs[0][0], 3))

        if len(dec) > 0:
            actions = np.random.uniform(-1.0, 1.0, size=(len(dec), n_act)).astype(np.float32)
            env.set_actions(behavior, ActionTuple(continuous=actions))
        env.step()

    elapsed = time.time() - t0
    print(f"\n{total_steps} step 완료 ({total_steps / elapsed:.1f} step/s)")
    if returns:
        print(f"끝난 에피소드 {len(returns)}개, 평균 return {np.mean(returns):.3f}, "
              f"최소 {np.min(returns):.3f}, 최대 {np.max(returns):.3f}")

    for key, values in stats.get_and_reset_stats().items():
        vals = [v[0] for v in values]
        print(f"{key:20s} n={len(vals):3d}  평균={np.mean(vals):.3f}")

    env.close()


if __name__ == "__main__":
    main(time_scale=20)