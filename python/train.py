"""
QuadWalker 강화학습 (직접 구현, mlagents-learn 사용 안 함)

세 알고리즘이 같은 신경망 / 같은 데이터 수집 코드를 쓰고, "업데이트 규칙"만 다르다.
  --algo reinforce : REINFORCE + baseline (7장)
                     · 끝난 에피소드의 Monte Carlo return G_t 사용 (λ=1), 이점 = G_t − V(s_t)
                     · 모은 데이터로 그래디언트 1번
  --algo a2c       : Advantage Actor-Critic (8장)
                     · critic으로 bootstrap 한 GAE 이점 사용, 짧은 롤아웃마다 그래디언트 1번
  --algo ppo       : PPO-Clip (9장)
                     · 같은 데이터로 여러 epoch × minibatch, 확률비 clip으로 큰 변화 방지

공통
  - 정책: 관측 → 행동 평균 μ, 상태와 무관한 log σ → Normal(μ, σ)  (연속 행동 4개)
  - 실전 팁(10장): 관측 running mean/std 정규화, terminated/truncated 구분, 시드별 실행, CSV 로그

사용 예
  에디터:   python train.py --algo ppo --run-name ppo_pw30 --posture-weight 30 --seed 0     (실행 후 Unity에서 Play)
  빌드 exe: python train.py --algo a2c --run-name a2c_pw30 --posture-weight 30 --seed 1 \
                --env-path ..\\Build\\QuadWalker.exe --no-graphics --worker-id 1
"""
import argparse
import csv
import json
import os
import time
from collections import defaultdict

import numpy as np
import torch
import torch.nn as nn
from torch.distributions import Normal

# 알고리즘별 기본 하이퍼파라미터 (명령줄에서 직접 주면 그 값이 우선)
ALGO_DEFAULTS = {
    "ppo":       dict(rollout_steps=4096, epochs=10, minibatch_size=256, lr=3e-4, lam=0.95),
    "a2c":       dict(rollout_steps=512,  epochs=1,  minibatch_size=0,   lr=7e-4, lam=0.95),
    "reinforce": dict(rollout_steps=4096, epochs=1,  minibatch_size=0,   lr=1e-3, lam=1.0),
}
LOG_EVERY_STEPS = 4096  # 알고리즘과 상관없이 이 간격으로 CSV 한 줄 기록 → 곡선 비교가 쉬움
STAT_KEYS = ["Success", "Fell", "OffTrack", "Timeout", "FinalProgress", "FinishTime",
             "TiltDeg", "PitchDeg", "ContactFL", "ContactFR", "ContactBL", "ContactBR", "PostureWeight"]


# ======================================================================
# 설정
# ======================================================================
def parse_args(argv=None):
    p = argparse.ArgumentParser()
    p.add_argument("--algo", choices=list(ALGO_DEFAULTS), default="ppo")
    p.add_argument("--run-name", default=None, help="생략하면 algo 이름")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--env-path", default=None, help="빌드한 exe 경로. 생략하면 에디터에 연결(Play를 눌러야 함)")
    p.add_argument("--worker-id", type=int, default=0, help="exe 여러 개를 동시에 돌릴 때 포트가 겹치지 않게 하는 번호")
    p.add_argument("--no-graphics", action="store_true", help="exe를 화면 없이 실행 (더 빠름)")
    p.add_argument("--time-scale", type=float, default=20.0)
    p.add_argument("--posture-weight", type=float, default=None,
                   help="Unity의 Posture Weight를 덮어씀. 생략하면 Inspector 값 사용")

    p.add_argument("--total-steps", type=int, default=400_000, help="모은 transition 총 개수(모든 에이전트 합)")
    p.add_argument("--rollout-steps", type=int, default=None, help="업데이트 1번에 쓰는 transition 수")
    p.add_argument("--epochs", type=int, default=None)
    p.add_argument("--minibatch-size", type=int, default=None, help="0이면 배치 전체를 한 번에")
    p.add_argument("--lr", type=float, default=None)
    p.add_argument("--lam", type=float, default=None, help="GAE λ (reinforce는 1)")
    p.add_argument("--gamma", type=float, default=0.99)
    p.add_argument("--clip", type=float, default=0.2, help="PPO clip ε")
    p.add_argument("--ent-coef", type=float, default=0.0)
    p.add_argument("--vf-coef", type=float, default=0.5)
    p.add_argument("--max-grad-norm", type=float, default=0.5)
    p.add_argument("--hidden", type=int, default=128)
    p.add_argument("--init-log-std", type=float, default=-0.5)
    p.add_argument("--no-obs-norm", action="store_true", help="관측 정규화 끄기 (비교 실험용)")
    p.add_argument("--save-every-steps", type=int, default=100_000)
    args = p.parse_args(argv)

    for k, v in ALGO_DEFAULTS[args.algo].items():
        if getattr(args, k) is None:
            setattr(args, k, v)
    if args.run_name is None:
        args.run_name = args.algo
    return args


# ======================================================================
# 관측 정규화: running mean / std  (10장 "Scale the Inputs")
# ======================================================================
class RunningMeanStd:
    def __init__(self, shape, eps=1e-4):
        self.mean = np.zeros(shape, np.float64)
        self.var = np.ones(shape, np.float64)
        self.count = eps

    def update(self, x: np.ndarray):
        b_mean, b_var, b_count = x.mean(axis=0), x.var(axis=0), x.shape[0]
        delta = b_mean - self.mean
        tot = self.count + b_count
        self.mean = self.mean + delta * b_count / tot
        m2 = self.var * self.count + b_var * b_count + delta ** 2 * self.count * b_count / tot
        self.var = m2 / tot
        self.count = tot

    def normalize(self, x: np.ndarray, clip: float = 10.0) -> np.ndarray:
        return np.clip((x - self.mean) / np.sqrt(self.var + 1e-8), -clip, clip).astype(np.float32)


class IdentityNorm:
    """--no-obs-norm 일 때 사용"""
    def __init__(self, shape):
        self.mean, self.var = np.zeros(shape), np.ones(shape)

    def update(self, x):
        pass

    def normalize(self, x, clip=10.0):
        return x.astype(np.float32)


# ======================================================================
# 신경망
# ======================================================================
def mlp(n_in, n_out, hidden):
    return nn.Sequential(
        nn.Linear(n_in, hidden), nn.Tanh(),
        nn.Linear(hidden, hidden), nn.Tanh(),
        nn.Linear(hidden, n_out),
    )


class ActorCritic(nn.Module):
    def __init__(self, obs_dim, act_dim, hidden, init_log_std):
        super().__init__()
        self.actor = mlp(obs_dim, act_dim, hidden)    # 행동 평균 μ(s)
        self.critic = mlp(obs_dim, 1, hidden)         # V(s)
        self.log_std = nn.Parameter(torch.full((act_dim,), init_log_std))  # 상태와 무관한 log σ

        for m in self.modules():
            if isinstance(m, nn.Linear):
                nn.init.orthogonal_(m.weight, np.sqrt(2))
                nn.init.zeros_(m.bias)
        nn.init.orthogonal_(self.actor[-1].weight, 0.01)   # 처음엔 μ≈0
        nn.init.orthogonal_(self.critic[-1].weight, 1.0)

    def dist(self, obs):
        mu = self.actor(obs)
        return Normal(mu, self.log_std.exp().expand_as(mu))

    def value(self, obs):
        return self.critic(obs).squeeze(-1)


@torch.no_grad()
def act(model, obs_np):
    """행동 샘플링. 환경에는 [-1,1]로 자른 값을 보내지만, log π 계산은 자르기 전 값으로 한다."""
    o = torch.as_tensor(obs_np)
    d = model.dist(o)
    a = d.sample()
    return a.numpy(), d.log_prob(a).sum(-1).numpy(), model.value(o).numpy()


# ======================================================================
# 이점 / return 계산
# ======================================================================
def compute_gae(segments, gamma, lam):
    """
    segments: [(transitions, bootstrap_value), ...]
      transitions = [(obs, act, logp, value, reward), ...]  한 에이전트의 연속 구간 (중간에 done 없음)
      bootstrap_value = 구간 끝 다음 상태의 V
          - 진짜로 끝남(terminated: 도착/넘어짐/이탈) → 0
          - 시간 초과(truncated) 또는 롤아웃 경계에서 잘림 → V(s_next)   (10장 Terminated vs Truncated)
    λ=1 이면 이점 = (bootstrap 포함) Monte Carlo return − V(s)  → REINFORCE with baseline
    """
    obs, acts, logps, advs, rets = [], [], [], [], []
    for traj, boot in segments:
        T = len(traj)
        vals = np.array([t[3] for t in traj] + [boot], dtype=np.float32)
        rews = np.array([t[4] for t in traj], dtype=np.float32)
        adv = np.zeros(T, dtype=np.float32)
        gae = 0.0
        for t in reversed(range(T)):
            delta = rews[t] + gamma * vals[t + 1] - vals[t]
            gae = delta + gamma * lam * gae
            adv[t] = gae
        obs.extend(t[0] for t in traj)
        acts.extend(t[1] for t in traj)
        logps.extend(t[2] for t in traj)
        advs.append(adv)
        rets.append(adv + vals[:-1])
    return (np.asarray(obs, np.float32), np.asarray(acts, np.float32), np.asarray(logps, np.float32),
            np.concatenate(advs), np.concatenate(rets))


# ======================================================================
# 업데이트 (알고리즘별 차이는 여기에만 있음)
# ======================================================================
def policy_update(model, opt, batch, args):
    b_obs, b_act, b_logp, b_adv, b_ret = (torch.as_tensor(x) for x in batch)
    b_adv = (b_adv - b_adv.mean()) / (b_adv.std() + 1e-8)  # 이점 정규화 (세 알고리즘 공통)
    n = len(b_obs)
    mb = args.minibatch_size if args.minibatch_size > 0 else n
    logs = defaultdict(list)

    for _ in range(args.epochs):
        perm = torch.randperm(n)
        for start in range(0, n, mb):
            idx = perm[start:start + mb]
            d = model.dist(b_obs[idx])
            new_logp = d.log_prob(b_act[idx]).sum(-1)
            log_ratio = new_logp - b_logp[idx]
            ratio = log_ratio.exp()                                   # π_new / π_old
            adv = b_adv[idx]

            if args.algo == "ppo":
                # clipped surrogate (9장)
                pg_loss = -torch.min(ratio * adv,
                                     ratio.clamp(1 - args.clip, 1 + args.clip) * adv).mean()
            else:
                # 일반 정책 그래디언트: ∇ log π(a|s) · Â  (7·8장)
                pg_loss = -(new_logp * adv).mean()

            v_loss = ((model.value(b_obs[idx]) - b_ret[idx]) ** 2).mean()
            entropy = d.entropy().sum(-1).mean()
            loss = pg_loss + args.vf_coef * v_loss - args.ent_coef * entropy

            opt.zero_grad()
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), args.max_grad_norm)
            opt.step()

            with torch.no_grad():
                logs["pg_loss"].append(pg_loss.item())
                logs["v_loss"].append(v_loss.item())
                logs["entropy"].append(entropy.item())
                logs["approx_kl"].append(((ratio - 1) - log_ratio).mean().item())
                logs["clip_frac"].append(((ratio - 1).abs() > args.clip).float().mean().item())
    return {k: float(np.mean(v)) for k, v in logs.items()}


# ======================================================================
# 환경 / 저장
# ======================================================================
def make_env(args):
    from mlagents_envs.environment import UnityEnvironment
    from mlagents_envs.side_channel.engine_configuration_channel import EngineConfigurationChannel
    from mlagents_envs.side_channel.environment_parameters_channel import EnvironmentParametersChannel
    from mlagents_envs.side_channel.stats_side_channel import StatsSideChannel

    engine, stats, params = EngineConfigurationChannel(), StatsSideChannel(), EnvironmentParametersChannel()
    if args.env_path is None:
        print("Unity 에디터에서 Play 버튼을 누르세요...")
    env = UnityEnvironment(file_name=args.env_path, worker_id=args.worker_id, seed=args.seed,
                           no_graphics=args.no_graphics, side_channels=[engine, stats, params],
                           timeout_wait=120)
    engine.set_configuration_parameters(time_scale=args.time_scale)
    if args.posture_weight is not None:
        params.set_float_parameter("posture_weight", float(args.posture_weight))
    return env, stats


def save_checkpoint(path, model, obs_norm, args, global_step):
    torch.save({
        "model": model.state_dict(),
        "obs_mean": obs_norm.mean, "obs_var": obs_norm.var,
        "args": vars(args), "global_step": global_step,
    }, path)


def nanmean(xs):
    xs = [x for x in xs if x == x]
    return float(np.mean(xs)) if xs else np.nan


# ======================================================================
# 메인 학습 루프
# ======================================================================
def train(args, env, stats, action_tuple_cls):
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    torch.set_num_threads(max(1, (os.cpu_count() or 2) // 2))

    run_dir = os.path.join("runs", f"{args.run_name}_s{args.seed}")
    os.makedirs(run_dir, exist_ok=True)
    done_marker = os.path.join(run_dir, "done.txt")
    if os.path.exists(done_marker):
        os.remove(done_marker)
    with open(os.path.join(run_dir, "config.json"), "w", encoding="utf-8") as f:
        json.dump(vars(args), f, indent=2, ensure_ascii=False)

    env.reset()
    behavior = list(env.behavior_specs)[0]
    spec = env.behavior_specs[behavior]
    obs_dim = spec.observation_specs[0].shape[0]
    act_dim = spec.action_spec.continuous_size
    print(f"[{args.run_name} seed={args.seed} algo={args.algo}] obs={obs_dim} act={act_dim} "
          f"rollout={args.rollout_steps} epochs={args.epochs} lr={args.lr} λ={args.lam} → {run_dir}")

    model = ActorCritic(obs_dim, act_dim, args.hidden, args.init_log_std)
    opt = torch.optim.Adam(model.parameters(), lr=args.lr, eps=1e-5)
    obs_norm = IdentityNorm(obs_dim) if args.no_obs_norm else RunningMeanStd(obs_dim)

    csv_file = open(os.path.join(run_dir, "progress.csv"), "w", newline="", encoding="utf-8")
    writer = None

    # REINFORCE는 끝난 에피소드만 학습에 쓴다 (롤아웃 경계에서 자르지 않음)
    cut_open_trajectories = args.algo != "reinforce"

    per_agent = defaultdict(list)   # aid → 아직 안 끝난 궤적 [(obs, act, logp, value, reward), ...]
    pending = {}                    # aid → 보상을 아직 못 받은 마지막 행동 (obs, act, logp, value)
    ep_ret = defaultdict(float)
    win_returns, win_updates = [], []     # 로그 구간 동안 모은 값
    global_step, update, last_log, next_save = 0, 0, 0, args.save_every_steps
    t_start, t_log = time.time(), time.time()
    dec, term = env.get_steps(behavior)

    try:
        while global_step < args.total_steps:
            segments, n_batch = [], 0

            # ---------------- 1) 데이터 수집 ----------------
            while n_batch < args.rollout_steps:
                # (a) 에피소드가 끝난 에이전트: 마지막 transition을 닫고 궤적을 segment로 확정
                if len(term) > 0:
                    t_obs = obs_norm.normalize(term.obs[0])
                    with torch.no_grad():
                        t_vals = model.value(torch.as_tensor(t_obs)).numpy()
                    for i, aid in enumerate(term.agent_id):
                        if aid not in pending:
                            continue
                        o, a, lp, v = pending.pop(aid)
                        r = float(term.reward[i])
                        per_agent[aid].append((o, a, lp, v, r))
                        global_step += 1
                        boot = float(t_vals[i]) if term.interrupted[i] else 0.0  # 시간초과면 V(s_T)로 이어 붙임
                        seg = per_agent.pop(aid)
                        segments.append((seg, boot))
                        n_batch += 1 if cut_open_trajectories else len(seg)
                        win_returns.append(ep_ret.pop(aid, 0.0) + r)

                # (b) 결정이 필요한 에이전트: 직전 행동의 보상을 기록하고 새 행동 선택
                if len(dec) > 0:
                    raw = dec.obs[0]
                    obs_norm.update(raw)
                    obs = obs_norm.normalize(raw)
                    for i, aid in enumerate(dec.agent_id):
                        if aid in pending:
                            o, a, lp, v = pending.pop(aid)
                            r = float(dec.reward[i])
                            per_agent[aid].append((o, a, lp, v, r))
                            ep_ret[aid] += r
                            global_step += 1
                            if cut_open_trajectories:
                                n_batch += 1
                    acts, logps, vals = act(model, obs)
                    for i, aid in enumerate(dec.agent_id):
                        pending[aid] = (obs[i], acts[i], logps[i], vals[i])
                    env.set_actions(behavior, action_tuple_cls(continuous=np.clip(acts, -1.0, 1.0).astype(np.float32)))

                env.step()
                dec, term = env.get_steps(behavior)

            if cut_open_trajectories:
                # 롤아웃 경계에서 아직 진행 중인 궤적: 다음 상태 V로 이어 붙여 잘라 둠
                for aid, traj in per_agent.items():
                    if traj:
                        boot = float(pending[aid][3]) if aid in pending else 0.0
                        segments.append((traj, boot))
                per_agent = defaultdict(list)

            # ---------------- 2) 업데이트 ----------------
            batch = compute_gae(segments, args.gamma, args.lam)
            win_updates.append(policy_update(model, opt, batch, args))
            update += 1

            # ---------------- 3) 로그 (LOG_EVERY_STEPS마다) ----------------
            if global_step - last_log >= LOG_EVERY_STEPS or global_step >= args.total_steps:
                fps = (global_step - last_log) / (time.time() - t_log)
                env_stats = {k.split("/")[-1]: float(np.mean([v[0] for v in vals]))
                             for k, vals in stats.get_and_reset_stats().items()}
                row = {
                    "update": update,
                    "global_step": global_step,
                    "time_min": (time.time() - t_start) / 60,
                    "fps": fps,
                    "episodes": len(win_returns),
                    "ep_return": nanmean(win_returns),
                    **{k: env_stats.get(k, np.nan) for k in STAT_KEYS},
                    "std": float(model.log_std.exp().mean().detach()),
                    **{k: nanmean([u[k] for u in win_updates]) for k in win_updates[0]},
                }
                if writer is None:
                    writer = csv.DictWriter(csv_file, fieldnames=list(row.keys()))
                    writer.writeheader()
                writer.writerow(row)
                csv_file.flush()
                print(f"[{args.algo} {update:5d}] step {global_step:>9,}  return {row['ep_return']:7.2f}  "
                      f"성공 {row['Success']:.2f}  넘어짐 {row['Fell']:.2f}  전진 {row['FinalProgress']:5.2f}m  "
                      f"완주 {row['FinishTime']:5.1f}s  앞발 {(row['ContactFL'] + row['ContactFR']) / 2:.2f}  "
                      f"std {row['std']:.2f}  kl {row['approx_kl']:.4f}  {fps:,.0f}/s")
                win_returns, win_updates = [], []
                last_log, t_log = global_step, time.time()

            if global_step >= next_save:
                save_checkpoint(os.path.join(run_dir, f"model_{global_step}.pt"), model, obs_norm, args, global_step)
                next_save += args.save_every_steps

        with open(done_marker, "w") as f:
            f.write(f"{global_step}\n")
    except KeyboardInterrupt:
        print("\n중단됨 (Ctrl+C) → 현재 모델 저장")
    finally:
        save_checkpoint(os.path.join(run_dir, "model_final.pt"), model, obs_norm, args, global_step)
        csv_file.close()
        env.close()
        print(f"저장 완료: {run_dir}")


def main():
    args = parse_args()
    from mlagents_envs.environment import ActionTuple
    env, stats = make_env(args)
    train(args, env, stats, ActionTuple)


if __name__ == "__main__":
    main()
