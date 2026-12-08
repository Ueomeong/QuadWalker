"""
실험 일괄 실행: 여러 설정 × 여러 시드를 차례로(또는 동시에) 학습하고, 끝나면 평가까지 한다.

  python run_experiments.py --env-path ..\\Build\\QuadWalker.exe --exp posture algo --parallel 2

- 이미 끝난 실행(runs/<이름>_s<시드>/done.txt 있음)은 건너뜀 → 중간에 꺼져도 다시 실행하면 남은 것만 돌림
  (중간에 끊긴 실행은 처음부터 다시 학습)
- 각 실행의 출력은 runs/<이름>_s<시드>/train.log, eval.log 에 저장
- 학습 후 play_policy.py 로 결정론적 평가 64 에피소드 → eval.json
"""
import argparse
import os
import queue
import subprocess
import sys
import threading
import time

# 실험 세트 정의: (run_name, algo, posture_weight)
EXPERIMENTS = {
    # 자세 페널티 세기에 따른 걸음걸이 변화 (PPO)
    "posture": [(f"ppo_pw{w}", "ppo", w) for w in (0, 2, 10, 30)],
    # 알고리즘 비교 (걷기가 나온 weight 30에서)
    "algo": [(f"{a}_pw30", a, 30) for a in ("reinforce", "a2c", "ppo")],
}


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--env-path", required=True, help="빌드한 QuadWalker.exe 경로")
    p.add_argument("--exp", nargs="+", default=["posture", "algo"], choices=list(EXPERIMENTS))
    p.add_argument("--seeds", nargs="+", type=int, default=[0, 1, 2, 3, 4])
    p.add_argument("--total-steps", type=int, default=400_000)
    p.add_argument("--parallel", type=int, default=2, help="동시에 돌릴 학습 수 (CPU 코어/메모리에 맞게)")
    p.add_argument("--eval-episodes", type=int, default=64)
    p.add_argument("--base-worker-id", type=int, default=1)
    p.add_argument("--dry-run", action="store_true", help="실행할 목록만 출력")
    return p.parse_args()


def build_jobs(args):
    jobs, seen = [], set()
    for exp in args.exp:
        for name, algo, pw in EXPERIMENTS[exp]:
            for s in args.seeds:
                if (name, s) in seen:          # ppo_pw30 은 두 세트에 다 있음 → 한 번만
                    continue
                seen.add((name, s))
                jobs.append(dict(name=name, algo=algo, pw=pw, seed=s))
    return jobs


def run_job(job, worker_id, args):
    run_dir = os.path.join("runs", f"{job['name']}_s{job['seed']}")
    os.makedirs(run_dir, exist_ok=True)
    py = sys.executable

    if not os.path.exists(os.path.join(run_dir, "done.txt")):
        cmd = [py, "train.py", "--algo", job["algo"], "--run-name", job["name"], "--seed", str(job["seed"]),
               "--posture-weight", str(job["pw"]), "--total-steps", str(args.total_steps),
               "--env-path", args.env_path, "--no-graphics", "--worker-id", str(worker_id)]
        with open(os.path.join(run_dir, "train.log"), "w", encoding="utf-8") as log:
            rc = subprocess.call(cmd, stdout=log, stderr=subprocess.STDOUT)
        if rc != 0 or not os.path.exists(os.path.join(run_dir, "done.txt")):
            return f"학습 실패 (train.log 확인)"

    if not os.path.exists(os.path.join(run_dir, "eval.json")):
        cmd = [py, "play_policy.py", os.path.join(run_dir, "model_final.pt"), "--save",
               "--episodes", str(args.eval_episodes), "--time-scale", "20",
               "--env-path", args.env_path, "--no-graphics", "--worker-id", str(worker_id)]
        with open(os.path.join(run_dir, "eval.log"), "w", encoding="utf-8") as log:
            rc = subprocess.call(cmd, stdout=log, stderr=subprocess.STDOUT)
        if rc != 0:
            return "평가 실패 (eval.log 확인)"
    return "완료"


def main():
    args = parse_args()
    args.env_path = os.path.abspath(args.env_path)
    jobs = build_jobs(args)
    todo = [j for j in jobs
            if not (os.path.exists(f"runs/{j['name']}_s{j['seed']}/done.txt")
                    and os.path.exists(f"runs/{j['name']}_s{j['seed']}/eval.json"))]
    print(f"전체 {len(jobs)}개 중 남은 실행 {len(todo)}개, 동시에 {args.parallel}개씩")
    for j in todo:
        print(f"  - {j['name']}_s{j['seed']}  (algo={j['algo']}, posture_weight={j['pw']})")
    if args.dry_run or not todo:
        return

    q = queue.Queue()
    for j in todo:
        q.put(j)
    lock = threading.Lock()
    finished = [0]
    t0 = time.time()

    def worker(slot):
        wid = args.base_worker_id + slot
        while True:
            try:
                job = q.get_nowait()
            except queue.Empty:
                return
            tag = f"{job['name']}_s{job['seed']}"
            with lock:
                print(f"[시작] {tag}  (worker {wid})")
            result = run_job(job, wid, args)
            with lock:
                finished[0] += 1
                print(f"[{result}] {tag}  ({finished[0]}/{len(todo)}, 경과 {(time.time() - t0) / 60:.0f}분)")

    threads = [threading.Thread(target=worker, args=(i,)) for i in range(args.parallel)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    print("모든 실행 끝. 그래프: python plot_results.py")


if __name__ == "__main__":
    main()
