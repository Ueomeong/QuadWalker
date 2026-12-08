"""
실험 결과 그래프 + 요약 표

  python plot_results.py                 # posture, algo 둘 다
  python plot_results.py --exp posture

입력:  runs/<그룹>_s<시드>/progress.csv, eval.json
출력:  figures/<실험>_curves.png   학습 곡선 (시드 평균 ± 95% 신뢰구간)
       figures/<실험>_eval.png     최종 평가 막대그래프 (시드 평균 ± 95% 신뢰구간)
       figures/<실험>_summary.csv  요약 표 (보고서 표로 그대로 사용)
필요 패키지: pip install matplotlib pandas
"""
import argparse
import glob
import json
import math
import os
import re
import warnings

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager

EXPERIMENTS = {
    "posture": {"title": "자세 페널티 세기 비교 (PPO)",
                "groups": [("ppo_pw0", "w = 0"), ("ppo_pw2", "w = 2"), ("ppo_pw10", "w = 10"), ("ppo_pw30", "w = 30")]},
    "algo": {"title": "알고리즘 비교 (자세 페널티 w = 30)",
             "groups": [("reinforce_pw30", "REINFORCE"), ("a2c_pw30", "A2C"), ("ppo_pw30", "PPO")]},
}
# 범주형 색 (고정 순서, 색약 대비 검증 완료) + 선 모양으로 한 번 더 구분
COLORS = ["#257de0", "#f47230", "#00b894", "#f2a600"]
STYLES = ["-", "--", "-.", ":"]
MARKERS = ["o", "s", "^", "D"]
TEXT, TEXT2, GRID = "#1f1f1f", "#5c5c5c", "#e6e6e6"

CURVE_PANELS = [  # (progress.csv 열, 제목, y축)
    ("Success", "성공률", "비율"),
    ("FinishTime", "완주 시간 (도착한 에피소드)", "초"),
    ("FrontContact", "앞발 접촉 비율", "비율"),
    ("TiltDeg", "평균 몸통 기울기", "도(°)"),
]
EVAL_PANELS = [  # (eval.json 키, 제목, y축)
    ("finish_time_mean", "완주 시간", "초"),
    ("FrontContact", "앞발 접촉 비율", "비율"),
    ("RearContact", "뒷발 접촉 비율", "비율"),
    ("TiltDeg", "평균 몸통 기울기", "도(°)"),
]
RATE_COLS = {"Success", "FrontContact", "Fell", "OffTrack", "Timeout"}
T95 = [12.706, 4.303, 3.182, 2.776, 2.571, 2.447, 2.365, 2.306, 2.262, 2.228]


warnings.filterwarnings("ignore", category=RuntimeWarning)  # 빈 구간 nanmean 경고 숨김


def setup_style():
    have = {f.name for f in font_manager.fontManager.ttflist}
    for name in ("Malgun Gothic", "AppleGothic", "NanumGothic", "Noto Sans CJK KR"):
        if name in have:
            plt.rcParams["font.family"] = name
            break
    plt.rcParams.update({
        "axes.unicode_minus": False, "font.size": 10,
        "axes.edgecolor": GRID, "axes.labelcolor": TEXT2, "axes.titlecolor": TEXT,
        "xtick.color": TEXT2, "ytick.color": TEXT2, "axes.grid": True, "grid.color": GRID,
        "grid.linewidth": 0.8, "axes.spines.top": False, "axes.spines.right": False,
        "legend.frameon": False, "figure.dpi": 150,
    })


def ci95(values):
    """평균, 95% 신뢰구간 반폭 (t 분포)"""
    v = np.asarray([x for x in values if x is not None and not math.isnan(x)], float)
    if len(v) == 0:
        return np.nan, np.nan, 0
    if len(v) == 1:
        return float(v[0]), np.nan, 1
    t = T95[len(v) - 2] if len(v) - 2 < len(T95) else 1.96
    return float(v.mean()), float(t * v.std(ddof=1) / math.sqrt(len(v))), len(v)


def load_group(prefix):
    runs = []
    for d in sorted(glob.glob(os.path.join("runs", f"{prefix}_s*"))):
        if not re.fullmatch(rf"{re.escape(prefix)}_s\d+", os.path.basename(d)):
            continue
        prog = os.path.join(d, "progress.csv")
        if not os.path.exists(prog):
            continue
        df = pd.read_csv(prog)
        df["FrontContact"] = (df["ContactFL"] + df["ContactFR"]) / 2
        ev = None
        if os.path.exists(os.path.join(d, "eval.json")):
            with open(os.path.join(d, "eval.json"), encoding="utf-8") as f:
                ev = json.load(f)
            ev["FrontContact"] = (ev.get("ContactFL", np.nan) + ev.get("ContactFR", np.nan)) / 2
            ev["RearContact"] = (ev.get("ContactBL", np.nan) + ev.get("ContactBR", np.nan)) / 2
        runs.append({"dir": d, "df": df, "eval": ev})
    return runs


def curve_on_grid(runs, col, grid, smooth=3):
    """시드마다 공통 x 격자로 보간 → (시드 수 × 격자) 배열"""
    out = []
    for r in runs:
        df = r["df"][["global_step", col]].dropna()
        if len(df) < 2:
            out.append(np.full(len(grid), np.nan))
            continue
        y = df[col].rolling(smooth, min_periods=1).mean().to_numpy()
        x = df["global_step"].to_numpy()
        yi = np.interp(grid, x, y)
        yi[(grid < x[0]) | (grid > x[-1])] = np.nan
        out.append(yi)
    return np.array(out)


def direct_labels(ax, items, min_gap_frac=0.07):
    """선 끝에 이름 붙이기 (겹치지 않게 세로로 밀어냄). 글자는 텍스트 색, 옆 점이 시리즈 색"""
    items = [it for it in items if not math.isnan(it[1])]
    if not items:
        return
    lo, hi = ax.get_ylim()
    gap = (hi - lo) * min_gap_frac
    items.sort(key=lambda it: it[1])
    ys = []
    for _, y, _, _ in items:
        ys.append(max(y, ys[-1] + gap) if ys else y)
    x_end = ax.get_xlim()[1]
    for (label, _, color, _), y in zip(items, ys):
        ax.plot([x_end], [y], marker="o", ms=4, color=color, clip_on=False, zorder=5)
        ax.annotate(label, (x_end, y), xytext=(6, 0), textcoords="offset points",
                    va="center", fontsize=8, color=TEXT, annotation_clip=False)


def steps_to_threshold(run, thr=0.9, smooth=3):
    df = run["df"][["global_step", "Success"]].dropna()
    s = df["Success"].rolling(smooth, min_periods=1).mean()
    hit = df["global_step"][s >= thr]
    return float(hit.iloc[0]) if len(hit) else np.nan


def plot_experiment(name, cfg, out_dir):
    groups = [(p, lab, load_group(p)) for p, lab in cfg["groups"]]
    groups = [g for g in groups if g[2]]
    if not groups:
        print(f"[{name}] 결과 폴더가 없어 건너뜀")
        return
    max_step = min(r["df"]["global_step"].max() for _, _, runs in groups for r in runs)
    grid = np.linspace(0, max_step, 100)

    # ---------- 1) 학습 곡선 ----------
    fig, axes = plt.subplots(2, 2, figsize=(11, 7), constrained_layout=True)
    for ax, (col, title, ylab) in zip(axes.flat, CURVE_PANELS):
        ends = []
        for gi, (prefix, label, runs) in enumerate(groups):
            Y = curve_on_grid(runs, col, grid)
            n = np.sum(~np.isnan(Y), axis=0)
            with np.errstate(all="ignore"):
                mean = np.nanmean(Y, axis=0)
                sd = np.nanstd(Y, axis=0, ddof=1)
            t = np.array([T95[k - 2] if 2 <= k <= len(T95) + 1 else (1.96 if k > 1 else np.nan) for k in n])
            half = t * sd / np.sqrt(np.maximum(n, 1))
            c = COLORS[gi % len(COLORS)]
            lo_b, hi_b = mean - half, mean + half
            if col in RATE_COLS:                      # 비율은 [0, 1] 밖으로 신뢰구간이 나가지 않게
                lo_b, hi_b = np.clip(lo_b, 0, 1), np.clip(hi_b, 0, 1)
            else:
                lo_b = np.maximum(lo_b, 0)
            ax.plot(grid, mean, color=c, lw=2, ls=STYLES[gi % 4], label=f"{label} (n={len(runs)})")
            ax.fill_between(grid, lo_b, hi_b, color=c, alpha=0.15, lw=0)
            last = mean[~np.isnan(mean)]
            ends.append((label, last[-1] if len(last) else np.nan, c, gi))
        ax.set_title(title, loc="left", fontsize=11)
        ax.set_ylabel(ylab)
        ax.set_xlabel("학습 스텝")
        ax.xaxis.set_major_formatter(matplotlib.ticker.FuncFormatter(lambda x, _: f"{x / 1000:.0f}k"))
        if len(groups) <= 4:
            direct_labels(ax, ends)
    handles, labels = axes.flat[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper right", ncol=len(groups), fontsize=9, handlelength=3)
    fig.suptitle(f"{cfg['title']} — 학습 곡선 (시드 평균 ± 95% CI)", x=0.01, ha="left", color=TEXT)
    path = os.path.join(out_dir, f"{name}_curves.png")
    fig.savefig(path, bbox_inches="tight")
    plt.close(fig)
    print(f"저장: {path}")

    # ---------- 2) 요약 표 ----------
    rows = []
    for prefix, label, runs in groups:
        evals = [r["eval"] for r in runs if r["eval"]]
        row = {"group": label, "seeds": len(runs), "evaluated": len(evals)}
        for key in ("success_rate", "finish_time_mean", "FrontContact", "RearContact", "TiltDeg", "PitchDeg"):
            m, h, _ = ci95([e.get(key, np.nan) for e in evals])
            row[key] = m
            row[key + "_ci95"] = h
        st = [steps_to_threshold(r) for r in runs]
        m, h, k = ci95(st)
        row["steps_to_90pct"], row["steps_to_90pct_ci95"] = m, h
        row["reached_90pct"] = f"{k}/{len(runs)}"
        rows.append(row)
    table = pd.DataFrame(rows)
    path = os.path.join(out_dir, f"{name}_summary.csv")
    table.to_csv(path, index=False, encoding="utf-8-sig")
    print(f"저장: {path}")
    show = table[["group", "seeds", "success_rate", "finish_time_mean", "finish_time_mean_ci95",
                  "FrontContact", "RearContact", "TiltDeg", "steps_to_90pct", "reached_90pct"]]
    print(show.to_string(index=False, float_format=lambda v: f"{v:.3g}"))

    # ---------- 3) 최종 평가 막대 ----------
    if table["evaluated"].sum() == 0:
        return
    fig, axes = plt.subplots(1, len(EVAL_PANELS), figsize=(13, 3.6), constrained_layout=True)
    xs = np.arange(len(groups))
    for ax, (key, title, ylab) in zip(axes, EVAL_PANELS):
        means = table[key].to_numpy()
        errs = np.nan_to_num(table[key + "_ci95"].to_numpy())
        for gi in range(len(groups)):
            ax.bar(xs[gi], means[gi], width=0.6, color=COLORS[gi % len(COLORS)],
                   edgecolor="white", linewidth=2, zorder=2)
            ax.errorbar(xs[gi], means[gi], yerr=errs[gi], color=TEXT, capsize=4, lw=1.2, zorder=3)
            if not math.isnan(means[gi]):
                ax.annotate(f"{means[gi]:.2f}", (xs[gi], means[gi] + errs[gi]), xytext=(0, 3),
                            textcoords="offset points", ha="center", fontsize=8, color=TEXT)
            else:
                ax.annotate("도착 없음", (xs[gi], 0), xytext=(0, 4), textcoords="offset points",
                            ha="center", fontsize=8, color=TEXT2)
        ax.set_xticks(xs, [g[1] for g in groups], fontsize=8)
        ax.set_title(title, loc="left", fontsize=11)
        ax.set_ylabel(ylab)
        ax.grid(axis="x", visible=False)
    fig.suptitle(f"{cfg['title']} — 학습 후 결정론적 평가 (시드 평균 ± 95% CI)", x=0.01, ha="left", color=TEXT)
    path = os.path.join(out_dir, f"{name}_eval.png")
    fig.savefig(path, bbox_inches="tight")
    plt.close(fig)
    print(f"저장: {path}")


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--exp", nargs="+", default=list(EXPERIMENTS), choices=list(EXPERIMENTS))
    p.add_argument("--out", default="figures")
    args = p.parse_args()
    setup_style()
    os.makedirs(args.out, exist_ok=True)
    for name in args.exp:
        print(f"\n===== {name} =====")
        plot_experiment(name, EXPERIMENTS[name], args.out)


if __name__ == "__main__":
    main()