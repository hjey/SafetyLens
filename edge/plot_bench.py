"""벤치마크 결과 그래프 v2 (12/8 개정). bench_<태그>/ 폴더의 summary.csv 와 lat_<방식>_r<라운드>.csv 를 읽는다.

사용법 (matplotlib 가 있는 PC에서 폴더를 복사해 와서 실행 권장):
    python3 plot_bench.py bench_run1
결과: bench_run1/benchmark_plots.png

v1 과 달라진 점:
  - 방식이 여러 라운드로 측정되므로 막대는 라운드 평균, 점은 라운드별 값(변동이 보이게)
  - 방식: pytorch, onnx(FP32, 기준선=회색), onnx_fp16, trt(FP16), trt32(FP32, 빗금)
  - 색은 방식(엔티티)에 고정: 파랑=PyTorch, 주황=ONNX FP16, 청록=TensorRT, 회색=ONNX FP32 기준선
"""
import csv
import re
import sys
from collections import defaultdict
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import NullFormatter
import numpy as np

# 방식 이름(run_benchmark.sh 의 BACKENDS 값) -> (summary.csv 의 backend, precision)
KEY = {"pytorch": ("pytorch", "FP32"), "onnx": ("onnx", "FP32"), "onnx_fp16": ("onnx_fp16", "FP16"),
       "trt": ("trt", "FP16"), "trt32": ("trt", "FP32"), "trt_int8": ("trt", "INT8")}
REV = {v: k for k, v in KEY.items()}
ORDER = ["pytorch", "onnx", "onnx_fp16", "trt32", "trt", "trt_int8"]
# English labels so the figure can go straight into the README.
NAMES = {"pytorch": "PyTorch FP32", "onnx": "ONNX FP32 (reference)", "onnx_fp16": "ONNX FP16 (CUDA)",
         "trt32": "TensorRT FP32", "trt": "TensorRT FP16", "trt_int8": "TensorRT INT8"}
# Validated categorical slots 1-3 (blue, orange, aqua) + neutral gray for the reference. TRT FP32 = same hue + hatch.
COLORS = {"pytorch": "#257de0", "onnx": "#9c9c9c", "onnx_fp16": "#f47230", "trt32": "#00b894", "trt": "#00b894", "trt_int8": "#00b894"}
HATCH = {"trt32": "///", "trt_int8": "\\\\\\"}   # 같은 엔진(TensorRT)=같은 색, 정밀도는 빗금으로 구분
LS = {"trt32": "--", "trt_int8": ":"}
INK, INK2, GRID = "#191919", "#666666", "#e6e6e6"


def load(folder):
    per = defaultdict(list)          # 방식 -> [행 dict, ...] (라운드별)
    with open(folder / "summary.csv", newline="") as f:
        for r in csv.DictReader(f):
            name = REV.get((r["backend"], r["precision"]))
            if name:
                per[name].append(r)
    lat = defaultdict(dict)          # 방식 -> {라운드: 지연 배열}
    for p in folder.glob("lat_*_r*.csv"):
        m = re.fullmatch(r"lat_(.+)_r(\d+)\.csv", p.name)
        if m and m.group(1) in KEY:
            lat[m.group(1)][int(m.group(2))] = np.loadtxt(p, skiprows=1)
    names = [n for n in ORDER if n in per]
    return names, per, lat


def tail_table(names, per):
    """방식별 꼬리 지연: 라운드별 행 + 평균 (README 임베디드 ① 표용). 이상 회차가 평균에 묻히지 않게 라운드별로도 찍는다."""
    cols = ["mean_ms", "p50_ms", "p95_ms", "p99_ms", "max_ms", "cov_pct"]
    print("방식, 라운드, " + ", ".join(cols) + ", p99/p50")
    for n in names:
        rows = sorted(per[n], key=lambda r: int(r["round"]))
        for r in rows:
            v = {c: float(r[c]) for c in cols}
            print(f"{NAMES[n]}, {r['round']}, " + ", ".join(f"{v[c]:.3f}" for c in cols) + f", {v['p99_ms'] / v['p50_ms']:.3f}")
        m = {c: np.mean([float(r[c]) for r in rows]) for c in cols}
        print(f"{NAMES[n]}, 평균, " + ", ".join(f"{m[c]:.3f}" for c in cols) + f", {m['p99_ms'] / m['p50_ms']:.3f}")


def style(ax, title, xlabel=None, ylabel=None):
    ax.set_title(title, loc="left", fontsize=11, color=INK)
    ax.set_xlabel(xlabel or "", color=INK2)
    ax.set_ylabel(ylabel or "", color=INK2)
    ax.grid(axis="y", color=GRID, linewidth=0.6)
    ax.set_axisbelow(True)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    for s in ("left", "bottom"):
        ax.spines[s].set_color(GRID)
    ax.tick_params(colors=INK2)


def bars(ax, names, per, key, title, ylabel, fmt):
    xs = np.arange(len(names))
    means, pts = [], []
    for n in names:
        v = [float(r[key]) for r in per[n] if r.get(key, "") not in ("", "nan")]
        means.append(np.mean(v) if v else 0.0)
        pts.append(v)
    for x, n, m in zip(xs, names, means):
        ax.bar(x, m, width=0.55, color=COLORS[n], hatch=HATCH.get(n), edgecolor="white", linewidth=0)
    for x, v in zip(xs, pts):                       # 라운드별 점: 변동이 보이도록
        ax.scatter([x] * len(v), v, s=14, color=INK, zorder=3)
    for x, m, v in zip(xs, means, pts):             # 값을 직접 쓴다 (색에만 의존하지 않기). 점을 가리지 않게 가장 높은 점 위에 둔다
        ax.annotate(fmt.format(m), (x, max([m] + v)), xytext=(0, 6), textcoords="offset points",
                    ha="center", va="bottom", color=INK, fontsize=10)
    ax.set_xticks(xs, [NAMES[n] for n in names], fontsize=8)
    top = max([max(v) for v in pts if v] + [max(means) if means else 1])
    ax.set_ylim(0, top * 1.18)
    style(ax, title, ylabel=ylabel)


def main(folder):
    folder = Path(folder)
    names, per, lat = load(folder)
    if not names:
        raise SystemExit("summary.csv 에서 그릴 방식을 찾지 못했습니다")
    tail_table(names, per)
    fig, axes = plt.subplots(2, 2, figsize=(12, 8), facecolor="white")

    bars(axes[0, 0], names, per, "mean_ms", "Mean latency per round (lower is better)", "ms", "{:.1f} ms")
    bars(axes[0, 1], names, per, "energy_mj_net", "Energy per inference, idle subtracted (lower is better)", "mJ", "{:.0f} mJ")

    ax = axes[1, 0]  # 분포: 모든 라운드를 합쳐서, x축은 로그 눈금
    pooled = {n: np.concatenate(list(lat[n].values())) for n in names if lat.get(n)}
    if pooled:
        allv = np.concatenate(list(pooled.values()))
        bins = np.geomspace(allv.min(), allv.max(), 80)
        for n, v in pooled.items():
            ax.hist(v, bins=bins, histtype="step", linewidth=1.5, color=COLORS[n],
                    linestyle=LS.get(n, "-"),
                    weights=np.full(len(v), 100 / len(v)), label=NAMES[n])
        ax.set_xscale("log")
        ax.xaxis.set_minor_formatter(NullFormatter())
        ax.set_ylim(0, 128)
        ax.set_xticks([8, 10, 13, 20])
        ax.set_xticklabels(["8", "10", "13", "20"])
        ax.legend(frameon=False, labelcolor=INK, fontsize=8, loc="upper center", ncol=3)
    style(ax, "Latency distribution (all rounds pooled)", "ms (log scale)", "share of all runs (%)")

    ax = axes[1, 1]  # 시간 흐름: 첫 라운드에서 측정 중 느려지는지 (열 영향 확인)
    for n in names:
        if lat.get(n):
            r1 = lat[n][min(lat[n])]
            ax.plot(np.cumsum(r1) / 1000, r1, linewidth=0.5, color=COLORS[n], label=NAMES[n],
                    linestyle=LS.get(n, "-"))
    style(ax, "Latency during the measurement (first round)", "elapsed time (s)", "ms")
    # 시간 흐름 그래프의 범례: 선이 없는 가장 넓은 세로 빈틈의 한가운데에 둔다 (선을 가리거나 잘리지 않게)
    meds = sorted(float(np.median(lat[n][min(lat[n])])) for n in names if lat.get(n))
    if len(meds) >= 2:
        gap = max(range(len(meds) - 1), key=lambda k: meds[k + 1] - meds[k])
        ymid = (meds[gap] + meds[gap + 1]) / 2
        leg = ax.legend(frameon=False, labelcolor=INK, fontsize=8, loc="center", ncol=3,
                        bbox_to_anchor=(0.5, ymid), bbox_transform=ax.get_yaxis_transform())
    elif meds:
        leg = ax.legend(frameon=False, labelcolor=INK, fontsize=8, loc="upper right")
    else:
        leg = None
    if leg:
        for h in leg.get_lines():
            h.set_linewidth(2)

    mode = ""
    nv = folder / "nvpmodel.txt"
    if nv.exists():
        first = (nv.read_text().splitlines() or [""])[0].replace("NV Power Mode:", "").strip()
        mode = f" | power mode: {first}" if first else ""
    tag = per[names[0]][0].get("tag", "")
    n_rounds = len({r["round"] for n in names for r in per[n]})
    fig.suptitle(f"MoViNet A0 on Jetson Orin Nano, run {tag}, {n_rounds} round(s){mode}", color=INK, x=0.01, ha="left")
    fig.tight_layout()
    out = folder / "benchmark_plots.png"
    fig.savefig(out, dpi=150)
    print("저장:", out)


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else "bench_run1")
