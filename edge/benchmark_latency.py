"""MoViNet A0 지연 시간/전력 벤치마크 v2 (12/8 개정: MLPerf + NVIDIA 방식을 합친 측정 규칙).

한 번에 한 방식만 잰다. 보통은 run_benchmark.sh 가 방식들을 번갈아 부른다.

측정 정의 (모든 방식 동일, summary.csv 의 timing_scope 에도 기록):
    numpy 입력(1,3,8,172,172) -> [GPU로 복사 -> 추론 -> CPU로 복사] -> numpy 출력
    즉 '모델 단계 전체'의 시간이고 복사 시간을 포함한다. 영상 읽기/전처리는 포함하지 않는다.
    (MLPerf도 전처리는 시간에 넣지 않는다. 우리는 종단 파이프라인이 목표이므로 이 범위를 표에 적는다.)

v1 에서 바뀐 것:
    - 입력: 실제 클립 프레임(--clips-dir)을 돌려가며 쓴다. 없으면 랜덤 입력(예비 측정, input_kind=random).
    - 종료 조건: --duration 초 AND --min-runs 회를 둘 다 채울 때까지 (MLPerf: 1024회, 60초).
    - 워밍업 기본 50회, p90 추가, 시간 흐름에 따른 변화율(drift_pct) 추가.
    - 전력: 측정 구간 앞뒤 --trim-s 초는 로그 시각 오차(1초 해상도) 때문에 제외하고 평균.
    - 대기 전력 로그를 여러 개 받아 평균(측정 전, 후).
    - 시작/종료 온도(tj_start_c, tj_end_c), 모델 파일 해시, 라운드/순서 기록.
    - 백엔드 추가: onnx_fp16, trt 의 정밀도 라벨(--trt-label), 자체 시험용 fake.

사용 예:
    python3 benchmark_latency.py --backend trt --engine movinet_a0_fp16.engine --clips-dir clips \
        --tag run1 --round 1 --order 2 --tegra-log bench_run1/tegra_trt_r1.txt \
        --idle-log bench_run1/tegra_idle_start.txt bench_run1/tegra_idle_end.txt \
        --out bench_run1/summary.csv --raw bench_run1/lat_trt_r1.csv
"""
import argparse
import csv
import datetime as dt
import hashlib
import re
import time
from pathlib import Path

import numpy as np

SHAPE = (1, 3, 8, 172, 172)
TIMING_SCOPE = "host_to_host (numpy in -> numpy out, H2D/D2H included, preprocessing excluded)"


# ---------------------------------------------------------------- 백엔드
def make_pytorch():
    import torch
    from movinets import MoViNet
    from movinets.config import _C

    model = MoViNet(_C.MODEL.MoViNetA0, causal=False, pretrained=True).cuda().eval()

    def run(x):
        with torch.inference_mode():
            y = model(torch.from_numpy(x).cuda())
        return y.float().cpu().numpy()

    return run, "FP32"


def make_onnx(path, precision="FP32", cpu_only=False):
    import onnxruntime as ort

    providers = ["CPUExecutionProvider"] if cpu_only else ["CUDAExecutionProvider", "CPUExecutionProvider"]
    sess = ort.InferenceSession(path, providers=providers)
    print("ONNX providers:", sess.get_providers())
    name = sess.get_inputs()[0].name
    return (lambda x: sess.run(None, {name: x})[0]), precision


def make_trt(engine, label="FP16"):
    from trt_check import TrtRunner  # 같은 폴더의 trt_check.py 재사용

    r = TrtRunner(engine)
    return r.run, label


def make_fake():
    """GPU 없이 이 스크립트의 로직만 시험하기 위한 가짜 백엔드 (3~5ms + 가끔 느린 값)."""
    rng = np.random.default_rng(1)

    def run(x):
        time.sleep(0.003 + 0.002 * rng.random() + (0.02 if rng.random() < 0.01 else 0))
        return np.zeros((1, 600), dtype=np.float32)

    return run, "FAKE"


# ---------------------------------------------------------------- 입력
def load_inputs(clips_dir, n_inputs):
    """clips_dir 의 클립에서 전체 클립 입력(8프레임 균등 추출)을 n_inputs 개까지 만든다."""
    from eval_clips import read_all_frames, whole_clip_input  # 평가 코드와 같은 전처리

    paths = sorted(p for p in Path(clips_dir).iterdir()
                   if p.suffix.lower() in {".mp4", ".mov", ".avi", ".mkv"})
    if not paths:
        raise SystemExit(f"{clips_dir} 에 영상이 없습니다")
    step = max(len(paths) // n_inputs, 1)
    xs = []
    for p in paths[::step][:n_inputs]:
        frames, _ = read_all_frames(p)
        xs.append(whole_clip_input(frames))
    for x in xs:
        assert x.shape == SHAPE, f"입력 모양이 다릅니다: {x.shape}"
    return xs


# ---------------------------------------------------------------- 기타 도구
def file_sha256(path, n=12):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()[:n]


def read_tj():
    """접합부(Tj) 온도(°C). 'tj' 이름의 thermal zone 이 있으면 그것, 없으면 모든 zone 의 최댓값."""
    zones = sorted(Path("/sys/class/thermal").glob("thermal_zone*"))
    best, mx = None, float("nan")
    for z in zones:
        try:
            t = int((z / "temp").read_text()) / 1000.0
            typ = (z / "type").read_text().strip().lower()
        except Exception:
            continue
        if "tj" in typ:
            best = t
        mx = t if np.isnan(mx) else max(mx, t)
    return best if best is not None else mx


# ---------------------------------------------------------------- tegrastats 파싱
TS_RE = re.compile(r"^(\d\d-\d\d-\d{4} \d\d:\d\d:\d\d)")
PWR_RE = re.compile(r"VDD_IN (\d+)mW")
GPU_RE = re.compile(r"GR3D_FREQ (\d+)%")
TJ_RE = re.compile(r"tj@([\d.]+)C")
CPU_RE = re.compile(r"CPU \[(.*?)\]")


def parse_tegrastats(path, t_start=None, t_end=None):
    """tegrastats 로그에서 [t_start, t_end] 구간의 평균/최대값을 구한다. (로그 시각은 1초 해상도)"""
    power, gpu, tj, cpu = [], [], [], []
    n_lines = n_used = 0
    for line in Path(path).read_text(errors="ignore").splitlines():
        n_lines += 1
        m = TS_RE.match(line)
        if t_start and t_end and m:
            t = dt.datetime.strptime(m.group(1), "%m-%d-%Y %H:%M:%S")
            if not (t_start.replace(microsecond=0) <= t <= t_end):
                continue
        n_used += 1
        if (m := PWR_RE.search(line)):
            power.append(int(m.group(1)) / 1000.0)
        if (m := GPU_RE.search(line)):
            gpu.append(int(m.group(1)))
        if (m := TJ_RE.search(line)):
            tj.append(float(m.group(1)))
        if (m := CPU_RE.search(line)):
            vals = [int(v.split("%")[0]) for v in m.group(1).split(",") if "%" in v]
            if vals:
                cpu.append(sum(vals) / len(vals))
    avg = lambda a: float(np.mean(a)) if a else float("nan")
    mx = lambda a: float(np.max(a)) if a else float("nan")
    sd = lambda a: float(np.std(a)) if a else float("nan")
    return {
        "samples": n_used, "lines": n_lines,
        "power_avg_w": avg(power), "power_std_w": sd(power), "power_max_w": mx(power),
        "tj_max_c": mx(tj), "gpu_load_avg": avg(gpu), "cpu_load_avg": avg(cpu),
    }


FIELDS = [
    "tag", "round", "order", "backend", "precision", "model_file", "model_sha256", "input_kind", "n_inputs",
    "timing_scope", "warmup", "runs", "duration_s",
    "mean_ms", "std_ms", "p50_ms", "p90_ms", "p95_ms", "p99_ms", "min_ms", "max_ms", "cov_pct", "drift_pct",
    "clips_per_s", "tj_start_c", "tj_end_c",
    "power_avg_w", "power_std_w", "power_max_w", "tj_max_c", "gpu_load_avg", "cpu_load_avg", "tegra_samples",
    "idle_power_w", "idle_power_spread_w", "energy_mj_gross", "energy_mj_net",
]


# ---------------------------------------------------------------- 메인
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--backend", required=True,
                    choices=["pytorch", "onnx", "onnx_fp16", "trt", "onnx_cpu", "onnx_int8", "onnx_int8_cpu", "fake"],
                    help="onnx: FP32 모델, onnx_fp16: --onnx-fp16 모델, trt: --engine 엔진, "
                         "*_cpu: CPU 실행기만(원인 분리용), fake: 로직 시험용")
    ap.add_argument("--onnx", default="movinet_a0_folded.onnx")
    ap.add_argument("--onnx-fp16", default="movinet_a0_folded_fp16.onnx")
    ap.add_argument("--onnx-int8", default="movinet_a0_int8.onnx")
    ap.add_argument("--engine", default="movinet_a0_fp16.engine")
    ap.add_argument("--trt-label", default="FP16", help="엔진의 정밀도 표시 (예: FP16, FP32)")
    ap.add_argument("--clips-dir", default=None, help="실제 입력으로 쓸 클립 폴더 (권장)")
    ap.add_argument("--n-inputs", type=int, default=16, help="클립에서 만들 입력 개수")
    ap.add_argument("--duration", type=float, default=60.0, help="본 측정 최소 시간(초)")
    ap.add_argument("--min-runs", type=int, default=1000, help="본 측정 최소 실행 횟수")
    ap.add_argument("--warmup", type=int, default=50)
    ap.add_argument("--trim-s", type=float, default=2.0, help="전력 평균에서 구간 앞뒤로 뺄 시간(초)")
    ap.add_argument("--tag", default="run")
    ap.add_argument("--round", type=int, default=1)
    ap.add_argument("--order", type=int, default=1, help="이 라운드 안에서 몇 번째로 측정했는지")
    ap.add_argument("--tegra-log", default=None)
    ap.add_argument("--idle-log", nargs="*", default=[])
    ap.add_argument("--out", default="summary.csv")
    ap.add_argument("--raw", default=None, help="모든 실행의 지연 시간(ms)을 저장할 CSV")
    a = ap.parse_args()

    model_file = None
    if a.backend == "pytorch":
        run, prec = make_pytorch()
    elif a.backend == "onnx":
        run, prec = make_onnx(a.onnx); model_file = a.onnx
    elif a.backend == "onnx_fp16":
        run, prec = make_onnx(a.onnx_fp16, "FP16"); model_file = a.onnx_fp16
    elif a.backend == "onnx_cpu":
        run, prec = make_onnx(a.onnx, "FP32", cpu_only=True); model_file = a.onnx
    elif a.backend == "onnx_int8":
        run, prec = make_onnx(a.onnx_int8, "INT8"); model_file = a.onnx_int8
    elif a.backend == "onnx_int8_cpu":
        run, prec = make_onnx(a.onnx_int8, "INT8", cpu_only=True); model_file = a.onnx_int8
    elif a.backend == "trt":
        run, prec = make_trt(a.engine, a.trt_label); model_file = a.engine
    else:
        run, prec = make_fake()

    if a.clips_dir:
        xs = load_inputs(a.clips_dir, a.n_inputs)
        input_kind = "real"
    else:
        xs = [np.random.default_rng(0).random(SHAPE, dtype=np.float32)]
        input_kind = "random"
        print("주의: 랜덤 입력입니다(예비 측정). 본 측정은 --clips-dir 로 실제 클립을 쓰세요.")
    n_in = len(xs)

    print(f"워밍업 {a.warmup}회...")
    for i in range(a.warmup):
        run(xs[i % n_in])

    tj_start = read_tj()
    print(f"본 측정: {a.duration:.0f}초 이상 AND {a.min_runs}회 이상 (시작 Tj {tj_start:.1f}°C)")
    lat = []
    t_start = dt.datetime.now()
    t0 = time.perf_counter()
    i = 0
    while time.perf_counter() - t0 < a.duration or len(lat) < a.min_runs:
        s = time.perf_counter()
        run(xs[i % n_in])
        lat.append((time.perf_counter() - s) * 1000.0)
        i += 1
    t_end = dt.datetime.now()
    wall = time.perf_counter() - t0
    tj_end = read_tj()

    lat = np.array(lat)
    third = max(len(lat) // 3, 1)
    drift = 100 * (lat[-third:].mean() - lat[:third].mean()) / lat[:third].mean()
    row = {k: float("nan") for k in FIELDS}
    row.update({
        "tag": a.tag, "round": a.round, "order": a.order, "backend": a.backend, "precision": prec,
        "model_file": Path(model_file).name if model_file else ("pytorch-pretrained" if a.backend == "pytorch" else a.backend),
        "model_sha256": file_sha256(model_file) if model_file and Path(model_file).exists() else "",
        "input_kind": input_kind, "n_inputs": n_in, "timing_scope": TIMING_SCOPE,
        "warmup": a.warmup, "runs": len(lat), "duration_s": round(wall, 1),
        "mean_ms": lat.mean(), "std_ms": lat.std(),
        "p50_ms": np.percentile(lat, 50), "p90_ms": np.percentile(lat, 90),
        "p95_ms": np.percentile(lat, 95), "p99_ms": np.percentile(lat, 99),
        "min_ms": lat.min(), "max_ms": lat.max(),
        "cov_pct": 100 * lat.std() / lat.mean(), "drift_pct": drift,
        "clips_per_s": len(lat) / wall, "tj_start_c": tj_start, "tj_end_c": tj_end,
    })

    if a.tegra_log and Path(a.tegra_log).exists():
        w0 = t_start + dt.timedelta(seconds=a.trim_s)
        w1 = t_end - dt.timedelta(seconds=a.trim_s)
        if w1 <= w0:
            print("주의: 측정 구간이 너무 짧아 전력 구간 자르기를 건너뜁니다.")
            w0, w1 = t_start, t_end
        tg = parse_tegrastats(a.tegra_log, w0, w1)
        for k in ("power_avg_w", "power_std_w", "power_max_w", "tj_max_c", "gpu_load_avg", "cpu_load_avg"):
            row[k] = tg[k]
        row["tegra_samples"] = tg["samples"]
        # 추론 1회당 에너지 (W x ms = mJ). gross 는 대기 전력이 섞인 값, net 은 대기 전력을 뺀 값.
        row["energy_mj_gross"] = tg["power_avg_w"] * row["mean_ms"]
        idles = [parse_tegrastats(p)["power_avg_w"] for p in a.idle_log if Path(p).exists()]
        if idles:
            row["idle_power_w"] = float(np.mean(idles))
            row["idle_power_spread_w"] = float(np.max(idles) - np.min(idles))
            row["energy_mj_net"] = (tg["power_avg_w"] - row["idle_power_w"]) * row["mean_ms"]

    if a.raw:
        Path(a.raw).write_text("latency_ms\n" + "\n".join(f"{v:.4f}" for v in lat))

    out = Path(a.out)
    new = not out.exists()
    with out.open("a", newline="") as f:
        w = csv.DictWriter(f, fieldnames=FIELDS)
        if new:
            w.writeheader()
        w.writerow({k: (round(v, 3) if isinstance(v, float) else v) for k, v in row.items()})

    print("\n=== 요약 ===")
    for k in FIELDS:
        if k == "timing_scope":
            continue
        v = row[k]
        print(f"{k:>20}: {round(v, 3) if isinstance(v, float) else v}")
    n_t = row["tegra_samples"]
    if a.tegra_log and (n_t != n_t or n_t < 5):
        print("주의: tegrastats 샘플이 너무 적습니다. 로그 시각/경로를 확인하세요.")
    if abs(drift) > 5:
        print(f"주의: 측정 중 지연이 {drift:+.1f}% 변했습니다(열 영향 가능). lat_*.csv 의 시간 흐름을 확인하세요.")


if __name__ == "__main__":
    main()
