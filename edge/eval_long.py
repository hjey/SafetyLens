"""긴 영상(불이 없는 일상 영상)으로 '시간당 오경보 횟수'를 잰다. 영상을 조금씩 읽어서 처리하므로 몇십 분 영상도 메모리를 거의 안 쓴다.

사용법 (eval_clips.py, trt_check.py, kinetics_600_labels.txt 가 같은 폴더에 있어야 함):
    python3 eval_long.py --dir long --out eval_long_fp32 --backend onnx
    python3 eval_long.py --dir long --out eval_long_int8 --backend trt_int8 --engine-int8 movinet_a0_int8.engine
    (백엔드: onnx / onnx_fp16 / trt / trt32 / trt_int8 / onnx_int8. 기본 구간 2.0초, 간격 0.5초, 쿨다운 30초 = 클립 평가와 같음)

하는 일:
    1) --dir 폴더의 영상마다, span초 구간을 stride초씩 밀면서 구간마다 8프레임을 균등하게 뽑아 'lighting fire' 확률을 구한다.
       (eval_clips.py --windows 와 같은 방식: 프레임을 172x172 로 줄이고 0~1 범위, 처음부터 순서대로 읽음)
    2) θ(확률 기준)와 N(연속 구간 수)의 조합마다 경보가 몇 번 울렸는지 센다.
       경보는 'θ 이상이 연속 N구간' 이 되는 순간이고, 한 번 울린 뒤에는 cooldown초 동안 다시 세지 않는다. (파일마다 따로 계산)
    3) 시간당 경보 횟수 = 경보 수 / 영상 총 길이(시간).
       경보가 0번이면 '세 번의 법칙'(95% 신뢰 상한 ≈ 3 / 관측 시간)을 같이 적는다. 경보 0은 '없다'가 아니라 '관측 시간 안에서 못 봤다'는 뜻이다.
       (이 상한은 경보가 시간에 독립적으로 흩어진다고 가정한 대략의 값이다. 구간들끼리는 서로 비슷해서 독립이 아니다.)
결과 (out 폴더):
    windows_long.csv   영상, 구간 시작 시각(초), 확률 (θ, N을 바꿔 다시 계산할 때 쓴다)
    alarms.csv         θ, N 조합별 경보 수, 총 시간(시간), 시간당 경보, 0일 때의 상한
주의:
    - 영상 길이는 (프레임 수 / fps) 로 계산한다. 화면 녹화처럼 프레임 간격이 일정하지 않은 영상은 실제 시간과 다를 수 있다.
    - θ, N은 불 클립(보정용)과 이 긴 영상을 함께 보고 정하게 되므로, 평가용 클립은 건드리지 말 것.
"""
import argparse
import collections
import csv
from pathlib import Path

import cv2
import numpy as np

import eval_clips as E


def stream_windows(path, span_s, stride_s, info, n=E.N_FRAMES):
    """영상을 순서대로 읽으며 (구간 시작 시각, 모델 입력) 을 하나씩 내놓는다. 끝나면 info 에 프레임 수와 fps 를 적는다.
    eval_clips.windows_of 와 같은 구간: 시작 프레임 k*stride, 길이 span, 구간 안에서 n프레임을 균등하게 뽑음."""
    cap = cv2.VideoCapture(str(path))
    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    span = max(int(span_s * fps), n)
    stride = max(int(stride_s * fps), 1)
    sel = np.linspace(0, span - 1, n).astype(int)
    buf = collections.deque(maxlen=span)
    nread = 0
    while True:
        ok, fr = cap.read()
        if not ok:
            break
        buf.append(cv2.cvtColor(cv2.resize(fr, (E.SIZE, E.SIZE)), cv2.COLOR_BGR2RGB))
        nread += 1
        if nread >= span and (nread - span) % stride == 0:
            x = np.stack([buf[i] for i in sel])
            yield (nread - span) / fps, E.to_input(x)
    cap.release()
    info["frames"], info["fps"] = nread, fps


def count_alarms(times, probs, theta, n, cooldown, span_s):
    """θ 이상이 연속 n구간이면 경보. 경보 뒤 cooldown초는 다시 세지 않음. 경보 시각은 마지막 구간의 끝."""
    run, last, alarms = 0, -1e18, []
    for t, p in zip(times, probs):
        run = run + 1 if p >= theta else 0
        if run >= n and (t + span_s) - last >= cooldown:
            alarms.append(t + span_s)
            last = t + span_s
    return alarms


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dir", default="long")
    ap.add_argument("--out", default="eval_long")
    ap.add_argument("--backend", default="onnx")
    ap.add_argument("--onnx", default="movinet_a0_folded.onnx")
    ap.add_argument("--onnx-fp16", default=None)
    ap.add_argument("--engine", default="movinet_a0_fp16.engine")
    ap.add_argument("--engine32", default=None, help="FP32 TensorRT 엔진 (trt32)")
    ap.add_argument("--engine-int8", default=None, help="INT8 TensorRT 엔진 (trt_int8)")
    ap.add_argument("--onnx-int8", default=None, help="INT8 ONNX (onnx_int8)")
    ap.add_argument("--labels", default="kinetics_600_labels.txt")
    ap.add_argument("--span", type=float, default=2.0)
    ap.add_argument("--stride", type=float, default=0.5)
    ap.add_argument("--cooldown", type=float, default=30.0)
    ap.add_argument("--max-n", type=int, default=8)
    a = ap.parse_args()

    labels = [l.strip() for l in Path(a.labels).read_text().splitlines() if l.strip()]
    target = next(i for i, l in enumerate(labels) if l.lower() == E.TARGET_NAME)
    run = E.make_backends([a.backend], a.onnx, a.engine, a.onnx_int8, a.onnx_fp16, a.engine32, a.engine_int8)[a.backend]

    files = sorted(p for p in Path(a.dir).iterdir() if p.suffix.lower() in {".mp4", ".mov", ".avi", ".mkv"})
    if not files:
        raise SystemExit(f"{a.dir} 폴더에 영상이 없습니다.")
    out = Path(a.out)
    out.mkdir(exist_ok=True)

    per_file = {}        # 파일 -> (시각 리스트, 확률 리스트, 길이(초))
    rows = []
    for path in files:
        info, ts, ps = {}, [], []
        for t, x in stream_windows(path, a.span, a.stride, info):
            p = float(E.softmax(np.asarray(run(x), dtype=np.float64))[target])
            ts.append(t)
            ps.append(p)
            rows.append([path.name, f"{t:.2f}", f"{p:.4f}"])
            if len(ts) % 1000 == 0:
                print(f"  {path.name}: {len(ts)}구간 처리 (영상 {t:.0f}초 지점)")
        dur = info["frames"] / info["fps"]
        per_file[path.name] = (ts, ps, dur)
        arr = np.array(ps) if ps else np.array([0.0])
        print(f"{path.name}: {dur:.0f}초, {len(ps)}구간, 최대 확률 {arr.max():.3f}, 99.9% 지점 {np.quantile(arr, 0.999):.3f}")

    with open(out / "windows_long.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f, lineterminator="\n")
        w.writerow(["clip", "t_start_s", "p_lighting_fire"])
        w.writerows(rows)

    total_h = sum(d for _, _, d in per_file.values()) / 3600.0
    thetas = [0.005, 0.01, 0.02, 0.03, 0.05, 0.07] + [round(t, 2) for t in np.arange(0.1, 0.95, 0.1)]
    table = []
    for th in thetas:
        for n in range(1, a.max_n + 1):
            k = sum(len(count_alarms(ts, ps, th, n, a.cooldown, a.span)) for ts, ps, _ in per_file.values())
            rate = k / total_h
            upper = f"{3.0 / total_h:.1f}" if k == 0 else ""
            table.append([th, n, k, f"{total_h:.4f}", f"{rate:.2f}", upper])
    with open(out / "alarms.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f, lineterminator="\n")
        w.writerow(["theta", "N", "alarms", "total_hours", "alarms_per_hour", "upper95_per_hour_if_zero"])
        w.writerows(table)

    print(f"\n총 관측 {total_h * 60:.1f}분, 구간 {a.span}s / 간격 {a.stride}s / 쿨다운 {a.cooldown}s -> {out}/alarms.csv")
    print("θ     N  경보  시간당   (0이면 95% 상한)")
    for r in table:
        if r[1] in (1, 2, 3, 4):
            print(f"{r[0]:<5g} {r[1]:2d}  {r[2]:4d}  {r[4]:>6s}  {r[5]}")


if __name__ == "__main__":
    main()
