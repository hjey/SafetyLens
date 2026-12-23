"""내 클립으로 백엔드(PyTorch / ONNX / TensorRT)의 예측을 비교하고, θ와 N을 정하는 데 쓰는 표를 만든다.

폴더 구조 가정:   clips/fire_001.mp4  fire_002.mp4 ... wave_001.mp4 ... clap_001.mp4
  - 파일 이름 앞부분이 동작(fire / wave / clap), 번호가 홀수면 보정용(cal), 짝수면 평가용(eval)

사용 예 (trt_check.py, kinetics_600_labels.txt가 같은 폴더에 있어야 함):
  python3 eval_clips.py --clips clips --out eval_run1
  python3 eval_clips.py --clips clips --out eval_run1 --windows      # θ, N 표까지
  # INT8 비교 (quantize_int8.py 로 만든 모델):
  python3 eval_clips.py --clips clips --out eval_int8 --backends onnx,onnx_int8,onnx_int8_cpu \\
      --onnx-int8 movinet_a0_int8.onnx

결과 (eval_run1/ 폴더):
  clips.csv     클립 x 백엔드 한 줄씩: 1위 클래스, 확률, 'lighting fire' 확률/순위, 상위 5개
  windows_<백엔드>.csv  (--windows) 클립을 겹치는 구간으로 나눈 구간별 확률 (windows.csv = 첫 백엔드)
  sweep_<백엔드>.csv    (--windows) θ, N 조합별 감지율 / 오탐률 (cal, eval 나눠서. θ 는 0.005 부터)
  agreement.csv 기준 백엔드 대비 top-1 일치율, 로짓 차이 (백엔드가 둘 이상일 때)
"""
import argparse
import csv
import re
from pathlib import Path

import cv2
import numpy as np

TARGET_NAME = "lighting fire"          # 감시 대상 클래스 이름 (라벨 파일에서 찾음)
SIZE, N_FRAMES = 172, 8


# ---------- 파일 이름 -> 동작, 분할 ----------
def parse_name(path):
    m = re.match(r"([a-zA-Z]+)_(\d+)", Path(path).stem)
    if not m:
        return None, None
    num = int(m.group(2))
    if num >= 200:      # 12/16: 200번대 = 최종 평가 세트 (보정·튜닝에 쓰지 않음)
        return m.group(1).lower(), "eval"
    if num >= 100:      # 12/16: 100번대 = 탐색/튜닝 세트 (θ·N 선택, INT8 보정에 씀)
        return m.group(1).lower(), "cal"
    return m.group(1).lower(), ("cal" if num % 2 == 1 else "eval")  # 홀수 보정, 짝수 평가


# ---------- 영상 읽기 ----------
def read_all_frames(path):
    """모든 프레임을 172x172 RGB uint8로 읽는다. (프레임 수, fps) 함께 반환"""
    cap = cv2.VideoCapture(str(path))
    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    frames = []
    while True:
        ok, fr = cap.read()
        if not ok:
            break
        frames.append(cv2.cvtColor(cv2.resize(fr, (SIZE, SIZE)), cv2.COLOR_BGR2RGB))
    cap.release()
    if not frames:
        raise RuntimeError(f"영상을 읽지 못했습니다: {path}")
    return np.stack(frames), fps


def to_input(frames_uint8):
    """(8,H,W,3) uint8 -> (1,3,8,H,W) float32, 0~1 (trt_check.py와 같은 전처리)"""
    x = frames_uint8.astype(np.float32) / 255.0
    return x.transpose(3, 0, 1, 2)[None]


def whole_clip_input(frames, n=N_FRAMES):
    idx = np.linspace(0, len(frames) - 1, n).astype(int)
    return to_input(frames[idx])


def windows_of(frames, fps, span_s, stride_s, n=N_FRAMES):
    """span_s 초 길이의 구간을 stride_s 초씩 밀면서, 구간마다 n프레임을 균등하게 뽑는다."""
    span, stride = max(int(span_s * fps), n), max(int(stride_s * fps), 1)
    out, start = [], 0
    while start + span <= len(frames):
        idx = start + np.linspace(0, span - 1, n).astype(int)
        out.append((start / fps, to_input(frames[idx])))
        start += stride
    if not out:                                  # 클립이 span보다 짧으면 전체를 한 구간으로
        out.append((0.0, whole_clip_input(frames)))
    return out


# ---------- 백엔드 ----------
ONNX_VARIANTS = {            # 이름 -> (모델 종류, 실행기 순서)
    "onnx":          ("fp32", ["CUDAExecutionProvider", "CPUExecutionProvider"]),
    "onnx_cpu":      ("fp32", ["CPUExecutionProvider"]),
    "onnx_fp16":     ("fp16", ["CUDAExecutionProvider", "CPUExecutionProvider"]),   # 12/8 추가
    "onnx_int8":     ("int8", ["CUDAExecutionProvider", "CPUExecutionProvider"]),
    "onnx_int8_cpu": ("int8", ["CPUExecutionProvider"]),
}


def make_backends(names, onnx_path, engine_path, int8_path=None, fp16_path=None, engine32_path=None, engine_int8_path=None):
    be = {}
    for name in names:
        if name == "pytorch":
            import torch
            from movinets import MoViNet
            from movinets.config import _C
            m = MoViNet(_C.MODEL.MoViNetA0, causal=False, pretrained=True).cuda().eval()

            def run(x, m=m):
                with torch.no_grad():
                    return m(torch.from_numpy(x).cuda()).float().cpu().numpy()[0]
            be[name] = run
        elif name in ONNX_VARIANTS:
            import onnxruntime as ort
            kind, providers = ONNX_VARIANTS[name]
            path = {"fp32": onnx_path, "fp16": fp16_path, "int8": int8_path}[kind]
            if path is None:
                raise ValueError(f"{name}: 해당 모델 경로(--onnx-fp16 또는 --onnx-int8)를 주세요")
            s = ort.InferenceSession(path, providers=providers)
            print(f"[{name}] {path}  실행기: {s.get_providers()}")
            inp = s.get_inputs()[0].name
            be[name] = lambda x, s=s, inp=inp: s.run(None, {inp: x})[0][0]
        elif name == "trt":
            from trt_check import TrtRunner
            r = TrtRunner(engine_path)
            be[name] = lambda x, r=r: r.run(x)[0]
        elif name == "trt32":          # 12/8 추가: FP32 엔진 (--engine32)
            from trt_check import TrtRunner
            if engine32_path is None:
                raise ValueError("trt32: --engine32 로 FP32 엔진 경로를 주세요")
            r = TrtRunner(engine32_path)
            be[name] = lambda x, r=r: r.run(x)[0]
        elif name == "trt_int8":       # 12/14 추가: INT8(QDQ) TensorRT 엔진 (--engine-int8)
            from trt_check import TrtRunner
            if engine_int8_path is None:
                raise ValueError("trt_int8: --engine-int8 로 INT8 엔진 경로를 주세요")
            r = TrtRunner(engine_int8_path)
            be[name] = lambda x, r=r: r.run(x)[0]
        else:
            raise ValueError(f"알 수 없는 백엔드: {name}")
    return be


def softmax(z):
    e = np.exp(z - z.max())
    return e / e.sum()


# ---------- 감지 규칙 (θ, N) ----------
def detect(probs, theta, n):
    """확률 열에서 θ 이상이 연속 n번 이어지는 곳이 있으면 True"""
    run = 0
    for p in probs:
        run = run + 1 if p >= theta else 0
        if run >= n:
            return True
    return False


def sweep_table(window_probs, thetas, ns):
    """window_probs: {(클립, 동작, 분할): [확률...]} -> 행: (분할, θ, N, 감지율(fire), 오탐률(그 외))"""
    rows = []
    for split in ("cal", "eval"):
        pos = [p for (c, k, s), p in window_probs.items() if s == split and k == "fire"]
        neg = [p for (c, k, s), p in window_probs.items() if s == split and k != "fire"]
        for th in thetas:
            for n in ns:
                tp = sum(detect(p, th, n) for p in pos)
                fp = sum(detect(p, th, n) for p in neg)
                rows.append((split, th, n, tp, len(pos), fp, len(neg)))
    return rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--clips", default="clips")
    ap.add_argument("--out", default="eval_run1")
    ap.add_argument("--backends", default="pytorch,onnx,trt")
    ap.add_argument("--onnx", default="movinet_a0_folded.onnx")
    ap.add_argument("--onnx-int8", default=None, help="양자화한 INT8 ONNX 경로 (onnx_int8 백엔드용)")
    ap.add_argument("--ref", default=None, help="일치율의 기준 백엔드 (기본: onnx가 있으면 onnx, 아니면 첫 번째)")
    ap.add_argument("--onnx-fp16", default=None, help="FP16 ONNX 경로 (onnx_fp16 백엔드용, convert_fp16.py 로 만듦)")
    ap.add_argument("--engine", default="movinet_a0_fp16.engine")
    ap.add_argument("--engine32", default=None, help="FP32 TensorRT 엔진 경로 (trt32 백엔드용)")
    ap.add_argument("--engine-int8", default=None, help="INT8 TensorRT 엔진 경로 (trt_int8 백엔드용)")
    ap.add_argument("--labels", default="kinetics_600_labels.txt")
    ap.add_argument("--windows", action="store_true", help="구간별 확률과 θ, N 표도 만든다")
    ap.add_argument("--span", type=float, default=2.0, help="구간 길이(초)")
    ap.add_argument("--stride", type=float, default=0.5, help="구간을 미는 간격(초)")
    ap.add_argument("--win-backend", default="trt", help="구간 평가에 쓸 백엔드. 쉼표로 여러 개 가능 (예: onnx,trt,trt_int8)")
    a = ap.parse_args()

    labels = [l.strip() for l in Path(a.labels).read_text().splitlines() if l.strip()]
    target = next(i for i, l in enumerate(labels) if l.lower() == TARGET_NAME)
    out = Path(a.out); out.mkdir(exist_ok=True)
    names = a.backends.split(",")
    be = make_backends(names, a.onnx, a.engine, a.onnx_int8, a.onnx_fp16, a.engine32, a.engine_int8)

    clips = sorted(p for p in Path(a.clips).iterdir() if p.suffix.lower() in {".mp4", ".mov", ".avi", ".mkv"})
    rows, per_clip, logits = [], {}, {}
    for path in clips:
        kind, split = parse_name(path)
        if kind is None:
            print(f"건너뜀 (이름 규칙 아님): {path.name}"); continue
        frames, fps = read_all_frames(path)
        x = whole_clip_input(frames)
        for b in names:
            z = np.asarray(be[b](x), dtype=np.float64)
            logits.setdefault(b, {})[path.name] = z
            probs = softmax(z)
            top5 = np.argsort(-probs)[:5]
            rank = int(np.sum(probs > probs[target])) + 1
            rows.append([path.name, kind, split, b, labels[top5[0]], f"{probs[top5[0]]:.3f}",
                         f"{probs[target]:.3f}", rank, " | ".join(labels[i] for i in top5)])
            per_clip.setdefault(path.name, {})[b] = (labels[top5[0]], probs[target])
        print(f"{path.name:18s} " + "  ".join(f"{b}:{per_clip[path.name][b][0]}({per_clip[path.name][b][1]:.2f})" for b in names))

    with open(out / "clips.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["clip", "class", "split", "backend", "top1", "top1_prob", "p_lighting_fire", "rank_lighting_fire", "top5"])
        w.writerows(rows)

    same = sum(len({v[0] for v in d.values()}) == 1 for d in per_clip.values())
    print(f"\n백엔드끼리 1위 클래스가 같은 클립: {same} / {len(per_clip)}")

    ref = a.ref or ("onnx" if "onnx" in names else names[0])
    if ref in logits and len(names) > 1:
        agg = []
        for b in names:
            if b == ref:
                continue
            clips_b = [c for c in logits[b] if c in logits[ref]]
            if not clips_b:
                continue
            match = sum(int(np.argmax(logits[b][c]) == np.argmax(logits[ref][c])) for c in clips_b)
            diffs = [np.abs(logits[b][c] - logits[ref][c]) for c in clips_b]
            dp = [abs(softmax(logits[b][c])[target] - softmax(logits[ref][c])[target]) for c in clips_b]
            agg.append([b, ref, len(clips_b), match, f"{match/len(clips_b):.3f}",
                        f"{np.mean([d.mean() for d in diffs]):.4f}", f"{np.max([d.max() for d in diffs]):.4f}",
                        f"{np.mean(dp):.4f}", f"{np.max(dp):.4f}"])
        with open(out / "agreement.csv", "w", newline="", encoding="utf-8") as f:
            w = csv.writer(f)
            w.writerow(["backend", "ref", "clips", "top1_match", "top1_match_rate", "mean_abs_logit_diff",
                        "max_abs_logit_diff", "mean_abs_p_fire_diff", "max_abs_p_fire_diff"])
            w.writerows(agg)
        print(f"\n기준({ref}) 대비 일치 (agreement.csv):")
        for r in agg:
            print(f"  {r[0]:14s} top-1 일치 {r[3]}/{r[2]}  로짓 최대차 {r[6]}  p(fire) 최대차 {r[8]}")

    if a.windows:
        # --win-backend 는 쉼표로 여러 개 가능 (예: onnx,trt,trt_int8). 각 백엔드는 --backends 에도 들어 있어야 한다.
        # 파일: windows_<백엔드>.csv, sweep_<백엔드>.csv (첫 번째 백엔드는 windows.csv, sweep.csv 로도 저장 = 기존과 호환)
        wbs = a.win_backend.split(",")
        clip_list = []
        for path in clips:
            kind, split = parse_name(path)
            if kind is None:
                continue
            clip_list.append((path, kind, split))
        thetas = [0.005, 0.01, 0.02, 0.03, 0.05, 0.07] + [round(t, 2) for t in np.arange(0.1, 0.95, 0.1)]
        for wi, wb in enumerate(wbs):
            if wb not in be:
                raise SystemExit(f"--win-backend {wb} 가 --backends 에 없습니다")
            run = be[wb]
            wp, wrows = {}, []
            for path, kind, split in clip_list:
                frames, fps = read_all_frames(path)
                ps = []
                for t, x in windows_of(frames, fps, a.span, a.stride):
                    p = float(softmax(np.asarray(run(x), dtype=np.float64))[target]); ps.append(p)
                    wrows.append([path.name, kind, split, f"{t:.2f}", f"{p:.3f}"])
                wp[(path.name, kind, split)] = ps
            sw = sweep_table(wp, thetas, [1, 2, 3, 4, 5])
            names_out = [(f"windows_{wb}.csv", f"sweep_{wb}.csv")] + ([("windows.csv", "sweep.csv")] if wi == 0 else [])
            for wname, sname in names_out:
                with open(out / wname, "w", newline="", encoding="utf-8") as f:
                    w = csv.writer(f); w.writerow(["clip", "class", "split", "t_start_s", "p_lighting_fire"]); w.writerows(wrows)
                with open(out / sname, "w", newline="", encoding="utf-8") as f:
                    w = csv.writer(f); w.writerow(["split", "theta", "N", "fire_detected", "fire_clips", "other_detected", "other_clips"]); w.writerows(sw)
            print(f"구간 평가 백엔드={wb}, 구간 {a.span}s, 간격 {a.stride}s -> {out}/windows_{wb}.csv, sweep_{wb}.csv")
        print("θ, N 은 final_report.py select 로 보정(cal)에서 한 번만 고르고, 같은 값으로 final_report.py report 를 돌리세요.")


if __name__ == "__main__":
    main()
