"""θ·N 을 보정(cal)에서 한 번만 고르고, 같은 값으로 FP32/FP16/INT8 을 최종 평가(eval)에서 비교한다.

입력은 eval_clips.py --windows 가 만든 windows_<백엔드>.csv, eval_long.py 가 만든 windows_long.csv.
이 스크립트는 모델을 돌리지 않는다(csv만 읽음). 그래서 맥에서도 돌아간다. 필요한 것: numpy, scipy.

1) θ·N 고르기 (FP32 결과만 사용, cal 클립 + 긴 음성 영상)
   python3 final_report.py select --windows eval_final/windows_onnx.csv --long eval_long_fp32/windows_long.csv
   규칙(촬영 전에 정해 둠):
     - 후보 = θ 격자 x N=1~3 중 '보정용 음성(idle cal + 긴 영상 전체)에서 경보가 0번'인 조합
     - 그중 보정용 불 클립 재현율이 가장 높은 것
     - 동점이면 θ가 큰 것, 그래도 같으면 N이 큰 것
   --long 은 여러 개 줄 수 있다 (--long a.csv --long b.csv).

2) 고정한 θ·N 으로 엔진 비교
   python3 final_report.py report --theta 0.05 --n 1 \
       --windows onnx=eval_final/windows_onnx.csv trt=eval_final/windows_trt.csv trt_int8=eval_final/windows_trt_int8.csv \
       --long onnx=eval_long_fp32/windows_long.csv trt=eval_long_fp16/windows_long.csv trt_int8=eval_long_int8/windows_long.csv
   - 클립 단위 감지(구간 중 하나라도 θ 이상이 N번 연속이면 감지), 95% Wilson 신뢰구간
   - 첫 번째 백엔드를 기준으로 한 짝 비교(서로 다르게 판정한 클립 수, 정확 McNemar p)
   - 구간 단위 p 차이(기준 대비 평균/최대)
   - 긴 영상: 경보 수, 총 시간, 경보 0이면 95% 상한 ≈ 3/시간
   기본은 eval(200번대) 클립만. --split cal 로 보정용도 볼 수 있다.
   결과는 --out final_report.csv 에도 저장.
"""
import argparse
import csv
import math
import re
from collections import defaultdict
from pathlib import Path

import numpy as np

GRID = [0.005, 0.01, 0.02, 0.03, 0.05, 0.07, 0.1, 0.15, 0.2, 0.3, 0.4, 0.5]
NS = (1, 2, 3)


def split_of(clip):
    m = re.match(r"([a-zA-Z]+)_(\d+)", Path(clip).stem)
    if not m:
        return None
    n = int(m.group(2))
    if n >= 200:
        return "eval"
    if n >= 100:
        return "cal"
    return "cal" if n % 2 == 1 else "pilot"      # 옛 짝수 = pilot_eval (이미 결과를 봄)


def read_windows(path):
    """clip -> (class, [p...]) (시간순)"""
    d = {}
    with open(path, encoding="utf-8") as f:
        for r in csv.DictReader(f):
            kind = r.get("class") or re.match(r"([a-zA-Z]+)_", r["clip"]).group(1).lower()
            d.setdefault(r["clip"], (kind, []))[1].append(float(r["p_lighting_fire"]))
    return d


def read_long(path):
    d = {}
    with open(path, encoding="utf-8") as f:
        for r in csv.DictReader(f):
            d.setdefault(r["clip"], []).append((float(r["t_start_s"]), float(r["p_lighting_fire"])))
    return d


def run_len(ps, th):
    m = c = 0
    for p in ps:
        c = c + 1 if p >= th else 0
        m = max(m, c)
    return m


def detect(ps, th, n):
    return run_len(ps, th) >= n


def alarms_long(tp, th, n, cooldown, span):
    run, last, k = 0, -1e18, 0
    for t, p in tp:
        run = run + 1 if p >= th else 0
        if run >= n and (t + span) - last >= cooldown:
            k += 1
            last = t + span
    return k


def long_hours(long, span, stride):
    """영상 길이 = 마지막 구간 시작 + span (구간이 stride씩 밀렸으므로 약간 짧게 잡힘; 실제 길이는 eval_long 출력 참고)"""
    return sum(tp[-1][0] + span for tp in long.values() if tp) / 3600.0


def wilson(k, n, z=1.96):
    if n == 0:
        return (float("nan"), float("nan"))
    p = k / n
    den = 1 + z * z / n
    c = (p + z * z / (2 * n)) / den
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / den
    return max(0.0, c - h), min(1.0, c + h)


def mcnemar_exact(b, c):
    """서로 다르게 판정한 b(기준만 감지), c(비교만 감지) -> 양측 정확 p"""
    n = b + c
    if n == 0:
        return 1.0
    k = min(b, c)
    p = sum(math.comb(n, i) for i in range(0, k + 1)) / 2 ** n
    return min(1.0, 2 * p)


def parse_kv(items):
    out = []
    for it in items or []:
        if "=" in it:
            k, v = it.split("=", 1)
        else:
            k, v = Path(it).parent.name or it, it
        out.append((k, v))
    return out


def cmd_select(a):
    wins = read_windows(a.windows)
    cal_fire = [ps for c, (k, ps) in wins.items() if k == "fire" and split_of(c) == "cal"]
    cal_idle = [ps for c, (k, ps) in wins.items() if k != "fire" and split_of(c) == "cal"]
    longs = [read_long(p) for p in (a.long or [])]
    hours = sum(long_hours(L, a.span, a.stride) for L in longs)
    print(f"보정 불 {len(cal_fire)}개, 보정 음성 클립 {len(cal_idle)}개, 긴 영상 {hours*60:.1f}분")
    cand = []
    for th in GRID:
        for n in NS:
            rec = sum(detect(ps, th, n) for ps in cal_fire)
            fa_clip = sum(detect(ps, th, n) for ps in cal_idle)
            fa_long = sum(alarms_long(tp, th, n, a.cooldown, a.span) for L in longs for tp in L.values())
            cand.append((th, n, rec, fa_clip, fa_long))
    print("θ      N  재현율      음성클립 오감지  긴영상 경보")
    for th, n, rec, fc, fl in cand:
        print(f"{th:<6g} {n}  {rec:2d}/{len(cal_fire):<2d}      {fc:3d}             {fl:3d}")
    ok = [c for c in cand if c[3] == 0 and c[4] == 0]
    if not ok:
        print("\n오감지 0인 조합이 없습니다. 규칙을 그대로 적용할 수 없으니 상의하세요.")
        return
    best = max(ok, key=lambda c: (c[2], c[0], c[1]))
    print(f"\n규칙으로 고른 값: θ={best[0]:g}, N={best[1]}  (보정 재현율 {best[2]}/{len(cal_fire)}, 오감지 0)")
    print("이 값을 README에 적고, 이후에는 바꾸지 않는다. 최종 평가는 report 로.")


def cmd_report(a):
    W = [(k, read_windows(p)) for k, p in parse_kv(a.windows)]
    L = [(k, read_long(p)) for k, p in parse_kv(a.long)]
    rows = []
    base = W[0][0]
    # --- 클립 단위 ---
    det = {}
    for name, wins in W:
        det[name] = {c: detect(ps, a.theta, a.n) for c, (k, ps) in wins.items() if split_of(c) == a.split}
    kinds = {c: k for c, (k, ps) in W[0][1].items() if split_of(c) == a.split}
    fire = sorted(c for c, k in kinds.items() if k == "fire")
    idle = sorted(c for c, k in kinds.items() if k != "fire")
    print(f"θ={a.theta:g}, N={a.n}, 분할={a.split}: 불 {len(fire)}개, 음성 {len(idle)}개, 기준={base}\n")
    print("엔진           불 감지      95% CI         음성 오감지   95% CI")
    for name, _ in W:
        kf = sum(det[name][c] for c in fire if c in det[name])
        ki = sum(det[name][c] for c in idle if c in det[name])
        lo, hi = wilson(kf, len(fire)); lo2, hi2 = wilson(ki, len(idle))
        print(f"{name:<14s} {kf:2d}/{len(fire):<3d} ({kf/max(len(fire),1):5.1%})  [{lo:5.1%},{hi:5.1%}]   {ki}/{len(idle)}        [{lo2:5.1%},{hi2:5.1%}]")
        rows.append(["clip", name, a.theta, a.n, a.split, kf, len(fire), f"{lo:.3f}", f"{hi:.3f}", ki, len(idle), f"{lo2:.3f}", f"{hi2:.3f}"])
    print(f"\n{base} 와 판정이 다른 클립 (불 클립 기준, 정확 McNemar):")
    for name, _ in W[1:]:
        b = sum(det[base][c] and not det[name][c] for c in fire)
        c_ = sum(det[name][c] and not det[base][c] for c in fire)
        print(f"  {name:<12s} 기준만 감지 {b}, {name}만 감지 {c_}, p={mcnemar_exact(b, c_):.3f}")
        rows.append(["paired", name, a.theta, a.n, a.split, b, c_, f"{mcnemar_exact(b, c_):.3f}"])
    # --- 구간 단위 p 차이 ---
    print("\n구간 단위 p(fire) 차이 (기준 대비, 같은 클립·같은 구간):")
    for name, wins in W[1:]:
        diffs = []
        for c, (k, ps) in W[0][1].items():
            if split_of(c) != a.split or c not in wins:
                continue
            q = wins[c][1]
            m = min(len(ps), len(q))
            diffs += [abs(x - y) for x, y in zip(ps[:m], q[:m])]
        if diffs:
            print(f"  {name:<12s} 평균 {np.mean(diffs):.4f}, 최대 {np.max(diffs):.3f}, 구간 {len(diffs)}개")
            rows.append(["pdiff", name, a.theta, a.n, a.split, f"{np.mean(diffs):.4f}", f"{np.max(diffs):.4f}", len(diffs)])
    # --- 최대 확률 요약 ---
    print("\n불 클립별 최대 p (엔진별):")
    print("clip         " + "  ".join(f"{n:>9s}" for n, _ in W))
    for c in fire:
        print(f"{c:<12s} " + "  ".join(f"{max(w[c][1]):9.3f}" if c in w else f"{'-':>9s}" for _, w in W))
    # --- 긴 영상 ---
    if L:
        print(f"\n긴 음성 영상 (θ={a.theta:g}, N={a.n}, 쿨다운 {a.cooldown:g}s):")
        for name, lg in L:
            h = long_hours(lg, a.span, a.stride)
            k = sum(alarms_long(tp, a.theta, a.n, a.cooldown, a.span) for tp in lg.values())
            ub = f", 95% 상한 ≈ {3/h:.1f}/시간" if k == 0 and h > 0 else ""
            mx = max((p for tp in lg.values() for _, p in tp), default=0)
            print(f"  {name:<12s} 경보 {k}, 관측 {h*60:.1f}분, 시간당 {k/h:.2f}{ub}, 최대 p {mx:.4f}")
            rows.append(["long", name, a.theta, a.n, "-", k, f"{h:.4f}", f"{k/h:.2f}", f"{3/h:.1f}" if k == 0 else ""])
    if a.out:
        with open(a.out, "w", newline="", encoding="utf-8") as f:
            csv.writer(f, lineterminator="\n").writerows(rows)
        print(f"\n저장: {a.out}")


def main():
    ap = argparse.ArgumentParser()
    sp = ap.add_subparsers(dest="cmd", required=True)
    s = sp.add_parser("select")
    s.add_argument("--windows", required=True, help="FP32 windows_onnx.csv")
    s.add_argument("--long", action="append", help="windows_long.csv (여러 번 가능)")
    s.add_argument("--span", type=float, default=2.0)
    s.add_argument("--stride", type=float, default=0.5)
    s.add_argument("--cooldown", type=float, default=30.0)
    r = sp.add_parser("report")
    r.add_argument("--theta", type=float, required=True)
    r.add_argument("--n", type=int, required=True)
    r.add_argument("--windows", nargs="+", required=True, help="이름=경로 ... (첫 번째가 기준)")
    r.add_argument("--long", nargs="*", help="이름=경로 ...")
    r.add_argument("--split", default="eval", choices=["eval", "cal", "pilot"])
    r.add_argument("--span", type=float, default=2.0)
    r.add_argument("--stride", type=float, default=0.5)
    r.add_argument("--cooldown", type=float, default=30.0)
    r.add_argument("--out", default="final_report.csv")
    a = ap.parse_args()
    {"select": cmd_select, "report": cmd_report}[a.cmd](a)


if __name__ == "__main__":
    main()
