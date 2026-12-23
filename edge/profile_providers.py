"""ONNX 모델의 노드가 어느 실행기(GPU/CPU)에서 돌았는지, 얼마나 걸렸는지 본다.

INT8 모델이 FP32보다 느릴 때 '왜'를 설명하는 근거를 만드는 용도:
  - 어떤 연산자가 CUDA 실행기에서 돌고 어떤 것이 CPU로 빠졌는지 (노드 개수, 시간)
  - GPU와 CPU 사이 복사 노드(MemcpyFromHost / MemcpyToHost)가 얼마나 생겼는지

사용 예 (INT8 vs FP32 비교):
  python3 profile_providers.py --model movinet_a0_folded.onnx --out prof_fp32
  python3 profile_providers.py --model movinet_a0_int8.onnx   --out prof_int8
  python3 profile_providers.py --model movinet_a0_int8.onnx   --cpu-only --out prof_int8_cpu

결과: <out>_by_provider.csv (실행기별 노드 수, 1회당 시간), <out>_by_op.csv (연산자별), 화면에 요약.
주의: 프로파일링을 켜면 약간 느려지므로 여기서 나온 시간은 비율을 보는 용도이고, 지연 측정은 benchmark_latency.py 로 한다.
"""
import argparse
import csv
import json
import os
from collections import defaultdict
from pathlib import Path

import numpy as np


def make_input(sess, shape_arg=None):
    meta = sess.get_inputs()[0]
    if shape_arg:
        shape = [int(v) for v in shape_arg.split(",")]
    else:
        shape = [d if isinstance(d, int) and d > 0 else 1 for d in meta.shape]
    dtype = np.float32 if "float" in meta.type and "16" not in meta.type else (
        np.float16 if "float16" in meta.type else np.int64)
    return meta.name, np.random.default_rng(0).random(shape).astype(dtype)


def summarize(profile_json, runs):
    """프로파일 JSON(이벤트 목록)에서 노드 실행 기록만 모아 실행기별/연산자별로 합친다."""
    events = json.loads(Path(profile_json).read_text())
    nodes = {}                               # 노드 이름 -> (연산자, 실행기, 총 시간 us)
    for e in events:
        if e.get("cat") != "Node" or not str(e.get("name", "")).endswith("_kernel_time"):
            continue
        a = e.get("args", {})
        name = e["name"][: -len("_kernel_time")]
        op, prov = a.get("op_name", "?"), a.get("provider", "?")
        t = nodes.get(name, (op, prov, 0.0))[2] + float(e.get("dur", 0))
        nodes[name] = (op, prov, t)
    by_prov, by_op = defaultdict(lambda: [0, 0.0]), defaultdict(lambda: [0, 0.0])
    for op, prov, t in nodes.values():
        by_prov[prov][0] += 1
        by_prov[prov][1] += t / runs / 1000.0          # 1회당 ms
        by_op[(prov, op)][0] += 1
        by_op[(prov, op)][1] += t / runs / 1000.0
    return by_prov, by_op, nodes


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--runs", type=int, default=20, help="프로파일링할 추론 횟수")
    ap.add_argument("--warmup", type=int, default=3)
    ap.add_argument("--cpu-only", action="store_true")
    ap.add_argument("--shape", default=None, help="입력 shape (쉼표). 기본은 모델에 적힌 값")
    ap.add_argument("--out", default="prof")
    a = ap.parse_args()

    import onnxruntime as ort
    providers = ["CPUExecutionProvider"] if a.cpu_only else ["CUDAExecutionProvider", "CPUExecutionProvider"]
    so = ort.SessionOptions()
    so.enable_profiling = True
    so.profile_file_prefix = a.out + "_ort"
    sess = ort.InferenceSession(a.model, so, providers=providers)
    print("사용 가능한 실행기 순서:", sess.get_providers())
    name, x = make_input(sess, a.shape)
    for _ in range(a.warmup):
        sess.run(None, {name: x})
    # 워밍업 구간을 빼려고 프로파일을 한 번 끊고 새로 시작할 수는 없으므로 워밍업도 같이 센다
    for _ in range(a.runs):
        sess.run(None, {name: x})
    path = sess.end_profiling()
    total_runs = a.warmup + a.runs
    by_prov, by_op, nodes = summarize(path, total_runs)

    memcpy = sum(1 for op, _p, _t in nodes.values() if op.startswith("Memcpy"))
    print(f"\n프로파일 파일: {path}  (노드 {len(nodes)}개, 추론 {total_runs}회 평균)")
    print("\n[실행기별]")
    for prov, (n, ms) in sorted(by_prov.items(), key=lambda kv: -kv[1][1]):
        print(f"  {prov:24s} 노드 {n:4d}개   {ms:8.3f} ms/회")
    print(f"  GPU<->CPU 복사 노드(Memcpy*): {memcpy}개")

    print("\n[연산자별 상위]")
    for (prov, op), (n, ms) in sorted(by_op.items(), key=lambda kv: -kv[1][1])[:12]:
        print(f"  {prov[:4]} {op:22s} {n:4d}개  {ms:8.3f} ms/회")

    with open(a.out + "_by_provider.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["provider", "nodes", "ms_per_run"])
        for prov, (n, ms) in by_prov.items():
            w.writerow([prov, n, f"{ms:.4f}"])
        w.writerow(["(memcpy nodes)", memcpy, ""])
    with open(a.out + "_by_op.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["provider", "op", "nodes", "ms_per_run"])
        for (prov, op), (n, ms) in sorted(by_op.items(), key=lambda kv: -kv[1][1]):
            w.writerow([prov, op, n, f"{ms:.4f}"])
    print(f"\n저장: {a.out}_by_provider.csv, {a.out}_by_op.csv")
    if not a.cpu_only and "CUDAExecutionProvider" not in sess.get_providers():
        print("주의: CUDA 실행기를 쓸 수 없는 환경이라 전부 CPU로 돌았습니다.")


if __name__ == "__main__":
    main()
