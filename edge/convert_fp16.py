"""FP32 ONNX 를 FP16 ONNX 로 바꾸고, 실제 프레임으로 FP32 와 같은 출력을 내는지 확인한다.

사용법:
    python3 convert_fp16.py --onnx movinet_a0_folded.onnx --out movinet_a0_folded_fp16.onnx --clips clips
하는 일:
    1) FP16 변환 (입출력은 FP32로 유지: keep_io_types) -> --out
    2) 클립에서 만든 실제 입력(--n-inputs 개)으로 FP32/FP16 을 같은 실행기(ORT CUDA)로 돌려 비교
       - 로짓 차이(평균/최대), top-1 일치, NaN/Inf 여부
    3) 변환 설정, 버전, 파일 해시, 비교 결과를 <out>.convert.json 에 기록 (재현용)
판정 기준(--tol-logit, 기본 0.1)을 넘으면 경고만 한다. 이 기준은 임의값이므로 결과를 보고 정하세요.

변환기: onnxruntime 안의 onnxruntime.transformers.float16 을 먼저 시도하고, 없으면 onnxconverter_common.
        둘 다 없으면 안내 메시지를 낸다 (패키지 설치는 사용자가 결정).
"""
import argparse
import hashlib
import json
import sys
from pathlib import Path

import numpy as np


def sha(path, n=16):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for c in iter(lambda: f.read(1 << 20), b""):
            h.update(c)
    return h.hexdigest()[:n]


def get_converter():
    try:
        from onnxruntime.transformers.float16 import convert_float_to_float16
        return convert_float_to_float16, "onnxruntime.transformers.float16"
    except Exception:
        pass
    try:
        from onnxconverter_common.float16 import convert_float_to_float16
        return convert_float_to_float16, "onnxconverter_common.float16"
    except Exception:
        return None, None


def real_inputs(clips, n):
    from eval_clips import read_all_frames, whole_clip_input
    paths = sorted(p for p in Path(clips).iterdir() if p.suffix.lower() in {".mp4", ".mov", ".avi", ".mkv"})
    if not paths:
        raise SystemExit(f"{clips} 에 영상이 없습니다")
    step = max(len(paths) // n, 1)
    return [whole_clip_input(read_all_frames(p)[0]) for p in paths[::step][:n]]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--onnx", default="movinet_a0_folded.onnx")
    ap.add_argument("--out", default="movinet_a0_folded_fp16.onnx")
    ap.add_argument("--clips", default="clips")
    ap.add_argument("--n-inputs", type=int, default=16)
    ap.add_argument("--tol-logit", type=float, default=0.1, help="로짓 최대 절대차 경고 기준(임의값)")
    ap.add_argument("--no-keep-io", action="store_true", help="입출력도 FP16 으로 (기본은 FP32 유지)")
    a = ap.parse_args()

    import onnx
    import onnxruntime as ort

    conv, conv_name = get_converter()
    if conv is None:
        sys.exit("FP16 변환기를 찾지 못했습니다. onnxruntime.transformers.float16 도, onnxconverter_common 도 없습니다.\n"
                 "필요하면 `pip install onnxconverter-common` 를 쓸 수 있지만, 환경 변경은 사용자가 정하세요(제약 파일 확인).")

    model = onnx.load(a.onnx)
    keep_io = not a.no_keep_io
    m16 = conv(model, keep_io_types=keep_io)
    onnx.save(m16, a.out)
    print(f"변환 완료: {a.out} (변환기 {conv_name}, keep_io_types={keep_io})")

    xs = real_inputs(a.clips, a.n_inputs)
    prov = ["CUDAExecutionProvider", "CPUExecutionProvider"]
    s32 = ort.InferenceSession(a.onnx, providers=prov)
    s16 = ort.InferenceSession(a.out, providers=prov)
    print("실행기:", s32.get_providers(), s16.get_providers())
    n32, n16 = s32.get_inputs()[0].name, s16.get_inputs()[0].name

    max_d, mean_d, match, bad = 0.0, [], 0, 0
    for x in xs:
        y32 = s32.run(None, {n32: x})[0].astype(np.float64)
        y16 = s16.run(None, {n16: x.astype(np.float32 if keep_io else np.float16)})[0].astype(np.float64)
        if not (np.isfinite(y16).all()):
            bad += 1
        d = np.abs(y32 - y16)
        max_d, mean_d = max(max_d, float(d.max())), mean_d + [float(d.mean())]
        match += int(np.argmax(y32) == np.argmax(y16))
    res = {"n_inputs": len(xs), "top1_match": match, "mean_abs_logit_diff": float(np.mean(mean_d)),
           "max_abs_logit_diff": max_d, "nonfinite_outputs": bad}
    print("비교 결과:", res)
    if bad:
        print("경고: FP16 출력에 NaN/Inf 가 있습니다. 값이 넘친 층이 있을 수 있습니다.")
    if match < len(xs):
        print(f"경고: top-1 이 다른 입력이 {len(xs) - match}개 있습니다.")
    if max_d > a.tol_logit:
        print(f"경고: 로짓 최대 절대차 {max_d:.4f} > 기준 {a.tol_logit} (기준은 임의값입니다)")

    rec = {"source_onnx": a.onnx, "source_sha256": sha(a.onnx), "out": a.out, "out_sha256": sha(a.out),
           "converter": conv_name, "keep_io_types": keep_io, "tol_logit": a.tol_logit,
           "versions": {"onnx": onnx.__version__, "onnxruntime": ort.__version__, "numpy": np.__version__},
           "result": res}
    Path(a.out + ".convert.json").write_text(json.dumps(rec, ensure_ascii=False, indent=2))
    print("기록:", a.out + ".convert.json")


if __name__ == "__main__":
    main()
