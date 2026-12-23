"""INT8 정적 양자화 (ONNX Runtime). 내 클립으로 보정(calibration)해서 FP32 ONNX -> INT8 ONNX를 만든다.

준비: eval_clips.py 와 같은 폴더, 클립은 clips/ (fire_001.mp4 ... 홀수 번호와 100번대 = 보정용, 200번대 = 최종 평가용).
      onnx, onnxruntime(-gpu) 가 설치되어 있어야 한다 (이미 있음).

사용 예:
  python3 quantize_int8.py --list-nodes                       # 노드 이름 확인 (양자화 제외할 층 고를 때)
  python3 quantize_int8.py                                    # 기본: QDQ, MinMax, 채널별, 보정 30개
  python3 quantize_int8.py --n-calib 10 --out int8_n10.onnx   # 보정 데이터 수에 따른 변화 비교용
  python3 quantize_int8.py --calibrate entropy --out int8_entropy.onnx
  python3 quantize_int8.py --format qoperator --out int8_qop.onnx
  python3 quantize_int8.py --exclude /conv1/conv3d/Conv,/classifier/Conv --out int8_keep_ends.onnx
  python3 quantize_int8.py --symmetric --out movinet_a0_int8_sym.onnx   # 영점 0 (TensorRT 용, 12/14 추가)
  python3 quantize_int8.py --symmetric --float-bias --out movinet_a0_int8_sym_fb.onnx   # + bias 를 실수로 (TRT 10.3 파싱용, 12/14 추가)

결과: movinet_a0_int8.onnx 와 같은 이름의 .quant.json (설정, 보정에 쓴 클립, 파일 크기, 연산자 개수).
이어서: eval_clips.py --backends onnx,onnx_int8,onnx_int8_cpu --onnx-int8 movinet_a0_int8.onnx
        benchmark_latency.py --backend onnx_int8 --onnx-int8 movinet_a0_int8.onnx ...

보정은 입력 값의 범위(최소/최대 등)를 정수 칸에 맞추는 단계다. 보정 데이터가 실제 입력과 다르면 범위가 어긋나
정확도가 떨어지므로, 전처리는 eval_clips.py 의 것을 그대로 쓴다 (8프레임, 172x172, 0~1).
"""
import argparse
import json
import math
from collections import Counter
from pathlib import Path

import numpy as np

from eval_clips import parse_name, read_all_frames, whole_clip_input, windows_of

try:  # onnx 가 없는 환경에서도 보정 데이터 만드는 부분은 확인할 수 있게
    from onnxruntime.quantization import CalibrationDataReader as _Base
except Exception:  # pragma: no cover
    _Base = object

VIDEO_EXT = {".mp4", ".mov", ".avi", ".mkv"}


# ---------------------------------------------------------------- 보정 데이터
def choose_samples(clips_dir, split="cal", n_samples=30, span_s=2.0, stride_s=0.5):
    """보정에 쓸 (클립 경로, 구간 번호) 목록. 구간 번호 -1 은 '클립 전체(8프레임 균등)'.

    모든 클립에서 골고루 뽑는다 (한 클립에 몰리지 않게 돌아가며). 감시 동작뿐 아니라
    다른 동작 클립도 포함한다: 실제 입력에는 감시 동작이 아닌 장면이 훨씬 많기 때문이다.
    """
    paths = sorted(p for p in Path(clips_dir).iterdir() if p.suffix.lower() in VIDEO_EXT)
    per_clip = []
    for p in paths:
        kind, sp = parse_name(p)
        if kind is None or (split != "all" and sp != split):
            continue
        frames, fps = read_all_frames(p)
        n_win = len(windows_of(frames, fps, span_s, stride_s))
        # 이 클립에서 쓸 수 있는 후보: 전체(-1) + 구간 0..n_win-1 (앞뒤로 퍼지게 정렬)
        order = [-1] + _spread(list(range(n_win)))
        per_clip.append((p, kind, order))
    if not per_clip:
        raise RuntimeError(f"보정에 쓸 클립이 없습니다 (폴더 {clips_dir}, 분할 {split}). 파일 이름과 홀수 번호를 확인하세요.")

    chosen, depth = [], 0
    while len(chosen) < n_samples:
        added = False
        for p, kind, order in per_clip:
            if depth < len(order) and len(chosen) < n_samples:
                chosen.append((p, kind, order[depth]))
                added = True
        if not added:
            break
        depth += 1
    chosen.sort(key=lambda t: (str(t[0]), t[2]))   # 같은 클립끼리 모아야 읽기가 한 번이다
    return chosen


def _spread(idx):
    """[0..n-1]을 가운데, 양 끝, 그 사이 순으로 섞어 앞뒤 구간이 먼저 나오지 않게 한다."""
    if len(idx) <= 2:
        return idx
    mid = idx[len(idx) // 2]
    rest = [i for i in idx if i != mid]
    out, lo, hi = [mid], 0, len(rest) - 1
    while lo <= hi:
        out.append(rest[lo]); lo += 1
        if lo <= hi:
            out.append(rest[hi]); hi -= 1
    return out


class ClipCalibrationReader(_Base):
    """ONNX Runtime 이 보정 때 한 입력씩 받아 가는 객체 (get_next() 가 None 을 돌려주면 끝)."""

    def __init__(self, input_name, samples, span_s=2.0, stride_s=0.5):
        self.input_name, self.samples = input_name, samples
        self.span_s, self.stride_s = span_s, stride_s
        self._i, self._cache_path, self._cache = 0, None, None

    def _load(self, path):
        if path != self._cache_path:
            self._cache = read_all_frames(path)
            self._cache_path = path
        return self._cache

    def get_next(self):
        if self._i >= len(self.samples):
            return None
        path, _kind, win = self.samples[self._i]
        self._i += 1
        frames, fps = self._load(path)
        if win < 0:
            x = whole_clip_input(frames)
        else:
            wins = windows_of(frames, fps, self.span_s, self.stride_s)
            x = wins[min(win, len(wins) - 1)][1]
        return {self.input_name: x.astype(np.float32)}

    def rewind(self):
        self._i = 0


# ---------------------------------------------------------------- 모델 점검
def op_census(path):
    import onnx
    m = onnx.load(str(path))
    return Counter(n.op_type for n in m.graph.node)


def list_nodes(path):
    import onnx
    m = onnx.load(str(path))
    nodes = list(m.graph.node)
    print(f"노드 {len(nodes)}개, 입력 {[(i.name, [d.dim_value or d.dim_param for d in i.type.tensor_type.shape.dim]) for i in m.graph.input]}")
    print("연산자별 개수:", dict(Counter(n.op_type for n in nodes).most_common()))
    print("\n처음 4개 / 마지막 6개 (민감한 층 후보):")
    for n in nodes[:4] + [None] + nodes[-6:]:
        print("  ..." if n is None else f"  {n.op_type:10s} {n.name}")


# ---------------------------------------------------------------- 메인
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--onnx", default="movinet_a0_folded.onnx", help="FP32 입력 모델 (Pad 접은 것)")
    ap.add_argument("--out", default="movinet_a0_int8.onnx")
    ap.add_argument("--clips", default="clips")
    ap.add_argument("--calib-split", default="cal", choices=["cal", "all"], help="cal = 홀수 번호 + 100번대 (기본)")
    ap.add_argument("--n-calib", type=int, default=30, help="보정에 쓸 입력 개수")
    ap.add_argument("--span", type=float, default=2.0)
    ap.add_argument("--stride", type=float, default=0.5)
    ap.add_argument("--format", default="qdq", choices=["qdq", "qoperator"])
    ap.add_argument("--calibrate", default="minmax", choices=["minmax", "entropy", "percentile"])
    ap.add_argument("--act-type", default="qint8", choices=["qint8", "quint8"])
    ap.add_argument("--weight-type", default="qint8", choices=["qint8", "quint8"])
    ap.add_argument("--no-per-channel", action="store_true", help="가중치를 채널별이 아니라 층별 하나의 scale 로")
    ap.add_argument("--op-types", default=None, help="양자화할 연산자 (쉼표). 기본은 ONNX Runtime 기본값")
    ap.add_argument("--exclude", default="", help="양자화하지 않을 노드 이름 (쉼표)")
    ap.add_argument("--symmetric", action="store_true",
                    help="활성값과 가중치를 모두 대칭(영점 0)으로 양자화한다. TensorRT 는 영점이 0 인 Q/DQ 만 받는다는 안내가 있어 쓴다")
    ap.add_argument("--float-bias", action="store_true",
                    help="bias 를 int32 로 양자화하지 않고 실수로 둔다 (QuantizeBias=False). TensorRT 10.3 은 int32 bias 의 DequantizeLinear 를 받지 못한다")
    ap.add_argument("--skip-preprocess", action="store_true")
    ap.add_argument("--list-nodes", action="store_true")
    a = ap.parse_args()

    if a.list_nodes:
        list_nodes(a.onnx)
        return

    import onnx
    import onnxruntime as ort
    from onnxruntime.quantization import (CalibrationMethod, QuantFormat, QuantType,
                                          quant_pre_process, quantize_static)

    src = Path(a.onnx)
    out = Path(a.out)
    pre = out.with_suffix(".pre.onnx")

    # 1) 전처리 (shape 추론, 그래프 정리). 실패해도 원본으로 계속 간다.
    used = src
    if not a.skip_preprocess:
        try:
            quant_pre_process(str(src), str(pre), skip_optimization=False)
            used = pre
            print(f"전처리 완료 -> {pre}")
        except Exception as e:  # 모델에 따라 일부 단계가 실패할 수 있다
            print(f"전처리 실패({type(e).__name__}: {e}) -> 최적화 없이 shape 추론만 다시 시도")
            try:
                quant_pre_process(str(src), str(pre), skip_optimization=True)
                used = pre
            except Exception as e2:
                print(f"전처리를 건너뜁니다({type(e2).__name__}: {e2}); 원본 모델로 양자화합니다")

    input_name = ort.InferenceSession(str(used), providers=["CPUExecutionProvider"]).get_inputs()[0].name

    # 2) 보정 입력
    samples = choose_samples(a.clips, a.calib_split, a.n_calib, a.span, a.stride)
    by_class = Counter(k for _p, k, _w in samples)
    n_clips = len({p for p, _k, _w in samples})
    print(f"보정 입력 {len(samples)}개 (클립 {n_clips}개, 분할={a.calib_split}), 동작별: {dict(by_class)}")
    reader = ClipCalibrationReader(input_name, samples, a.span, a.stride)

    # 3) 양자화
    methods = {"minmax": CalibrationMethod.MinMax, "entropy": CalibrationMethod.Entropy,
               "percentile": CalibrationMethod.Percentile}
    qt = {"qint8": QuantType.QInt8, "quint8": QuantType.QUInt8}
    kwargs = dict(
        quant_format=QuantFormat.QDQ if a.format == "qdq" else QuantFormat.QOperator,
        per_channel=not a.no_per_channel,
        activation_type=qt[a.act_type], weight_type=qt[a.weight_type],
        calibrate_method=methods[a.calibrate],
    )
    extra = {}
    if a.symmetric:
        extra.update({"ActivationSymmetric": True, "WeightSymmetric": True})
    if a.float_bias:
        extra["QuantizeBias"] = False
    if extra:
        kwargs["extra_options"] = extra
    if a.op_types:
        kwargs["op_types_to_quantize"] = [s for s in a.op_types.split(",") if s]
    excl = [s for s in a.exclude.split(",") if s]
    if excl:
        kwargs["nodes_to_exclude"] = excl
    print(f"양자화 시작: {a.format}, {a.calibrate}, 활성 {a.act_type}, 가중치 {a.weight_type}, "
          f"채널별={not a.no_per_channel}, 대칭={a.symmetric}, 실수bias={a.float_bias}, 제외 노드 {len(excl)}개")
    quantize_static(str(used), str(out), reader, **kwargs)

    # 4) 결과 기록
    size_fp, size_q = src.stat().st_size / 1e6, out.stat().st_size / 1e6
    census = op_census(out)
    info = {
        "fp32_model": str(src), "int8_model": str(out), "preprocessed_used": used != src,
        "settings": {"format": a.format, "calibrate": a.calibrate, "act_type": a.act_type,
                     "weight_type": a.weight_type, "per_channel": not a.no_per_channel, "symmetric": a.symmetric, "float_bias": a.float_bias,
                     "op_types": a.op_types, "exclude": excl},
        "calibration": {"split": a.calib_split, "n_inputs": len(samples), "n_clips": n_clips,
                        "by_class": dict(by_class), "span_s": a.span, "stride_s": a.stride,
                        "clips": sorted({p.name for p, _k, _w in samples})},
        "size_mb": {"fp32": round(size_fp, 2), "int8": round(size_q, 2), "ratio": round(size_fp / size_q, 2)},
        "op_census": dict(census.most_common()),
        "versions": {"onnx": onnx.__version__, "onnxruntime": ort.__version__},
    }
    meta = out.with_suffix(".quant.json")
    meta.write_text(json.dumps(info, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"\n완료: {out}  ({size_fp:.1f} MB -> {size_q:.1f} MB, {size_fp / size_q:.2f}배 작음)")
    print("연산자 개수:", dict(census.most_common(8)))
    print(f"설정/보정 기록: {meta}")
    print("다음: eval_clips.py 로 정확도 비교, profile_providers.py 로 GPU/CPU 배정 확인")


if __name__ == "__main__":
    main()
