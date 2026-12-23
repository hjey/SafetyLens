"""TensorRT FP16 엔진 vs ONNX(CPU) 출력 비교.

사용법:
    python3 trt_check.py                          # 랜덤 입력 3개로 비교
    python3 trt_check.py --video 클립.mp4         # 실제 영상 클립도 비교
옵션: --engine movinet_a0_fp16.engine --onnx movinet_a0_folded.onnx
      (원본 기준은 합치기 전 'movinet_a0_static_opt.onnx' 를 --onnx 로 주는 것이 가장 정확)

전처리 가정: RGB, 0~1 범위, 172x172, 8프레임 균등 추출 (정규화 없음).
step1 스크립트의 전처리와 다르면 알려 주세요.
"""
import argparse
from pathlib import Path

import cv2
import numpy as np
import onnxruntime as ort
import tensorrt as trt
import torch

TRT_TO_TORCH = {
    trt.float32: torch.float32,
    trt.float16: torch.float16,
    trt.int32: torch.int32,
}


class TrtRunner:
    def __init__(self, engine_path):
        logger = trt.Logger(trt.Logger.WARNING)
        runtime = trt.Runtime(logger)
        with open(engine_path, "rb") as f:
            self.engine = runtime.deserialize_cuda_engine(f.read())
        if self.engine is None:
            raise RuntimeError("엔진을 읽지 못했습니다 (TensorRT 버전/기기가 다를 수 있음)")
        self.ctx = self.engine.create_execution_context()
        self.in_name = self.out_name = None
        for i in range(self.engine.num_io_tensors):
            name = self.engine.get_tensor_name(i)
            if self.engine.get_tensor_mode(name) == trt.TensorIOMode.INPUT:
                self.in_name = name
            else:
                self.out_name = name
        self.in_dtype = TRT_TO_TORCH[self.engine.get_tensor_dtype(self.in_name)]
        out_dtype = TRT_TO_TORCH[self.engine.get_tensor_dtype(self.out_name)]
        out_shape = tuple(self.engine.get_tensor_shape(self.out_name))
        self.out = torch.empty(out_shape, dtype=out_dtype, device="cuda")
        self.stream = torch.cuda.Stream()  # 12/8: 매 호출마다 새로 만들던 스트림을 한 번만 만든다 (측정 부풀림 방지)
        print(f"엔진 입력 {self.in_name} {self.in_dtype}, 출력 {self.out_name} {out_shape} {out_dtype}")

    def run(self, x_np):
        x = torch.from_numpy(np.ascontiguousarray(x_np)).to("cuda", self.in_dtype)
        torch.cuda.synchronize()
        self.ctx.set_tensor_address(self.in_name, x.data_ptr())
        self.ctx.set_tensor_address(self.out_name, self.out.data_ptr())
        stream = self.stream
        ok = self.ctx.execute_async_v3(stream.cuda_stream)
        stream.synchronize()
        if not ok:
            raise RuntimeError("TensorRT 실행 실패")
        return self.out.float().cpu().numpy()


def load_clip(path, n_frames=8, size=172):
    # 12/13 수정: 프레임 번호로 건너뛰며(seek) 읽으면 일부 영상(화면 녹화 .mov 등)에서 마지막 프레임 읽기가 실패한다.
    # eval_clips.py 와 같게, 처음부터 끝까지 순서대로 읽은 뒤 균등하게 n_frames 개를 고른다.
    cap = cv2.VideoCapture(path)
    allf = []
    while True:
        ok, fr = cap.read()
        if not ok:
            break
        allf.append(cv2.cvtColor(cv2.resize(fr, (size, size)), cv2.COLOR_BGR2RGB))
    cap.release()
    if not allf:
        raise RuntimeError(f"영상을 읽지 못했습니다: {path}")
    idxs = np.linspace(0, len(allf) - 1, n_frames).astype(int)
    frames = [allf[i] for i in idxs]
    arr = np.stack(frames).astype(np.float32) / 255.0  # (T,H,W,3)
    return arr.transpose(3, 0, 1, 2)[None]              # (1,3,T,H,W)


def load_labels():
    p = Path("kinetics_600_labels.txt")
    return [l.strip() for l in p.read_text().splitlines()] if p.exists() else None


def compare(name, x, sess, in_name, trt_runner, labels):
    y_ref = sess.run(None, {in_name: x})[0][0]
    y_trt = trt_runner.run(x)[0]
    diff = float(np.abs(y_ref - y_trt).max())
    t_ref, t_trt = np.argsort(-y_ref)[:5], np.argsort(-y_trt)[:5]
    print(f"[{name}] 로짓 최대 차이 {diff:.5f} | top-1 같음 {t_ref[0] == t_trt[0]} | "
          f"top-5 겹침 {len(set(t_ref) & set(t_trt))}/5")
    if labels:
        print("   ONNX  top-3:", [labels[i] for i in t_ref[:3]])
        print("   TRT   top-3:", [labels[i] for i in t_trt[:3]])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--engine", default="movinet_a0_fp16.engine")
    ap.add_argument("--onnx", default="movinet_a0_static_opt.onnx")
    ap.add_argument("--video", default=None)
    a = ap.parse_args()

    sess = ort.InferenceSession(a.onnx, providers=["CPUExecutionProvider"])
    in_name = sess.get_inputs()[0].name
    trt_runner = TrtRunner(a.engine)
    labels = load_labels()

    rng = np.random.default_rng(0)
    for i in range(3):
        x = rng.random((1, 3, 8, 172, 172), dtype=np.float32)
        compare(f"랜덤 {i}", x, sess, in_name, trt_runner, labels=None)
    if a.video:
        compare(f"영상 {a.video}", load_clip(a.video), sess, in_name, trt_runner, labels)


if __name__ == "__main__":
    main()
