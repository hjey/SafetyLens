"""
SafetyLense - MoViNet PyTorch -> ONNX 변환

step1_movinet_real.py에서 쓴 것과 동일한 MoViNetA0(causal=False,
Kinetics-600 pretrained)을 ONNX로 변환한다.

주의:
- causal=False 버전은 activation buffer 상태가 없어서 export가 됨.
  causal=True(스트리밍) 버전은 buffer가 None으로 초기화되는 부분 때문에
  export 중 에러가 나는 이슈가 있음 (Atze00/MoViNet-pytorch issue #15).
  스트리밍이 필요해지면 그때 별도로 다룰 것.
- 입력 shape을 고정(SEQUENCE_LENGTH, MODEL_INPUT_SIZE)해서 내보낸다.
  나중에 클립 길이를 바꾸고 싶으면 dynamic_axes를 조정해야 함.

설치:
    pip install torch onnx
    pip install git+https://github.com/Atze00/MoViNet-pytorch.git

실행:
    python export_movinet_onnx.py
    -> movinet_a0.onnx 생성됨
"""

import logging

import torch

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
log = logging.getLogger("safetylens.export")

SEQUENCE_LENGTH = 8
MODEL_INPUT_SIZE = 172
OPSET = 13


def main():
    import argparse

    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--static",
        action="store_true",
        help="배치 크기를 1로 고정해서 내보낸다 (TensorRT 변환용). "
             "기본은 배치 가변(movinet_a0.onnx), --static이면 movinet_a0_static.onnx",
    )
    args = parser.parse_args()

    OUTPUT_PATH = "movinet_a0_static.onnx" if args.static else "movinet_a0.onnx"
    dynamic_axes = (
        None if args.static
        else {"clip": {0: "batch"}, "logits": {0: "batch"}}
    )

    from movinets import MoViNet
    from movinets.config import _C

    model = MoViNet(_C.MODEL.MoViNetA0, causal=False, pretrained=True)
    model.eval()

    dummy_input = torch.randn(1, 3, SEQUENCE_LENGTH, MODEL_INPUT_SIZE, MODEL_INPUT_SIZE)

    log.info(f"ONNX 변환 시작 -> {OUTPUT_PATH} (opset={OPSET})")

    torch.onnx.export(
        model,
        dummy_input,
        OUTPUT_PATH,
        input_names=["clip"],
        output_names=["logits"],
        opset_version=OPSET,
        # 기본: 배치 크기만 가변. 시퀀스 길이/해상도는 고정. (--static이면 전부 고정)
        dynamic_axes=dynamic_axes,
        do_constant_folding=True,
        # PyTorch 2.x는 기본으로 dynamo 기반 익스포터를 시도하는데
        # onnxscript가 없으면 여기서 ModuleNotFoundError가 남.
        # onnxscript 설치가 번거로우면 아래처럼 legacy 방식으로 고정.
        dynamo=False,
    )

    log.info("변환 완료. 검증 중...")

    import onnx

    onnx_model = onnx.load(OUTPUT_PATH)
    onnx.checker.check_model(onnx_model)

    log.info("✅ ONNX 모델 검증 통과")
    log.info(f"입력: {[i.name for i in onnx_model.graph.input]}")
    log.info(f"출력: {[o.name for o in onnx_model.graph.output]}")

    # PyTorch vs ONNX 출력이 실제로 같은지 간단 검증
    try:
        import onnxruntime as ort
        import numpy as np

        sess = ort.InferenceSession(OUTPUT_PATH, providers=["CPUExecutionProvider"])
        onnx_out = sess.run(None, {"clip": dummy_input.numpy()})[0]

        with torch.no_grad():
            torch_out = model(dummy_input).numpy()

        max_diff = float(np.abs(onnx_out - torch_out).max())
        log.info(f"PyTorch vs ONNX 최대 출력 차이: {max_diff:.6f} (작을수록 정상)")

        if max_diff > 1e-2:
            log.warning("차이가 꽤 큽니다. causal 설정/전처리가 일치하는지 재확인하세요.")
    except ImportError:
        log.warning("onnxruntime 미설치 -> 출력 비교는 건너뜀 (pip install onnxruntime)")


if __name__ == "__main__":
    main()
