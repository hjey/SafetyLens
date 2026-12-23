#!/bin/bash
# TensorRT 엔진을 만들고, 어떤 명령/버전으로 만들었는지 기록한다. (엔진은 한 번 만들고 재빌드하지 않는 것이 원칙)
# 사용법:
#   ./build_trt.sh fp16 movinet_a0_folded.onnx movinet_a0_fp16.engine
#   ./build_trt.sh fp32 movinet_a0_folded.onnx movinet_a0_fp32.engine     # TF32 를 끄고 순수 FP32 (--noTF32)
#   ./build_trt.sh int8 movinet_a0_int8.onnx   movinet_a0_int8.engine     # Q/DQ(QDQ) ONNX 용. --int8 --fp16 (12/14 추가)
#     int8 모드: Q/DQ 가 없는 층은 FP16 으로 돌 수 있다(--fp16 허용). 어느 층이 INT8 로 돌았는지는 .build.log 에서 확인.
# 결과: <엔진>, <엔진>.build.log (trtexec 전체 출력), <엔진>.build.txt (명령, 버전, 해시, 날짜)
# 주의:
#   - trtexec 옵션 이름은 TensorRT 버전마다 다를 수 있다. 우리 TRT 는 10.3 이므로 `trtexec --help` 로 확인할 것.
#   - 타이밍 캐시(<엔진>.timing)는 CUDA/TensorRT/GPU/클럭이 같을 때만 재사용한다. 다른 환경에서는 지울 것.
#   - 기존 엔진을 만든 명령을 모르면 이 스크립트로 새로 만들어 기록하는 것이 가장 깔끔하다.
set -eu
PREC=${1:?"정밀도(fp16, fp32, int8)"}
ONNX=${2:?"입력 ONNX"}
ENG=${3:?"출력 엔진 경로"}
TRTEXEC=${TRTEXEC:-/usr/src/tensorrt/bin/trtexec}

case "$PREC" in
  fp16) FLAGS="--fp16" ;;
  fp32) FLAGS="--noTF32" ;;
  int8) FLAGS="--int8 --fp16" ;;
  *) echo "정밀도는 fp16, fp32, int8"; exit 1 ;;
esac

CMD="$TRTEXEC --onnx=$ONNX $FLAGS --saveEngine=$ENG --timingCacheFile=$ENG.timing --skipInference"
echo "실행: $CMD"
$CMD 2>&1 | tee "$ENG.build.log"

{
  echo "date: $(date -Is)"
  echo "command: $CMD"
  echo "onnx_sha256: $(sha256sum "$ONNX" | cut -c1-16)"
  echo "engine_sha256: $(sha256sum "$ENG" | cut -c1-16)"
  echo "tensorrt: $(python3 -c 'import tensorrt as t; print(t.__version__)' 2>/dev/null)"
  echo "power_mode: $(nvpmodel -q 2>/dev/null | tr '\n' ' ')"
} > "$ENG.build.txt"
echo "기록: $ENG.build.txt"
