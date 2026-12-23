#!/bin/bash
# run_benchmark.sh v2 (12/8 개정)
# 사용법: ./run_benchmark.sh [태그] [측정초]
#   기본(이번 라운드): ONNX FP16 대 TensorRT FP16 을 번갈아 3라운드
#   예: CLIPS=clips ./run_benchmark.sh run1 60
#
# 하는 일:
#   1) 환경 스냅샷 저장 (env_snapshot.sh)  2) 전력 모드 확인, 클럭 고정(끝나면 원래대로)
#   3) 대기 전력 IDLE_S초 (시작)  4) 라운드마다 방식을 번갈아 측정 (짝수 라운드는 역순)
#      - 각 측정 전에 온도가 '대기 직후 Tj + COOL_MARGIN' 이하가 될 때까지 기다림(최대 COOL_MAX초)
#      - 입력은 CLIPS 폴더의 실제 클립, 최소 MIN_RUNS회 AND 측정초
#   5) 대기 전력 IDLE_S초 (끝)  6) finalize_summary.py 로 대기 전력(시작/끝 평균)과 순에너지 계산
#
# 환경변수 (모두 선택):
#   BACKENDS="onnx_fp16 trt"   예: "pytorch onnx onnx_fp16 trt", "trt32 trt" (trt32 = ENGINE32 의 FP32 엔진)
#   ROUNDS=3  CLIPS=clips  MIN_RUNS=1000  IDLE_S=60  TEGRA_MS=100
#   COOL_MARGIN=3  COOL_MIN=30  COOL_MAX=240
#   ONNX=movinet_a0_folded.onnx  ONNX_FP16=movinet_a0_folded_fp16.onnx  INT8=movinet_a0_int8.onnx
#   ENGINE=movinet_a0_fp16.engine  ENGINE32=movinet_a0_fp32.engine  ENGINE_INT8=movinet_a0_int8.engine (12/14: trt_int8 = INT8 엔진)
# 측정 중에는 다른 작업을 하지 말 것 (화면 끄기, 불필요한 프로그램 종료 권장).
set -u
TAG=${1:-run1}
DUR=${2:-60}
ROUNDS=${ROUNDS:-3}
CLIPS=${CLIPS:-clips}
MIN_RUNS=${MIN_RUNS:-1000}
IDLE_S=${IDLE_S:-60}
TEGRA_MS=${TEGRA_MS:-100}
COOL_MARGIN=${COOL_MARGIN:-3}
COOL_MIN=${COOL_MIN:-30}
COOL_MAX=${COOL_MAX:-240}
ONNX=${ONNX:-movinet_a0_folded.onnx}
ONNX_FP16=${ONNX_FP16:-movinet_a0_folded_fp16.onnx}
INT8=${INT8:-movinet_a0_int8.onnx}
ENGINE=${ENGINE:-movinet_a0_fp16.engine}
ENGINE32=${ENGINE32:-movinet_a0_fp32.engine}
ENGINE_INT8=${ENGINE_INT8:-movinet_a0_int8.engine}
DIR="bench_${TAG}"
mkdir -p "$DIR"

echo "== 환경 스냅샷 =="
FILES="$ONNX $ONNX_FP16 $INT8 $ENGINE $ENGINE32 $ENGINE_INT8 benchmark_latency.py eval_clips.py trt_check.py run_benchmark.sh" \
  bash env_snapshot.sh "$DIR"

echo "== 전력 모드 =="; sudo nvpmodel -q | tee "$DIR/nvpmodel.txt"
sudo jetson_clocks --store "$DIR/clocks_before.conf" > /dev/null 2>&1 || echo "(클럭 설정 저장 실패: 끝나고 원래대로 돌리지 못할 수 있음)"
restore() { sudo tegrastats --stop > /dev/null 2>&1; sudo jetson_clocks --restore "$DIR/clocks_before.conf" > /dev/null 2>&1; }
trap restore EXIT
echo "== 클럭 고정 =="; sudo jetson_clocks; sudo jetson_clocks --show > "$DIR/clocks.txt"

tj() { python3 -c "import benchmark_latency as b; print(round(b.read_tj(),1))"; }
start_tegra() { sudo tegrastats --interval "$TEGRA_MS" --logfile "$1" > /dev/null & sleep 2; }
stop_tegra() { sudo tegrastats --stop; sleep 1; }

echo "== 대기 전력 ${IDLE_S}초 (시작, 아무것도 하지 마세요) =="
start_tegra "$DIR/tegra_idle_start.txt"; sleep "$IDLE_S"; stop_tegra
T0=$(tj); echo "대기 직후 Tj ${T0}°C (이후 시작 온도의 기준)"
echo "tj_after_idle_c,$T0" > "$DIR/thermal_reference.txt"

wait_cool() {
  sleep "$COOL_MIN"
  local waited=0 cur limit ok
  limit=$(python3 -c "print($T0 + $COOL_MARGIN)")
  while true; do
    cur=$(tj)
    if [ "$cur" = "nan" ]; then echo "(온도를 읽지 못해 고정 대기만 합니다)"; break; fi
    ok=$(python3 -c "print(1 if $cur <= $limit else 0)")
    [ "$ok" = "1" ] && break
    if [ "$waited" -ge "$COOL_MAX" ]; then echo "경고: ${COOL_MAX}초를 더 기다려도 Tj ${cur}°C (기준 ${limit}°C 초과). 그대로 진행"; break; fi
    sleep 5; waited=$((waited + 5))
  done
  echo "  시작 Tj ${cur}°C (기준 ${limit}°C 이하 목표), 추가 대기 ${waited}초"
}

read -r -a BLIST <<< "${BACKENDS:-onnx_fp16 trt}"
for r in $(seq 1 "$ROUNDS"); do
  if [ $((r % 2)) -eq 0 ]; then
    ORDER=(); for ((i=${#BLIST[@]}-1; i>=0; i--)); do ORDER+=("${BLIST[$i]}"); done
  else
    ORDER=("${BLIST[@]}")
  fi
  k=0
  for B in "${ORDER[@]}"; do
    k=$((k + 1))
    PB="$B"; ENG="$ENGINE"; LABEL="FP16"
    if [ "$B" = "trt32" ]; then PB="trt"; ENG="$ENGINE32"; LABEL="FP32"; fi
    if [ "$B" = "trt_int8" ]; then PB="trt"; ENG="$ENGINE_INT8"; LABEL="INT8"; fi   # 12/14 추가
    echo; echo "== 라운드 $r / $ROUNDS, 순서 $k: $B =="
    wait_cool
    start_tegra "$DIR/tegra_${B}_r${r}.txt"
    CLIP_ARG=(); [ -d "$CLIPS" ] && CLIP_ARG=(--clips-dir "$CLIPS") || echo "경고: $CLIPS 폴더가 없어 랜덤 입력으로 측정합니다(예비)"
    python3 benchmark_latency.py --backend "$PB" --duration "$DUR" --min-runs "$MIN_RUNS" \
        --tag "$TAG" --round "$r" --order "$k" \
        --onnx "$ONNX" --onnx-fp16 "$ONNX_FP16" --onnx-int8 "$INT8" --engine "$ENG" --trt-label "$LABEL" \
        "${CLIP_ARG[@]}" \
        --tegra-log "$DIR/tegra_${B}_r${r}.txt" \
        --out "$DIR/summary.csv" --raw "$DIR/lat_${B}_r${r}.csv" 2>&1 | tee "$DIR/log_${B}_r${r}.txt"
    stop_tegra
  done
done

echo; echo "== 대기 전력 ${IDLE_S}초 (끝) =="
sleep "$COOL_MIN"
start_tegra "$DIR/tegra_idle_end.txt"; sleep "$IDLE_S"; stop_tegra

python3 finalize_summary.py "$DIR"
echo; echo "완료. 결과: $DIR/summary.csv   (환경 기록: $DIR/env_snapshot.txt)"
