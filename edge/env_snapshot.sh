#!/bin/bash
# 환경 스냅샷: 측정 결과가 어떤 조건에서 나왔는지 거슬러 갈 수 있도록 한 파일에 남긴다.
# 사용법: FILES="a.onnx b.engine benchmark_latency.py" bash env_snapshot.sh <저장폴더>
# 결과: <저장폴더>/env_snapshot.txt
# 읽기만 한다 (설정을 바꾸지 않음). 어떤 항목은 기기에 따라 비어 있을 수 있다.
DIR=${1:-.}
mkdir -p "$DIR"
OUT="$DIR/env_snapshot.txt"
{
  echo "# env_snapshot  $(date -Is)"
  echo "## host";           uname -a; cat /etc/nv_tegra_release 2>/dev/null
  echo "## power mode";     nvpmodel -q 2>/dev/null
  echo "## clocks (jetson_clocks --show)"; jetson_clocks --show 2>/dev/null
  echo "## fan (있으면)";   cat /sys/devices/platform/pwm-fan/target_pwm 2>/dev/null; cat /sys/devices/pwm-fan/target_pwm 2>/dev/null
  echo "## thermal zones"
  for z in /sys/class/thermal/thermal_zone*; do
    echo "$(cat "$z/type" 2>/dev/null) $(( $(cat "$z/temp" 2>/dev/null || echo 0) / 1000 ))C"
  done
  echo "## python / library versions"
  python3 - <<'PY'
import importlib, sys
print("python", sys.version.split()[0])
for m in ("numpy", "cv2", "onnx", "onnxruntime", "tensorrt", "torch", "mediapipe"):
    try:
        mod = importlib.import_module(m)
        print(m, getattr(mod, "__version__", "?"))
    except Exception as e:
        print(m, "없음/오류:", type(e).__name__)
try:
    import onnxruntime as ort
    print("ORT providers", ort.get_available_providers())
except Exception:
    pass
PY
  echo "## file hashes (sha256 앞 16자)"
  for f in ${FILES:-}; do
    [ -f "$f" ] && echo "$(sha256sum "$f" | cut -c1-16)  $f  ($(stat -c %s "$f") bytes)" || echo "(없음)  $f"
  done
  echo "## memory";         free -m
  echo "## 상위 CPU 프로세스 (측정 중 방해 요소 확인)"; ps aux --sort=-%cpu | head -8
  echo "## 사용자에게: 주변 온도(°C)와 전원 어댑터, 방열/팬 상태를 직접 적어 두세요"
  echo "ambient_c=   adapter=   cooling="
} > "$OUT" 2>&1
echo "저장: $OUT"
