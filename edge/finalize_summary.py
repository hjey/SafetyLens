"""run_benchmark.sh 가 끝난 뒤, 대기 전력(측정 전/후 평균)과 순에너지를 summary.csv 에 채워 넣는다.

사용법: python3 finalize_summary.py bench_run1
하는 일:
  - tegra_idle_start.txt, tegra_idle_end.txt 의 평균 전력을 구한다.
  - 시작과 끝 값의 차이(idle_drift_w)를 따로 보고한다. 크면 측정 중에 보드 상태가 변했다는 신호다.
  - summary.csv 의 각 줄에 idle_power_w, idle_power_spread_w, energy_mj_net 을 다시 계산해 넣는다.
    energy_mj_net = (power_avg_w - idle_power_w) x mean_ms   [W x ms = mJ]
"""
import csv
import sys
from pathlib import Path

from benchmark_latency import FIELDS, parse_tegrastats


def main(folder):
    folder = Path(folder)
    idles = {}
    for name in ("start", "end"):
        p = folder / f"tegra_idle_{name}.txt"
        if p.exists():
            idles[name] = parse_tegrastats(p)["power_avg_w"]
    if not idles:
        print("대기 전력 로그가 없습니다. 아무것도 바꾸지 않습니다.")
        return
    vals = list(idles.values())
    idle = sum(vals) / len(vals)
    spread = max(vals) - min(vals)
    print("대기 전력:", {k: round(v, 3) for k, v in idles.items()}, f"평균 {idle:.3f} W, 차이 {spread:.3f} W")
    if spread > 0.3:
        print("주의: 시작과 끝의 대기 전력이 0.3 W 넘게 다릅니다. 온도나 백그라운드 부하 변화를 확인하세요.")

    path = folder / "summary.csv"
    rows = list(csv.DictReader(path.open(newline="")))
    for r in rows:
        try:
            r["idle_power_w"] = round(idle, 3)
            r["idle_power_spread_w"] = round(spread, 3)
            r["energy_mj_net"] = round((float(r["power_avg_w"]) - idle) * float(r["mean_ms"]), 3)
        except (ValueError, KeyError):
            pass
    with path.open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=FIELDS)
        w.writeheader()
        w.writerows({k: r.get(k, "") for k in FIELDS} for r in rows)
    print(f"갱신: {path} ({len(rows)}줄)")


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else "bench_run1")
