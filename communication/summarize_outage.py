"""단절 시험 집계: 엣지 요약(outage_summary.csv) + 서버 수신 기록(server_recv_log.csv) -> outage_results.csv

사용 (두 파일이 있는 폴더에서, 한 대의 PC에 모아서):
    python3 summarize_outage.py --edge outage_summary.csv --server server_recv_log.csv

시험마다 장치 ID 가 달라서(jetson-01-D60 등) 서버 기록을 시험별로 나눌 수 있다.
  stored    = 서버가 처음 저장한 서로 다른 event_id 수
  duplicate = 같은 event_id 가 다시 와서 서버가 걸러낸 횟수 (재전송이 있었다는 뜻)
  lost      = 만든 이벤트 - stored   (엣지가 상한 때문에 버린 dropped 와 같아야 한다)
"""
import argparse
import csv
from collections import defaultdict


def read_csv(path):
    with open(path, newline="") as f:
        return list(csv.DictReader(f))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--edge", default="outage_summary.csv")
    ap.add_argument("--server", default="server_recv_log.csv")
    ap.add_argument("--out", default="outage_results.csv")
    a = ap.parse_args()

    edge = read_csv(a.edge)
    server = read_csv(a.server)
    by_dev = defaultdict(list)
    for r in server:
        by_dev[r["device"]].append(r)

    out = []
    for e in edge:
        rows = by_dev.get(e["device"], [])
        stored_ids = {r["event_id"] for r in rows if r["status"] == "stored"}
        dup = sum(1 for r in rows if r["status"] == "duplicate")
        rej = sum(1 for r in rows if r["status"] == "rejected")
        err = sum(1 for r in rows if r["status"] == "store_error")
        gen = int(e["generated"])
        dropped = int(e["dropped"])
        lost = gen - len(stored_ids)
        out.append({
            "run": e["run"], "outage_planned_s": e["outage_planned_s"], "offline_s": e["offline_s"],
            "generated": gen, "stored": len(stored_ids), "duplicate": dup, "rejected": rej, "store_error": err,
            "dropped_edge": dropped, "lost": lost,
            "consistent": "OK" if lost == dropped else "MISMATCH",
            "resent": e["resent"], "remaining": e["remaining"], "disconnects": e["disconnects"],
            "rtt_med_ms": e["rtt_med_ms"], "rtt_max_ms": e["rtt_max_ms"],
            "e2e_med_ms": e["e2e_med_ms"], "e2e_max_ms": e["e2e_max_ms"], "drained": e["drained"],
        })

    if not out:
        print("엣지 요약에 시험이 없습니다.")
        return
    with open(a.out, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(out[0].keys()))
        w.writeheader()
        w.writerows(out)

    cols = ["run", "outage_planned_s", "offline_s", "generated", "stored", "duplicate", "dropped_edge", "lost",
            "consistent", "resent", "rtt_med_ms", "rtt_max_ms", "e2e_max_ms"]
    print("| " + " | ".join(cols) + " |")
    print("|" + "---|" * len(cols))
    for r in out:
        print("| " + " | ".join(str(r[c]) for c in cols) + " |")
    print(f"\n저장: {a.out}")
    bad = [r["run"] for r in out if r["consistent"] != "OK"]
    if bad:
        print("주의: lost 와 dropped_edge 가 다른 시험:", bad, "-> 서버/엣지 기록을 확인하세요.")


if __name__ == "__main__":
    main()
