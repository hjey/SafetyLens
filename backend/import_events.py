# backend/import_events.py
"""server_mqtt.py가 SQLite(events.db)에 쌓은 이벤트를 PostgreSQL로 옮긴다.

backend 폴더에서 실행한다(db.py의 save_event를 쓴다).
    python import_events.py events.db

통신 시험용 가짜 이벤트(backend='dummy')는 옮기지 않는다.
같은 event_id가 이미 있으면 'duplicate'로 건너뛴다.
"""
import argparse
import json
import sqlite3
from collections import Counter

from db import save_event


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("sqlite_db")
    a = ap.parse_args()

    con = sqlite3.connect(a.sqlite_db)
    con.row_factory = sqlite3.Row
    rows = con.execute(
        "SELECT * FROM events WHERE backend != 'dummy' ORDER BY timestamp"
    ).fetchall()

    stat = Counter()
    for r in rows:
        d = {
            "event_id": r["event_id"], "device_id": r["device_id"],
            "detected_at": r["timestamp"], "label": r["label"],
            "confidence": r["confidence"], "backend": r["backend"] or "",
            "latency_ms": r["latency_ms"], "duration_s": r["duration_s"],
            "skeleton": json.loads(r["skeleton"]) if r["skeleton"] else [],
        }
        s = save_event(d)  # 'stored' 또는 'duplicate'
        stat[s] += 1
        print(f"{s:9s} {d['event_id'][:8]} {d['detected_at']} "
              f"p={d['confidence']} frames={len(d['skeleton'])}")
    print(dict(stat), f"(읽은 행 {len(rows)})")


if __name__ == "__main__":
    main()