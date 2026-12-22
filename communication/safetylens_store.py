"""서버 쪽 저장 로직 (HTTP로 오든 MQTT로 오든 같은 함수를 쓴다).

- Event: 엣지가 보내는 이벤트 형식 (메타데이터 + 스켈레톤)
- store_event(): 검증 -> 중복 확인 -> 저장 -> 오래된 것 정리
- 중복 확인용으로 event_id 만 따로 기억한다 (스켈레톤 없음). 화면에 보관하는 개수(KEEP)를 넘겨 지워진 이벤트가
  재전송으로 다시 들어와도 새 이벤트로 저장되지 않게 하려는 것이다.

환경변수:
    SAFETYLENS_DB    DB 파일 경로 (기본 events.db)
    SAFETYLENS_KEEP  서버에 보관할 최신 이벤트 수 (기본 10, 0이면 제한 없음)
"""
import json
import os
import sqlite3
from contextlib import closing
from datetime import datetime, timezone
from typing import List, Optional

from pydantic import BaseModel, Field

DB_PATH = os.environ.get("SAFETYLENS_DB", "events.db")
KEEP = int(os.environ.get("SAFETYLENS_KEEP", "10"))
SEEN_LIMIT = 10000        # 중복 확인용 event_id 를 기억하는 최대 개수
N_LANDMARKS = 33          # MediaPipe Pose 관절점 수


class Event(BaseModel):
    event_id: str = Field(min_length=1, max_length=64)
    device_id: str = Field(min_length=1, max_length=64)
    timestamp: str                       # 엣지에서 감지한 시각 (ISO 8601)
    label: str                           # 예: "lighting fire"
    confidence: float = Field(ge=0, le=1)
    backend: str = ""                    # 예: "tensorrt_fp16"
    latency_ms: Optional[float] = None
    duration_s: Optional[float] = Field(default=None, ge=0)   # 클립 길이(초). 선택
    # 프레임 리스트 -> 프레임마다 관절점 33개 -> 관절점마다 [x, y, z, visibility]
    skeleton: List[List[List[float]]] = []


def db(path=None):
    return closing(sqlite3.connect(path or DB_PATH))


def init_db(path=None):
    with db(path) as con:
        con.execute(
            """CREATE TABLE IF NOT EXISTS events (
                event_id TEXT PRIMARY KEY, device_id TEXT, timestamp TEXT,
                label TEXT, confidence REAL, backend TEXT, latency_ms REAL,
                skeleton TEXT, received_at TEXT)""")
        cols = {r[1] for r in con.execute("PRAGMA table_info(events)")}
        if "duration_s" not in cols:                       # 이전 버전 DB 이전
            con.execute("ALTER TABLE events ADD COLUMN duration_s REAL")
        con.execute("CREATE TABLE IF NOT EXISTS seen_ids (event_id TEXT PRIMARY KEY, seen_at TEXT)")
        con.commit()


def check_skeleton(skeleton):
    """형식이 틀리면 ValueError. (프레임마다 관절점 33개 x [x, y, z, visibility])"""
    for i, frame in enumerate(skeleton):
        if len(frame) != N_LANDMARKS or any(len(p) != 4 for p in frame):
            raise ValueError(f"프레임 {i}: 관절점 {N_LANDMARKS}개 x [x,y,z,visibility] 형식이어야 합니다")


def store_event(ev: Event, db_path=None, keep=None):
    """'stored' 또는 'duplicate' 를 돌려준다. 형식 오류는 ValueError.

    같은 event_id 가 다시 와도(재전송) 한 번만 저장된다 -> 최소 한 번 전달(QoS 1)이 결과적으로 한 번 처리가 된다.
    """
    check_skeleton(ev.skeleton)
    keep = KEEP if keep is None else keep
    now = datetime.now(timezone.utc).isoformat(timespec="milliseconds")
    with db(db_path) as con:
        try:
            con.execute("INSERT INTO seen_ids VALUES (?,?)", (ev.event_id, now))
        except sqlite3.IntegrityError:
            return "duplicate"
        con.execute(
            "INSERT INTO events (event_id, device_id, timestamp, label, confidence, backend, latency_ms, "
            "duration_s, skeleton, received_at) VALUES (?,?,?,?,?,?,?,?,?,?)",
            (ev.event_id, ev.device_id, ev.timestamp, ev.label, ev.confidence, ev.backend,
             ev.latency_ms, ev.duration_s, json.dumps(ev.skeleton, separators=(",", ":")), now))
        if keep and keep > 0:
            con.execute("DELETE FROM events WHERE rowid NOT IN "
                        "(SELECT rowid FROM events ORDER BY rowid DESC LIMIT ?)", (keep,))
        con.execute("DELETE FROM seen_ids WHERE rowid NOT IN "
                    "(SELECT rowid FROM seen_ids ORDER BY rowid DESC LIMIT ?)", (SEEN_LIMIT,))
        con.commit()
    return "stored"


init_db()
