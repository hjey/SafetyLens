# backend/db.py
import json
import os

from sqlalchemy import create_engine, text
from sqlalchemy.exc import SQLAlchemyError
from sqlalchemy.orm import sessionmaker

DATABASE_URL = (
    f"postgresql+psycopg2://{os.getenv('POSTGRES_USER')}:{os.getenv('POSTGRES_PASSWORD')}"
    f"@postgres:5432/{os.getenv('POSTGRES_DB')}"
)

engine = create_engine(
    DATABASE_URL, pool_size=5, max_overflow=2, pool_timeout=10, pool_recycle=3600
)
SessionLocal = sessionmaker(autocommit=False, autoflush=False, bind=engine)

KEEP_LATEST = 10  # 서버에는 최신 이벤트 10개만 남긴다

CREATE_EVENTS = """
CREATE TABLE IF NOT EXISTS events (
    event_id    TEXT PRIMARY KEY,
    device_id   TEXT,
    detected_at TIMESTAMPTZ,
    confidence  REAL,
    backend     TEXT,
    latency_ms  REAL,
    duration_s  REAL,
    skeleton    JSONB,
    received_at TIMESTAMPTZ DEFAULT now()
)
"""


def check_postgres_connection() -> bool:
    try:
        with engine.connect() as conn:
            conn.execute(text("SELECT 1"))
        print("PostgreSQL 연결 성공")
        return True
    except SQLAlchemyError as e:
        print(f"PostgreSQL 연결 실패: {e}")
        return False


def init_db() -> None:
    with engine.begin() as conn:
        conn.execute(text(CREATE_EVENTS))
        conn.execute(text("ALTER TABLE events ADD COLUMN IF NOT EXISTS label TEXT"))


def save_event(ev: dict) -> str:
    """이벤트를 저장하고 'stored' 또는 'duplicate'를 돌려준다(ack에 사용)."""
    with engine.begin() as conn:
        result = conn.execute(
            text("""
                INSERT INTO events
                  (event_id, device_id, label, detected_at, confidence, backend,
                   latency_ms, duration_s, skeleton)
                VALUES
                  (:event_id, :device_id, :label, :detected_at, :confidence, :backend,
                   :latency_ms, :duration_s, CAST(:skeleton AS JSONB))
                ON CONFLICT (event_id) DO NOTHING
            """),
            {
                "event_id": ev["event_id"],
                "device_id": ev.get("device_id"),
                "detected_at": ev.get("detected_at"),
                "confidence": ev.get("confidence"),
                "backend": ev.get("backend"),
                "latency_ms": ev.get("latency_ms"),
                "duration_s": ev.get("duration_s"),
                "skeleton": json.dumps(ev["skeleton"]) if ev.get("skeleton") is not None else None,
                "label": ev.get("label"),
            },
        )
        inserted = result.rowcount == 1
        if inserted:
            conn.execute(
                text("""
                    DELETE FROM events WHERE event_id NOT IN (
                        SELECT event_id FROM events
                        ORDER BY received_at DESC LIMIT :keep
                    )
                """),
                {"keep": KEEP_LATEST},
            )
    return "stored" if inserted else "duplicate"


def list_events(limit: int = KEEP_LATEST):
    with engine.connect() as conn:
        rows = conn.execute(
            text("""SELECT event_id, device_id, detected_at, confidence, backend,
                           latency_ms, duration_s
                    FROM events ORDER BY received_at DESC LIMIT :limit"""),
            {"limit": limit},
        ).mappings().all()
    return [dict(r) for r in rows]


def get_event(event_id: str):
    with engine.connect() as conn:
        row = conn.execute(
            text("SELECT * FROM events WHERE event_id = :id"), {"id": event_id}
        ).mappings().first()
    return dict(row) if row else None