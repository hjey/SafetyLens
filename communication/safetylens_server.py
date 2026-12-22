"""SafetyLens 로컬 서버: 엣지가 보낸 이벤트(메타데이터 + 스켈레톤)를 받아 저장하고 보여 준다.

이벤트가 들어오는 길 두 가지 (저장 로직은 safetylens_store.py 하나를 같이 쓴다):
  1) MQTT (본 경로): 환경변수 SAFETYLENS_MQTT_HOST 를 주면 서버가 시작할 때 브로커를 구독한다.
  2) HTTP POST /events: 화면 확인과 단독 시험용.

실행 (서버로 쓸 PC에서):
    pip install fastapi uvicorn paho-mqtt
    SAFETYLENS_MQTT_HOST=localhost uvicorn safetylens_server:app --host 0.0.0.0 --port 8000
접속: http://<서버IP>:8000/

환경변수 (선택):
    SAFETYLENS_MQTT_HOST / _PORT   브로커 주소 (없으면 MQTT 구독을 켜지 않음)
    SAFETYLENS_MQTT_USER / _PASS   브로커 계정
    SAFETYLENS_TOKEN               설정하면 POST /events 에 헤더 'X-Token: <값>' 필요
    SAFETYLENS_DB                  DB 파일 경로 (기본 events.db)
    SAFETYLENS_KEEP                보관할 최신 이벤트 수 (기본 10)

한계: 로컬 네트워크용. GET 페이지에는 인증이 없고, MQTT/HTTP 통신은 암호화되지 않는다(TLS 미적용).
"""
import html
import json
import os
import secrets
from contextlib import asynccontextmanager
from typing import Optional

from fastapi import FastAPI, Header, HTTPException
from fastapi.responses import HTMLResponse

from safetylens_store import Event, db, store_event

TOKEN = os.environ.get("SAFETYLENS_TOKEN")

# MediaPipe Pose 의 뼈대 연결 (관절점 번호 쌍)
POSE_CONNECTIONS = [
    (0, 1), (1, 2), (2, 3), (3, 7), (0, 4), (4, 5), (5, 6), (6, 8), (9, 10),
    (11, 12), (11, 13), (13, 15), (15, 17), (15, 19), (15, 21), (17, 19),
    (12, 14), (14, 16), (16, 18), (16, 20), (16, 22), (18, 20),
    (11, 23), (12, 24), (23, 24), (23, 25), (24, 26), (25, 27), (26, 28),
    (27, 29), (28, 30), (29, 31), (30, 32), (27, 31), (28, 32),
]

ingest = None   # MqttIngest (MQTT 를 켠 경우)


@asynccontextmanager
async def lifespan(_app):
    global ingest
    host = os.environ.get("SAFETYLENS_MQTT_HOST")
    if host:
        from server_mqtt import MqttIngest      # MQTT 를 쓸 때만 paho 가 필요하다
        ingest = MqttIngest(
            host, int(os.environ.get("SAFETYLENS_MQTT_PORT", "1883")),
            username=os.environ.get("SAFETYLENS_MQTT_USER"),
            password=os.environ.get("SAFETYLENS_MQTT_PASS"),
        )
        ingest.start()
        print(f"MQTT 구독 시작: {host}")
    yield
    if ingest:
        ingest.stop()


app = FastAPI(title="SafetyLens server", lifespan=lifespan)


@app.post("/events", status_code=201)
def post_event(ev: Event, x_token: Optional[str] = Header(default=None)):
    if TOKEN and not secrets.compare_digest(x_token or "", TOKEN):
        raise HTTPException(401, "토큰이 맞지 않습니다")
    try:
        status = store_event(ev)
    except ValueError as e:
        raise HTTPException(422, str(e))
    return {"event_id": ev.event_id, "status": status}


@app.get("/api/events")
def api_events(limit: int = 100):
    with db() as con:
        rows = con.execute(
            "SELECT event_id, device_id, timestamp, label, confidence, backend, latency_ms, duration_s "
            "FROM events ORDER BY rowid DESC LIMIT ?", (limit,)).fetchall()
    keys = ["event_id", "device_id", "timestamp", "label", "confidence", "backend", "latency_ms", "duration_s"]
    return [dict(zip(keys, r)) for r in rows]


@app.get("/api/status")
def api_status():
    """엣지 장치의 연결 상태 (MQTT 상태 토픽 기준)와 수신 통계."""
    if not ingest:
        return {"mqtt": False}
    return {"mqtt": True, "connected": ingest.connected, "devices": ingest.devices, "stats": ingest.stats}


PAGE = """<!doctype html><html lang="ko"><head><meta charset="utf-8">
<title>SafetyLens</title><style>
body{{font-family:sans-serif;margin:2rem;max-width:60rem}}
table{{border-collapse:collapse;width:100%}} th,td{{border-bottom:1px solid #ddd;padding:.4rem;text-align:left}}
.sk{{display:inline-block;margin:.3rem;border:1px solid #ccc;background:#111}}
.dev{{color:#555}}
</style></head><body>{body}</body></html>"""


@app.get("/", response_class=HTMLResponse)
def list_page():
    with db() as con:
        rows = con.execute(
            "SELECT event_id, timestamp, device_id, label, confidence, backend "
            "FROM events ORDER BY rowid DESC LIMIT 200").fetchall()
    trs = "".join(
        f"<tr><td><a href='/events/{html.escape(r[0])}'>{html.escape(r[1])}</a></td>"
        f"<td>{html.escape(r[2])}</td><td>{html.escape(r[3])}</td>"
        f"<td>{r[4]:.2f}</td><td>{html.escape(r[5])}</td></tr>" for r in rows)
    dev = ""
    if ingest and ingest.devices:
        dev = "<p class='dev'>장치: " + ", ".join(
            f"{html.escape(d)} {html.escape(v['status'])}" for d, v in ingest.devices.items()) + "</p>"
    body = ("<h1>SafetyLens 이벤트</h1>" + dev + "<table><tr><th>시각</th><th>장치</th>"
            "<th>감지</th><th>확률</th><th>방식</th></tr>" + trs + "</table>"
            + ("" if rows else "<p>아직 이벤트가 없습니다.</p>"))
    return PAGE.format(body=body)


def skeleton_svg(frame):
    """관절점 33개를 SVG 한 장으로 그린다 (좌표는 0~1 정규화 가정)."""
    parts = ["<svg class='sk' width='150' height='150' viewBox='0 0 1 1'>"]
    for a, b in POSE_CONNECTIONS:
        if frame[a][3] >= 0.3 and frame[b][3] >= 0.3:
            parts.append(f"<line x1='{frame[a][0]:.4f}' y1='{frame[a][1]:.4f}' "
                         f"x2='{frame[b][0]:.4f}' y2='{frame[b][1]:.4f}' "
                         "stroke='#7fd' stroke-width='0.008'/>")
    for x, y, _z, v in frame:
        if v >= 0.3:
            parts.append(f"<circle cx='{x:.4f}' cy='{y:.4f}' r='0.012' fill='#fff'/>")
    parts.append("</svg>")
    return "".join(parts)


@app.get("/events/{event_id}", response_class=HTMLResponse)
def detail_page(event_id: str):
    with db() as con:
        r = con.execute(
            "SELECT event_id, device_id, timestamp, label, confidence, backend, latency_ms, "
            "skeleton, received_at, duration_s FROM events WHERE event_id=?", (event_id,)).fetchone()
    if not r:
        raise HTTPException(404, "이벤트를 찾을 수 없습니다")
    frames = json.loads(r[7])
    svgs = "".join(skeleton_svg(f) for f in frames) or "<p>스켈레톤 없음</p>"
    e = html.escape
    dur = f"<li>클립 길이: {r[9]} s</li>" if r[9] is not None else ""
    body = (f"<p><a href='/'>← 목록</a></p><h1>{e(r[3])} ({r[4]:.2f})</h1><ul>"
            f"<li>이벤트 ID: {e(r[0])}</li><li>장치: {e(r[1])}</li>"
            f"<li>감지 시각: {e(r[2])}</li><li>서버 수신: {e(r[8])}</li>"
            f"<li>방식: {e(r[5])}</li><li>지연: {r[6]} ms</li>{dur}</ul>"
            f"<h2>스켈레톤 ({len(frames)}프레임)</h2>{svgs}")
    return PAGE.format(body=body)
