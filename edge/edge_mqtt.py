"""엣지 쪽 MQTT 발행자 + 오프라인 버퍼. (Jetson에서 실행, paho-mqtt 2.x 필요: pip install "paho-mqtt>=2.0")

동작 원칙 (오프라인 우선):
  1) publish(event) 는 먼저 SQLite 버퍼(outbox)에 저장한다. 네트워크가 되든 안 되든 이벤트는 일단 디스크에 있다.
  2) 연결되어 있으면 오래된 것부터 MQTT(QoS 1)로 보낸다.
  3) 서버가 '저장했다'는 ack 를 돌려줘야 버퍼에서 지운다. (QoS 1 의 PUBACK 은 브로커가 받았다는 뜻일 뿐)
     ack 가 retry_s 안에 안 오면 같은 이벤트를 다시 보낸다. 서버는 event_id 로 중복을 걸러 결과적으로 한 번만 처리한다.
  4) 버퍼가 상한(개수, 바이트)을 넘으면 가장 오래된 것부터 버린다 (버린 개수는 stats 에 기록).
  5) 연결이 끊기면 자동 재연결(1~30초 간격). 비정상 종료 시 브로커가 status 토픽에 offline 을 대신 발행한다.

원본 영상은 여기로 들어오지 않는다. 들어오는 것은 메타데이터와 스켈레톤뿐이다.
ack 를 받은 시점에 on_confirmed(event_id, status, info) 가 불린다 -> 원본 삭제 시계를 여기에 연결할 수 있다.

기록: ack_log.csv 에 이벤트마다 (만든 시각, 첫 전송 시각, ack 시각, 시도 횟수, 상태, 왕복 지연, 생성~확인 지연)을 남긴다.
  왕복 지연(rtt)  = 첫 전송 -> ack,   엣지 시계 하나로만 재므로 서버와 시계를 맞출 필요가 없다.
  생성~확인 지연  = publish() 호출 -> ack, 연결이 끊겨 있던 시간까지 포함한 값.

미구현: 버퍼 암호화(AES-256), TLS/인증서 검증(ca_certs 인자는 있으나 시험하지 않음).

시험 (서버 없이 엣지만 확인):
    python3 edge_mqtt.py --host <브로커IP> --n 5 --interval 1
    python3 edge_mqtt.py --host <브로커IP> --n 5 --max-events 3      # 상한 시험
"""
import argparse
import csv
import json
import sqlite3
import threading
import time
from datetime import datetime, timezone
from pathlib import Path

import paho.mqtt.client as mqtt

from edge_sender import build_event, dummy_skeleton

TOPIC_EVENTS = "safetylens/{device}/events"
TOPIC_ACK = "safetylens/{device}/ack"
TOPIC_STATUS = "safetylens/{device}/status"


def round_skeleton(skeleton, nd=4):
    """좌표를 소수 nd 자리로 줄여 이벤트 크기를 줄인다 (정규화 좌표에서 4자리면 이미지 폭의 만분의 일)."""
    return [[[round(v, nd) for v in p] for p in frame] for frame in skeleton]


def _rc_ok(rc):
    f = getattr(rc, "is_failure", None)
    if f is not None:
        return not (f() if callable(f) else f)
    return rc == 0


# ---------------------------------------------------------------- 버퍼
class Outbox:
    """보낼 이벤트를 쌓아 두는 SQLite 대기열. 번호(seq) 순서가 곧 보내는 순서다."""

    def __init__(self, path, max_events=500, max_bytes=50 * 1024 * 1024):
        self.max_events, self.max_bytes = max_events, max_bytes
        self.dropped = 0
        self._lock = threading.RLock()
        self._con = sqlite3.connect(path, check_same_thread=False)
        self._con.execute(
            """CREATE TABLE IF NOT EXISTS outbox (
                seq INTEGER PRIMARY KEY AUTOINCREMENT, event_id TEXT UNIQUE,
                created REAL, first_sent REAL, last_sent REAL, attempts INTEGER DEFAULT 0,
                size INTEGER, payload TEXT)""")
        self._con.commit()

    def add(self, event_id, payload):
        """버퍼에 넣고, 상한을 넘은 만큼 오래된 것을 버린다. 버린 개수를 돌려준다."""
        with self._lock:
            try:
                self._con.execute(
                    "INSERT INTO outbox (event_id, created, size, payload) VALUES (?,?,?,?)",
                    (event_id, time.time(), len(payload.encode()), payload))
            except sqlite3.IntegrityError:
                return 0                                   # 같은 event_id 는 한 번만 담는다
            n_drop = 0
            while True:
                n, total = self._con.execute("SELECT COUNT(*), COALESCE(SUM(size),0) FROM outbox").fetchone()
                if n <= 1 or (n <= self.max_events and total <= self.max_bytes):
                    break
                self._con.execute("DELETE FROM outbox WHERE seq=(SELECT MIN(seq) FROM outbox)")
                n_drop += 1
            self._con.commit()
            self.dropped += n_drop
            return n_drop

    def pending(self, retry_s, limit=20):
        """아직 안 보냈거나, 보낸 지 retry_s 가 지나도 ack 가 없는 것 (오래된 순)."""
        cutoff = time.time() - retry_s
        with self._lock:
            return self._con.execute(
                "SELECT event_id, payload FROM outbox WHERE last_sent IS NULL OR last_sent<=? "
                "ORDER BY seq LIMIT ?", (cutoff, limit)).fetchall()

    def mark_sent(self, event_id):
        now = time.time()
        with self._lock:
            self._con.execute(
                "UPDATE outbox SET last_sent=?, first_sent=COALESCE(first_sent,?), attempts=attempts+1 "
                "WHERE event_id=?", (now, now, event_id))
            self._con.commit()

    def ack(self, event_id):
        """ack 받은 이벤트를 지우고 기록용 정보를 돌려준다 (이미 없으면 None: 재전송 중복 ack)."""
        with self._lock:
            row = self._con.execute(
                "SELECT created, first_sent, attempts FROM outbox WHERE event_id=?", (event_id,)).fetchone()
            if row is None:
                return None
            self._con.execute("DELETE FROM outbox WHERE event_id=?", (event_id,))
            self._con.commit()
            return {"created": row[0], "first_sent": row[1], "attempts": row[2]}

    def count(self):
        with self._lock:
            return self._con.execute("SELECT COUNT(*) FROM outbox").fetchone()[0]

    def total_bytes(self):
        with self._lock:
            return self._con.execute("SELECT COALESCE(SUM(size),0) FROM outbox").fetchone()[0]

    def ids(self):
        with self._lock:
            return [r[0] for r in self._con.execute("SELECT event_id FROM outbox ORDER BY seq")]


# ---------------------------------------------------------------- 발행자
class EdgePublisher:
    def __init__(self, host, port=1883, device_id="jetson-01", db_path="edge_buffer.db",
                 username=None, password=None, retry_s=5.0, max_events=500,
                 max_bytes=50 * 1024 * 1024, ack_log="ack_log.csv", ca_certs=None, on_confirmed=None):
        self.host, self.port, self.device_id = host, port, device_id
        self.retry_s = retry_s
        self.on_confirmed = on_confirmed
        self.connected = False
        self.acked = 0
        self.outbox = Outbox(db_path, max_events, max_bytes)
        self._ack_log = Path(ack_log) if ack_log else None
        self._stop = threading.Event()
        self._wake = threading.Event()
        self._topic_ev = TOPIC_EVENTS.format(device=device_id)
        self._topic_ack = TOPIC_ACK.format(device=device_id)
        self._topic_st = TOPIC_STATUS.format(device=device_id)

        # clean_session=False + 고정 client_id: 재연결 사이에 브로커가 ack 를 모아 둔다
        self.client = mqtt.Client(mqtt.CallbackAPIVersion.VERSION2, client_id=f"safetylens-edge-{device_id}",
                                  clean_session=False, protocol=mqtt.MQTTv311)
        if username:
            self.client.username_pw_set(username, password)
        if ca_certs:
            self.client.tls_set(ca_certs=ca_certs)
        self.client.will_set(self._topic_st, "offline", qos=1, retain=True)   # 비정상 종료 시 브로커가 발행
        self.client.on_connect = self._on_connect
        self.client.on_disconnect = self._on_disconnect
        self.client.on_message = self._on_message
        self.client.reconnect_delay_set(min_delay=1, max_delay=30)

    # -- 수명 주기
    def start(self):
        self.client.connect_async(self.host, self.port, keepalive=30)
        self.client.loop_start()
        self._thread = threading.Thread(target=self._flush_loop, daemon=True)
        self._thread.start()

    def stop(self):
        self._stop.set()
        self._wake.set()
        if self.connected:
            info = self.client.publish(self._topic_st, "offline", qos=1, retain=True)
            try:
                info.wait_for_publish(timeout=2)       # 끊기 전에 offline 이 실제로 나가게 한다
            except Exception:
                pass
        self.client.disconnect()
        self.client.loop_stop()

    # -- 사용자가 부르는 함수
    def publish(self, event):
        """이벤트(dict)를 버퍼에 넣는다. 바로 보내는 게 아니라 '보낼 것으로 등록'이다. event_id 를 돌려준다."""
        payload = json.dumps(event, separators=(",", ":"))
        self.outbox.add(event["event_id"], payload)
        self._wake.set()
        return event["event_id"]

    def stats(self):
        return {"connected": self.connected, "queued": self.outbox.count(), "queued_bytes": self.outbox.total_bytes(),
                "acked": self.acked, "dropped": self.outbox.dropped}

    def wait_drained(self, timeout=30.0):
        """버퍼가 빌 때까지(모두 ack 받을 때까지) 기다린다. 비었으면 True."""
        end = time.time() + timeout
        while time.time() < end:
            if self.outbox.count() == 0:
                return True
            time.sleep(0.05)
        return self.outbox.count() == 0

    # -- paho 콜백 (네트워크 스레드)
    def _on_connect(self, client, userdata, flags, reason_code, properties=None):
        if not _rc_ok(reason_code):
            print(f"[edge-mqtt] 연결 실패: {reason_code}")
            return
        self.connected = True
        client.subscribe(self._topic_ack, qos=1)
        client.publish(self._topic_st, "online", qos=1, retain=True)
        print(f"[edge-mqtt] 연결됨 {self.host}:{self.port}, 버퍼 {self.outbox.count()}건")
        self._wake.set()

    def _on_disconnect(self, client, userdata, *args):
        self.connected = False
        print("[edge-mqtt] 연결 끊김 (이벤트는 버퍼에 쌓이고, 자동 재연결)")

    def _on_message(self, client, userdata, msg):
        if msg.topic != self._topic_ack:
            return
        try:
            ack = json.loads(msg.payload)
            event_id, status = ack["event_id"], ack.get("status", "stored")
        except (ValueError, KeyError, TypeError):
            return
        info = self.outbox.ack(event_id)
        if info is None:
            return                                  # 재전송 때문에 온 두 번째 ack
        now = time.time()
        self.acked += 1
        info.update(event_id=event_id, status=status, acked=now,
                    rtt_ms=(now - info["first_sent"]) * 1000 if info["first_sent"] else None,
                    e2e_ms=(now - info["created"]) * 1000)
        self._log(info)
        if status == "rejected":
            print(f"[edge-mqtt] 서버가 거부함 {event_id}: {ack.get('reason')}")
        if self.on_confirmed:
            try:
                self.on_confirmed(event_id, status, info)
            except Exception as e:
                print(f"[edge-mqtt] on_confirmed 오류: {e}")

    # -- 전송 스레드
    def _flush_loop(self):
        while not self._stop.is_set():
            self._wake.wait(timeout=1.0)
            self._wake.clear()
            if not self.connected:
                continue
            for event_id, payload in self.outbox.pending(self.retry_s):
                if not self.connected or self._stop.is_set():
                    break
                info = self.client.publish(self._topic_ev, payload, qos=1)
                if info.rc != mqtt.MQTT_ERR_SUCCESS:
                    break
                self.outbox.mark_sent(event_id)

    def _log(self, info):
        if not self._ack_log:
            return
        new = not self._ack_log.exists()
        with self._ack_log.open("a", newline="") as f:
            w = csv.writer(f)
            if new:
                w.writerow(["event_id", "created", "first_sent", "acked", "attempts", "status", "rtt_ms", "e2e_ms"])
            iso = lambda t: datetime.fromtimestamp(t, timezone.utc).isoformat(timespec="milliseconds") if t else ""
            w.writerow([info["event_id"], iso(info["created"]), iso(info["first_sent"]), iso(info["acked"]),
                        info["attempts"], info["status"],
                        f"{info['rtt_ms']:.1f}" if info["rtt_ms"] is not None else "", f"{info['e2e_ms']:.1f}"])


# ---------------------------------------------------------------- 시험용 실행
if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--host", required=True)
    ap.add_argument("--port", type=int, default=1883)
    ap.add_argument("--device", default="jetson-01")
    ap.add_argument("--user", default=None)
    ap.add_argument("--password", default=None)
    ap.add_argument("--n", type=int, default=5, help="보낼 가짜 이벤트 수")
    ap.add_argument("--interval", type=float, default=1.0, help="이벤트 사이 간격(초)")
    ap.add_argument("--frames", type=int, default=60, help="가짜 스켈레톤 프레임 수 (30fps 2초 = 60)")
    ap.add_argument("--max-events", type=int, default=500)
    ap.add_argument("--db", default="edge_buffer.db")
    a = ap.parse_args()

    pub = EdgePublisher(a.host, a.port, a.device, a.db, a.user, a.password, max_events=a.max_events,
                        on_confirmed=lambda i, s, info: print(f"  확인 {i[:8]} {s} rtt={info['rtt_ms']:.1f}ms "
                                                              f"생성~확인={info['e2e_ms']:.0f}ms 시도 {info['attempts']}"))
    pub.start()
    try:
        for i in range(a.n):
            ev = build_event("lighting fire", 0.87, round_skeleton(dummy_skeleton(a.frames)), a.device,
                             backend="dummy", latency_ms=7.4, duration_s=a.frames / 30)
            pub.publish(ev)
            print(f"[{i + 1}/{a.n}] 등록 {ev['event_id'][:8]}  {pub.stats()}")
            time.sleep(a.interval)
        ok = pub.wait_drained(timeout=60)
        print("모두 확인됨" if ok else "시간 초과: 아직 확인 못 받은 이벤트가 있음", pub.stats())
    finally:
        pub.stop()
