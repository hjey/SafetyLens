"""서버 쪽 MQTT 구독자. 엣지가 보낸 이벤트를 받아 저장하고, 저장했다는 확인(ack)을 엣지에 돌려보낸다.

토픽 (장치마다 device_id 가 들어간다):
    safetylens/<device>/events   엣지 -> 서버   이벤트 JSON (QoS 1)
    safetylens/<device>/ack      서버 -> 엣지   {"event_id", "status": stored|duplicate|rejected, ...} (QoS 1)
    safetylens/<device>/status   엣지 -> 서버   "online" / "offline" (retained, 비정상 종료 시 브로커가 offline 발행)

확인(ack)을 따로 두는 이유: QoS 1 의 PUBACK 은 '브로커가 받았다'일 뿐 '서버가 저장했다'가 아니다.
엣지는 이 ack 를 받아야 버퍼에서 지우므로, 서버가 꺼져 있었거나 저장에 실패하면 엣지가 다시 보낸다(중복은 event_id 로 걸러짐).

단독 실행(저장 + 수신만 확인):  python3 server_mqtt.py --host localhost
paho-mqtt 2.x 필요:            pip install "paho-mqtt>=2.0"
"""
import argparse
import json
import threading
import time
from datetime import datetime, timezone

import paho.mqtt.client as mqtt

from safetylens_store import Event, store_event

TOPIC_EVENTS = "safetylens/+/events"
TOPIC_STATUS = "safetylens/+/status"
TOPIC_ACK = "safetylens/{device}/ack"


def _rc_ok(rc):
    """paho 2.x 의 ReasonCode / 1.x 의 정수 둘 다 다룬다."""
    f = getattr(rc, "is_failure", None)
    if f is not None:
        return not (f() if callable(f) else f)
    return rc == 0


class MqttIngest:
    def __init__(self, host, port=1883, username=None, password=None,
                 client_id="safetylens-server", store=store_event, ca_certs=None):
        self.host, self.port = host, port
        self.store = store
        self.connected = False
        self.devices = {}                        # device_id -> {"status", "at"}
        self.stats = {"received": 0, "stored": 0, "duplicate": 0, "rejected": 0, "store_error": 0}
        self._lock = threading.Lock()
        # clean_session=False: 서버가 꺼져 있는 동안 도착한 QoS 1 메시지를 브로커가 모아 두었다가 다시 켜지면 전달한다
        self.client = mqtt.Client(mqtt.CallbackAPIVersion.VERSION2, client_id=client_id,
                                  clean_session=False, protocol=mqtt.MQTTv311)
        if username:
            self.client.username_pw_set(username, password)
        if ca_certs:
            self.client.tls_set(ca_certs=ca_certs)
        self.client.on_connect = self._on_connect
        self.client.on_disconnect = self._on_disconnect
        self.client.on_message = self._on_message
        self.client.reconnect_delay_set(min_delay=1, max_delay=30)

    # -- 수명 주기
    def start(self):
        self.client.connect_async(self.host, self.port, keepalive=30)
        self.client.loop_start()

    def stop(self):
        self.client.disconnect()
        self.client.loop_stop()

    # -- 콜백 (paho 네트워크 스레드에서 불린다)
    def _on_connect(self, client, userdata, flags, reason_code, properties=None):
        if not _rc_ok(reason_code):
            print(f"[server-mqtt] 연결 실패: {reason_code}")
            return
        self.connected = True
        client.subscribe([(TOPIC_EVENTS, 1), (TOPIC_STATUS, 1)])   # 재연결 때마다 다시 구독
        print(f"[server-mqtt] 연결됨 {self.host}:{self.port}")

    def _on_disconnect(self, client, userdata, *args):
        self.connected = False
        print("[server-mqtt] 연결 끊김 (자동 재연결)")

    def _on_message(self, client, userdata, msg):
        parts = msg.topic.split("/")
        if len(parts) != 3 or parts[0] != "safetylens":
            return
        device, kind = parts[1], parts[2]
        if kind == "status":
            self.devices[device] = {"status": msg.payload.decode(errors="ignore"),
                                    "at": datetime.now(timezone.utc).isoformat(timespec="seconds")}
        elif kind == "events":
            self._handle_event(device, msg.payload)

    def _handle_event(self, device, payload):
        with self._lock:
            self.stats["received"] += 1
        event_id, reason, status = None, None, None
        try:
            data = json.loads(payload)
            event_id = data.get("event_id") if isinstance(data, dict) else None
            ev = Event(**data)
            if ev.device_id != device:
                raise ValueError(f"토픽의 장치({device})와 이벤트의 device_id({ev.device_id})가 다릅니다")
            status = self.store(ev)
        except (ValueError, TypeError) as e:       # JSON 오류, 형식 오류 (pydantic 의 검증 오류도 ValueError)
            status, reason = "rejected", str(e)[:200]
        except Exception as e:                      # 저장 중 일시 오류 -> ack 를 보내지 않아 엣지가 다시 보낸다
            with self._lock:
                self.stats["store_error"] += 1
            print(f"[server-mqtt] 저장 오류, ack 생략: {type(e).__name__}: {e}")
            return
        with self._lock:
            self.stats[status] += 1
        if event_id is None:
            print(f"[server-mqtt] event_id 없음, ack 불가: {reason}")
            return
        ack = {"event_id": event_id, "status": status,
               "t_server": datetime.now(timezone.utc).isoformat(timespec="milliseconds")}
        if reason:
            ack["reason"] = reason
        self.client.publish(TOPIC_ACK.format(device=device), json.dumps(ack), qos=1)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--host", default="localhost")
    ap.add_argument("--port", type=int, default=1883)
    ap.add_argument("--user", default=None)
    ap.add_argument("--password", default=None)
    a = ap.parse_args()
    ing = MqttIngest(a.host, a.port, a.user, a.password)
    ing.start()
    try:
        while True:
            time.sleep(5)
            print(f"[server-mqtt] 통계 {ing.stats}  장치 {ing.devices}")
    except KeyboardInterrupt:
        ing.stop()
