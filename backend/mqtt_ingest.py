# backend/mqtt_ingest.py
"""엣지가 보낸 이벤트를 MQTT로 받아 Postgres에 저장하고 ack를 돌려준다."""
import json
import threading
from datetime import datetime, timezone
from typing import List, Optional

import paho.mqtt.client as mqtt
from pydantic import BaseModel, Field

from db import save_event

TOPIC_EVENTS = "safetylens/+/events"
TOPIC_STATUS = "safetylens/+/status"
TOPIC_ACK = "safetylens/{device}/ack"
N_LANDMARKS = 33


class Event(BaseModel):
    event_id: str = Field(min_length=1, max_length=64)
    device_id: str = Field(min_length=1, max_length=64)
    timestamp: str
    label: str
    confidence: float = Field(ge=0, le=1)
    backend: str = ""
    latency_ms: Optional[float] = None
    duration_s: Optional[float] = Field(default=None, ge=0)
    skeleton: List[List[List[float]]] = []


def check_skeleton(skeleton):
    for i, frame in enumerate(skeleton):
        if len(frame) != N_LANDMARKS or any(len(p) != 4 for p in frame):
            raise ValueError(f"frame {i}: expected {N_LANDMARKS} landmarks x [x,y,z,visibility]")


def store_pg(ev: Event) -> str:
    check_skeleton(ev.skeleton)
    d = ev.model_dump()
    d["detected_at"] = d.pop("timestamp")
    return save_event(d)  # 'stored' 또는 'duplicate'


def _rc_ok(rc):
    f = getattr(rc, "is_failure", None)
    if f is not None:
        return not (f() if callable(f) else f)
    return rc == 0


class MqttIngest:
    def __init__(self, host, port=1883, username=None, password=None,
                 client_id="safetylens-server"):
        self.host, self.port = host, port
        self.connected = False
        self.devices = {}
        self.stats = {"received": 0, "stored": 0, "duplicate": 0, "rejected": 0, "store_error": 0}
        self._lock = threading.Lock()
        # clean_session=False: 서버가 꺼져 있던 동안의 QoS 1 메시지를 브로커가 보관했다가 전달한다
        self.client = mqtt.Client(mqtt.CallbackAPIVersion.VERSION2, client_id=client_id,
                                  clean_session=False, protocol=mqtt.MQTTv311)
        if username:
            self.client.username_pw_set(username, password)
        self.client.on_connect = self._on_connect
        self.client.on_disconnect = self._on_disconnect
        self.client.on_message = self._on_message
        self.client.reconnect_delay_set(min_delay=1, max_delay=30)

    def start(self):
        self.client.connect_async(self.host, self.port, keepalive=30)
        self.client.loop_start()

    def stop(self):
        self.client.disconnect()
        self.client.loop_stop()

    def _on_connect(self, client, userdata, flags, reason_code, properties=None):
        if not _rc_ok(reason_code):
            print(f"[mqtt] connect failed: {reason_code}")
            return
        self.connected = True
        client.subscribe([(TOPIC_EVENTS, 1), (TOPIC_STATUS, 1)])
        print(f"[mqtt] connected {self.host}:{self.port}")

    def _on_disconnect(self, client, userdata, *args):
        self.connected = False
        print("[mqtt] disconnected (auto reconnect)")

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
                raise ValueError(f"topic device ({device}) != device_id ({ev.device_id})")
            status = store_pg(ev)
        except (ValueError, TypeError) as e:
            status, reason = "rejected", str(e)[:200]
        except Exception as e:  # 일시적 저장 오류: ack를 보내지 않아 엣지가 재전송한다
            with self._lock:
                self.stats["store_error"] += 1
            print(f"[mqtt] store error, no ack: {type(e).__name__}: {e}")
            return
        with self._lock:
            self.stats[status] += 1
        if event_id is None:
            print(f"[mqtt] missing event_id, cannot ack: {reason}")
            return
        ack = {"event_id": event_id, "status": status,
               "t_server": datetime.now(timezone.utc).isoformat(timespec="milliseconds")}
        if reason:
            ack["reason"] = reason
        self.client.publish(TOPIC_ACK.format(device=device), json.dumps(ack), qos=1)