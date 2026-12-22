"""MQTT 로직 시험 (진짜 paho/브로커 없이): 가짜 paho 와 가짜 브로커를 끼워서 edge_mqtt.py, server_mqtt.py,
safetylens_store.py 의 동작(ack, 중복 제거, 오프라인 버퍼, 상한, 서버 다운 후 재전송)을 확인한다.

가짜 브로커는 MQTT 의 일부 동작만 흉내 낸다: 토픽 와일드카드(+), 지속 세션(clean_session=False)에서 오프라인
구독자에게 QoS 1 메시지 보관, retained, 연결이 끊길 때 will 발행. paho 의 실제 API 호환은 이 시험으로 확인되지 않는다.
"""
import json
import os
import queue
import sys
import tempfile
import threading
import time
import types
from pathlib import Path

# ---------------------------------------------------------------- 가짜 paho
class _RC:
    def __init__(self, v=0): self.v = v
    @property
    def is_failure(self): return self.v != 0

class _Msg:
    def __init__(self, topic, payload, qos=1): self.topic, self.payload, self.qos = topic, payload if isinstance(payload, bytes) else payload.encode(), qos

class _Info:
    def __init__(self, rc=0): self.rc = rc
    def wait_for_publish(self, timeout=None): return True

def _match(filt, topic):
    f, t = filt.split("/"), topic.split("/")
    if len(f) != len(t): return False
    return all(a == "+" or a == b for a, b in zip(f, t))

class Broker:
    def __init__(self):
        self.up = True
        self.clients = {}          # client_id -> client
        self.offline_q = {}        # client_id -> [Msg]  (지속 세션)
        self.retained = {}
        self.lock = threading.RLock()
        self.published = []        # (topic, payload) 전체 기록

    def route(self, msg, retain=False):
        with self.lock:
            self.published.append((msg.topic, msg.payload))
            if retain: self.retained[msg.topic] = msg
            for cid, c in self.clients.items():
                if any(_match(f, msg.topic) for f, _ in c._subs):
                    if c.connected: c._inbox.put(msg)
                    elif not c._clean: self.offline_q.setdefault(cid, []).append(msg)

    def stop(self):
        with self.lock:
            self.up = False
            for c in list(self.clients.values()):
                c._drop(unexpected=True)

    def start(self): self.up = True

BROKER = Broker()

class Client:
    def __init__(self, api=None, client_id="", clean_session=True, protocol=None):
        self.cid, self._clean = client_id, clean_session
        self.connected, self._subs, self._inbox = False, [], queue.Queue()
        self._will, self._thread, self._run, self._want = None, None, False, False
        self.on_connect = self.on_disconnect = self.on_message = None
        BROKER.clients[client_id] = self
    def username_pw_set(self, *a): pass
    def tls_set(self, *a, **k): pass
    def reconnect_delay_set(self, **k): pass
    def will_set(self, topic, payload, qos=0, retain=False): self._will = (topic, payload, qos, retain)
    def connect_async(self, host, port=1883, keepalive=60): self._want = True
    def loop_start(self):
        self._run = True
        self._thread = threading.Thread(target=self._loop, daemon=True); self._thread.start()
    def loop_stop(self): self._run = False
    def subscribe(self, topics, qos=0):
        lst = topics if isinstance(topics, list) else [(topics, qos)]
        self._subs.extend([t for t in lst if t not in self._subs])
        with BROKER.lock:
            for f, _ in lst:
                for t, m in list(BROKER.retained.items()):
                    if _match(f, t): self._inbox.put(m)
    def publish(self, topic, payload, qos=0, retain=False):
        if not (self.connected and BROKER.up): return _Info(4)
        BROKER.route(_Msg(topic, payload, qos), retain)
        return _Info(0)
    def disconnect(self):
        self._want = False
        self._drop(unexpected=False)
    def _drop(self, unexpected):
        if self.connected:
            self.connected = False
            if unexpected and self._will:
                t, p, q, r = self._will
                BROKER.route(_Msg(t, p, q), r) if BROKER.up else None
            if self.on_disconnect: self.on_disconnect(self, None, {}, _RC(0), None)
    def _loop(self):
        while self._run:
            if self._want and BROKER.up and not self.connected:
                self.connected = True
                with BROKER.lock:
                    q = BROKER.offline_q.pop(self.cid, [])
                for m in q: self._inbox.put(m)
                if self.on_connect: self.on_connect(self, None, {}, _RC(0), None)
            try:
                m = self._inbox.get(timeout=0.02)
            except queue.Empty:
                continue
            if self.connected and self.on_message: self.on_message(self, None, m)

paho = types.ModuleType("paho"); paho_mqtt = types.ModuleType("paho.mqtt"); cl = types.ModuleType("paho.mqtt.client")
cl.Client = Client; cl.MQTTv311 = 4; cl.MQTT_ERR_SUCCESS = 0
cl.CallbackAPIVersion = types.SimpleNamespace(VERSION2=2)
paho.mqtt = paho_mqtt; paho_mqtt.client = cl
sys.modules.update({"paho": paho, "paho.mqtt": paho_mqtt, "paho.mqtt.client": cl})

# ---------------------------------------------------------------- 시험 준비
sys.path.insert(0, str(Path(__file__).resolve().parent))
TMP = Path(tempfile.mkdtemp())
os.environ["SAFETYLENS_DB"] = str(TMP / "server.db")
os.environ["SAFETYLENS_KEEP"] = "10"
import safetylens_store as store            # noqa: E402
import edge_mqtt, server_mqtt                # noqa: E402
from edge_sender import build_event, dummy_skeleton  # noqa: E402

def fresh(name):
    """시험마다 새 서버 DB, 새 버퍼, 새 브로커 상태"""
    global BROKER
    for c in list(BROKER.clients.values()): c._run = False
    BROKER.clients.clear(); BROKER.offline_q.clear(); BROKER.retained.clear(); BROKER.published.clear(); BROKER.up = True
    store.DB_PATH = str(TMP / f"{name}_server.db"); store.init_db(store.DB_PATH)
    return str(TMP / f"{name}_edge.db"), str(TMP / f"{name}_ack.csv")

def server(keep=10, db=None):
    path = db or store.DB_PATH
    s = server_mqtt.MqttIngest("fake", store=lambda ev: store.store_event(ev, db_path=path, keep=keep))
    s.start(); return s

def edge(dbp, ackp, **kw):
    p = edge_mqtt.EdgePublisher("fake", db_path=dbp, ack_log=ackp, retry_s=kw.pop("retry_s", 0.6), **kw)
    p.start(); return p

def ev(i=0, frames=3):
    return build_event("lighting fire", 0.9, edge_mqtt.round_skeleton(dummy_skeleton(frames)), duration_s=2.0)

def rows(path=None):
    with store.db(path or store.DB_PATH) as con:
        return con.execute("SELECT event_id FROM events ORDER BY rowid").fetchall()

def wait(cond, t=6.0):
    end = time.time() + t
    while time.time() < end:
        if cond(): return True
        time.sleep(0.02)
    return cond()

passed = []
def check(name, cond, extra=""):
    print(("PASS " if cond else "FAIL ") + name + (f"  {extra}" if extra else ""))
    passed.append(cond)

# ---------------------------------------------------------------- 시험들
# T1 정상: 3건 -> 저장 3건, ack 로 버퍼 비움, 로그 3줄
d, a = fresh("t1"); s = server(); e = edge(d, a)
assert wait(lambda: e.connected and s.connected)
ids = [e.publish(ev()) for _ in range(3)]
check("T1 버퍼가 ack 후 비워짐", e.wait_drained(5), str(e.stats()))
check("T1 서버에 3건 저장(보낸 순서)", [r[0] for r in rows()] == ids)
check("T1 ack 로그 3줄", len(Path(a).read_text().strip().splitlines()) == 4)
check("T1 서버 통계", s.stats["stored"] == 3 and s.stats["duplicate"] == 0, str(s.stats))
check("T1 장치 상태 online", s.devices.get("jetson-01", {}).get("status") == "online", str(s.devices))
e.stop(); s.stop()

# T2 중복: 같은 payload 를 두 번 보내도 한 번만 저장, 두 번째도 ack(duplicate)
d, a = fresh("t2"); s = server(); raw = Client(client_id="raw", clean_session=True); raw.connect_async("x"); raw.loop_start()
got = []; raw.on_message = lambda c, u, m: got.append(json.loads(m.payload)); raw.subscribe("safetylens/jetson-01/ack", 1)
assert wait(lambda: raw.connected and s.connected)
x = ev(); raw.publish("safetylens/jetson-01/events", json.dumps(x), 1); raw.publish("safetylens/jetson-01/events", json.dumps(x), 1)
wait(lambda: len(got) == 2)
check("T2 중복은 1건만 저장", len(rows()) == 1)
check("T2 ack 상태 stored, duplicate", [g["status"] for g in got] == ["stored", "duplicate"], str(got))
s.stop(); raw.disconnect()

# T3 브로커 다운 중 등록 -> 버퍼 보관 -> 복구 후 순서대로 전송
d, a = fresh("t3"); s = server(); e = edge(d, a)
assert wait(lambda: e.connected and s.connected)
BROKER.stop(); assert wait(lambda: not e.connected and not s.connected)
ids = [e.publish(ev()) for _ in range(5)]
time.sleep(0.3)
check("T3 오프라인 동안 버퍼에 5건", e.outbox.count() == 5 and len(rows()) == 0, str(e.stats()))
t0 = time.time(); BROKER.start()
check("T3 재연결 후 모두 ack", e.wait_drained(8), str(e.stats()))
print(f"     복구 후 비우는 데 {time.time() - t0:.2f}초")
check("T3 서버에 오래된 순서대로 5건", [r[0] for r in rows()] == ids)
e.stop(); s.stop()

# T4 서버만 다운: 브로커는 메시지를 받지만 ack 가 없음 -> 재전송 -> 서버 복귀 후 중복 제거
d, a = fresh("t4"); s = server(); e = edge(d, a, retry_s=0.4)
assert wait(lambda: e.connected and s.connected)
s.stop(); assert wait(lambda: not s.connected)
ids = [e.publish(ev()) for _ in range(3)]
time.sleep(1.5)                                    # 재전송이 몇 번 일어나게 둔다
check("T4 서버 다운 중 ack 없어 버퍼에 유지", e.outbox.count() == 3 and len(rows()) == 0)
sent = sum(1 for t, p in BROKER.published if t.endswith("/events"))
check("T4 재전송이 일어남(브로커가 받은 이벤트 메시지 > 3)", sent > 3, f"{sent}건")
s2 = server(); check("T4 서버 복귀 후 버퍼 비워짐", e.wait_drained(6), str(e.stats()))
check("T4 저장은 3건 한 번씩", sorted(r[0] for r in rows()) == sorted(ids) and len(rows()) == 3, f"{len(rows())}건")
check("T4 중복 수신은 duplicate 로 처리", s2.stats["duplicate"] >= 1, str(s2.stats))
e.stop(); s2.stop()

# T5 버퍼 상한: max_events=3 에 5건 -> 가장 오래된 2건을 버림
d, a = fresh("t5"); s = server(); e = edge(d, a, max_events=3)
assert wait(lambda: e.connected); BROKER.stop(); assert wait(lambda: not e.connected)
ids = [e.publish(ev()) for _ in range(5)]
check("T5 상한 3건 유지, 2건 버림", e.outbox.count() == 3 and e.outbox.dropped == 2, str(e.stats()))
check("T5 남은 것은 최신 3건", e.outbox.ids() == ids[2:])
BROKER.start(); e.wait_drained(6)
check("T5 복구 후 최신 3건만 도착", [r[0] for r in rows()] == ids[2:])
e.stop(); s.stop()

# T6 잘못된 형식: 관절점이 10개뿐 -> rejected ack, 엣지는 버퍼에서 제거(재전송 안 함)
d, a = fresh("t6"); s = server(); e = edge(d, a)
assert wait(lambda: e.connected and s.connected)
bad = ev(); bad["skeleton"] = [bad["skeleton"][0][:10]]
e.publish(bad); e.wait_drained(5)
check("T6 거부되어 저장 0건, 버퍼 비움", len(rows()) == 0 and e.outbox.count() == 0, str(s.stats))
check("T6 rejected 통계와 로그", s.stats["rejected"] == 1 and "rejected" in Path(a).read_text())
e.stop(); s.stop()

# T7 서버 보관 개수(keep=2): 4건 -> 최신 2건, 지워진 이벤트가 재전송돼도 새로 저장되지 않음
d, a = fresh("t7"); s = server(keep=2); e = edge(d, a)
assert wait(lambda: e.connected and s.connected)
ids = [e.publish(ev()) for _ in range(4)]; e.wait_drained(5)
check("T7 최신 2건만 보관", [r[0] for r in rows()] == ids[2:])
old = ev(); old["event_id"] = ids[0]
with store.db() as con:
    pass
res = store.store_event(store.Event(**old), db_path=store.DB_PATH, keep=2)
check("T7 이미 지워진 id 가 다시 와도 duplicate", res == "duplicate" and len(rows()) == 2, res)
e.stop(); s.stop()

# T8 on_confirmed 콜백, 정상 종료 시 offline 상태 발행, 비정상 종료 시 will
d, a = fresh("t8"); s = server(); seen = []
e = edge(d, a, on_confirmed=lambda i, st, info: seen.append((i, st)))
assert wait(lambda: e.connected and s.connected)
i = e.publish(ev()); e.wait_drained(5); time.sleep(0.1)
check("T8 on_confirmed 호출", seen == [(i, "stored")], str(seen))
e.stop(); time.sleep(0.3)
check("T8 정상 종료 시 offline 발행", s.devices["jetson-01"]["status"] == "offline", str(s.devices))
s.stop()

# T9 단절 시험 기록: 끊김 횟수/시간, 버려진 id, 서버 수신 기록
d, a = fresh("t9"); recv = str(TMP / "t9_recv.csv")
s = server_mqtt.MqttIngest("fake", store=lambda ev: store.store_event(ev, db_path=store.DB_PATH, keep=0), recv_log=recv)
s.start(); e = edge(d, a, max_events=2)
assert wait(lambda: e.connected and s.connected)
first = e.publish(ev()); e.wait_drained(5)
BROKER.stop(); assert wait(lambda: not e.connected)
ids = [e.publish(ev()) for _ in range(4)]; time.sleep(0.5)
BROKER.start(); e.wait_drained(8)
sm = e.summary(5)
check("T9 끊김 1회, 끊긴 시간 기록", e.disconnects == 1 and sm["offline_s"] > 0.3, f"{sm['disconnects']}회 {sm['offline_s']}s")
check("T9 상한 2 -> 4건 중 2건 버림, 버린 id 기록", sm["dropped"] == 2 and e.outbox.dropped_ids == ids[:2], sm["dropped_ids"])
check("T9 요약: 보냄 5, 확인 3, 남은 0", sm["generated"] == 5 and sm["acked"] == 3 and sm["remaining"] == 0, str(sm))
lines = Path(recv).read_text().strip().splitlines()
check("T9 서버 수신 기록 3줄(+머리글)", len(lines) == 4 and all(",stored," in l for l in lines[1:]), str(len(lines)))
e.stop(); s.stop()

# T10 edge_mqtt.py 실행부(--run) + summarize_outage.py 끝까지: 단절 중 등록이 상한을 넘기면 lost == dropped
import runpy
d, a = fresh("t10"); recv = str(TMP / "t10_recv.csv"); cwd = os.getcwd(); os.chdir(TMP)
s = server_mqtt.MqttIngest("fake", store=lambda ev: store.store_event(ev, db_path=store.DB_PATH, keep=0), recv_log=recv)
s.start(); assert wait(lambda: s.connected)
threading.Timer(0.5, BROKER.stop).start(); threading.Timer(1.6, BROKER.start).start()
sys.argv = ["edge_mqtt.py", "--host", "fake", "--n", "8", "--interval", "0.3", "--max-events", "2",
            "--run", "D1", "--outage-s", "1.1", "--drain-timeout", "8"]
runpy.run_path(str(Path(__file__).resolve().parent / "edge_mqtt.py"), run_name="__main__")
check("T10 --run 이 요약 파일과 ack 로그를 만듦", Path("outage_summary.csv").exists() and Path("ack_log_D1.csv").exists())
sys.argv = ["summarize_outage.py", "--edge", "outage_summary.csv", "--server", recv, "--out", "outage_results.csv"]
runpy.run_path(str(Path(__file__).resolve().parent / "summarize_outage.py"), run_name="__main__")
res = list(__import__("csv").DictReader(open("outage_results.csv")))[0]
check("T10 집계: 만든 8, lost == dropped_edge, 일치 OK", res["generated"] == "8" and res["consistent"] == "OK"
      and int(res["lost"]) == int(res["dropped_edge"]) > 0, str(res))
s.stop(); os.chdir(cwd)

print(f"\n{sum(passed)}/{len(passed)} 통과")
sys.exit(0 if all(passed) else 1)
