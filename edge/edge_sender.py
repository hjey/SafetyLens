"""엣지 쪽 전송 코드. 표준 라이브러리만 쓰므로 Jetson에 추가 설치가 필요 없다.

테스트 (가짜 이벤트 보내기):
    python3 edge_sender.py --url http://<서버IP>:8000 [--token 값] [--label "lighting fire"]

나중에 파이프라인에서는 build_event() 로 이벤트를 만들고 send_event() 로 보낸다.
"""
import argparse
import json
import urllib.error
import urllib.request
import uuid
from datetime import datetime, timezone


def build_event(label, confidence, skeleton, device_id="jetson-01",
                backend="", latency_ms=None, duration_s=None):
    return {
        "event_id": uuid.uuid4().hex,
        "device_id": device_id,
        "timestamp": datetime.now(timezone.utc).astimezone().isoformat(timespec="seconds"),
        "label": label,
        "confidence": confidence,
        "backend": backend,
        "latency_ms": latency_ms,
        "duration_s": duration_s,          # 클립 길이(초), 모르면 None
        "skeleton": skeleton,
    }


def send_event(base_url, event, token=None, timeout=5):
    req = urllib.request.Request(
        base_url.rstrip("/") + "/events",
        data=json.dumps(event).encode(),
        headers={"Content-Type": "application/json", **({"X-Token": token} if token else {})},
        method="POST",
    )
    try:
        with urllib.request.urlopen(req, timeout=timeout) as r:
            return r.status, json.loads(r.read())
    except urllib.error.HTTPError as e:
        return e.code, e.read().decode(errors="ignore")


def dummy_skeleton(n_frames=3):
    """테스트용 서 있는 사람 모양 (관절점 33개). 프레임마다 오른손을 조금씩 든다."""
    base = {
        0: (.5, .15), 1: (.49, .14), 2: (.48, .14), 3: (.47, .14), 4: (.51, .14), 5: (.52, .14),
        6: (.53, .14), 7: (.45, .16), 8: (.55, .16), 9: (.49, .18), 10: (.51, .18),
        11: (.58, .30), 12: (.42, .30), 13: (.65, .45), 14: (.35, .45), 15: (.68, .60),
        16: (.32, .60), 17: (.69, .63), 18: (.31, .63), 19: (.69, .62), 20: (.31, .62),
        21: (.67, .62), 22: (.33, .62), 23: (.55, .60), 24: (.45, .60), 25: (.56, .78),
        26: (.44, .78), 27: (.56, .95), 28: (.44, .95), 29: (.57, .97), 30: (.43, .97),
        31: (.59, .98), 32: (.41, .98),
    }
    frames = []
    for f in range(n_frames):
        rise = 0.12 * f
        frame = []
        for i in range(33):
            x, y = base[i]
            if i in (14, 16, 18, 20, 22):  # 한쪽 팔을 위로
                y -= rise
            frame.append([x, y, 0.0, 0.99])
        frames.append(frame)
    return frames


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--url", required=True)
    ap.add_argument("--token", default=None)
    ap.add_argument("--label", default="lighting fire")
    a = ap.parse_args()
    ev = build_event(a.label, 0.87, dummy_skeleton(), backend="dummy", latency_ms=7.3)
    print(send_event(a.url, ev, a.token))
