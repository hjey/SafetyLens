"""카메라 → 감지 → 클립 저장 → 스켈레톤 → MQTT 전송 → 확인 후 클립 삭제. (Jetson에서 실행)

실행 (eval_clips.py, trt_check.py, edge_mqtt.py, edge_sender.py, kinetics_600_labels.txt 가 같은 폴더에):
    # 서버 없이 카메라와 감지, 스켈레톤까지만 확인 (전송은 흉내만 냄)
    python3 edge_live.py --source 0 --backend trt --engine movinet_a0_fp16.engine --dry-run
    # 실제 전송 (맥에서 server_mqtt.py 와 브로커가 켜져 있어야 함)
    python3 edge_live.py --source 0 --backend trt --engine movinet_a0_fp16.engine --host 192.168.45.94
    # 녹화한 영상으로 시험 (영상 안의 시간으로 계산하므로 카메라 없이도 같은 규칙이 돈다)
    python3 edge_live.py --source clips/fire_101.mov --backend onnx --dry-run

규칙: 2초 구간을 0.5초씩 밀며 p(lighting fire) 를 구하고, θ 이상이 연속 N번이면 이벤트. 이벤트 뒤 쿨다운 동안은 새 이벤트 없음.
      θ, N 은 5.5절에서 고정한 값을 넣는다 (기본 0.05, 1).
데이터 수명 (README 2.3절):
    - 카메라 프레임은 메모리에만 있다 (최근 pre-s 초). 감지되면 그 구간 + post-s 초만 mp4 로 저장한다.
    - 저장한 클립에서 MediaPipe Pose 로 스켈레톤을 뽑아 이벤트에 담는다. 영상은 전송하지 않는다.
    - 서버 확인(ack)을 받은 뒤 --keep-s (기본 600초) 가 지나면 클립을 지운다.
    - 시작할 때 --clips 폴더에 남은 영상은 전부 지운다.
기록: live_windows.csv (구간별 p), live_events.csv (이벤트별 요약), ack_log_live.csv (전송 확인, edge_mqtt 가 씀)
"""
import argparse
import collections
import csv
import queue
import threading
import time
from datetime import datetime
from pathlib import Path

import cv2
import numpy as np

import eval_clips as E
from edge_sender import build_event

VIDEO_EXT = {".mp4", ".mov", ".avi", ".mkv"}


def round_skeleton(sk, nd=4):
    return [[[round(v, nd) for v in p] for p in fr] for fr in sk]


# ---------------------------------------------------------------- 전송 (시험용 대체)
class DryPublisher:
    """서버 없이 시험할 때: 등록하면 ack_delay_s 뒤에 확인된 것으로 친다."""

    def __init__(self, on_confirmed, ack_delay_s=1.0):
        self.on_confirmed, self.delay = on_confirmed, ack_delay_s
        self.outbox = type("O", (), {"dropped_ids": []})()
        self.sent = 0

    def start(self):
        pass

    def publish(self, ev):
        self.sent += 1
        size = len(str(ev["skeleton"]))
        print(f"[dry-run] 이벤트 {ev['event_id'][:8]} 스켈레톤 {len(ev['skeleton'])}프레임 (약 {size/1024:.0f} KB 글자수)")
        threading.Timer(self.delay, lambda: self.on_confirmed(ev["event_id"], "stored", {})).start()
        return ev["event_id"]

    def wait_drained(self, timeout=0):
        return True

    def stop(self):
        pass


# ---------------------------------------------------------------- 본체
class Live:
    def __init__(self, run, target, a, pose_factory, publisher_factory):
        self.run, self.target, self.a = run, target, a
        self.pose_factory = pose_factory
        self.clips = Path(a.clips)
        self.clips.mkdir(exist_ok=True)
        self.delete_at = {}                    # 클립 경로 -> 지울 시각 (벽시계)
        self.clip_of = {}                      # event_id -> 클립 경로
        self.lock = threading.Lock()
        self.q = queue.Queue()
        self.stop_ev = threading.Event()
        self._dropped_seen = 0
        self.pub = publisher_factory(self.on_confirmed)
        self.n_events = 0
        self.n_marks = 0

    # 시작 시 정리
    def purge_leftovers(self):
        n = 0
        for p in self.clips.iterdir():
            if p.suffix.lower() in VIDEO_EXT:
                p.unlink()
                n += 1
        print(f"[live] 시작 시 남은 클립 {n}개 삭제")

    # 확인(ack) 콜백: 지금부터 keep_s 뒤에 클립을 지운다
    def on_confirmed(self, event_id, status, info):
        with self.lock:
            path = self.clip_of.pop(event_id, None)
            if path is not None:
                self.delete_at[path] = time.time() + self.a.keep_s
        if path is not None:
            print(f"[live] 확인 {event_id[:8]} ({status}) → 클립 {Path(path).name} 은 {self.a.keep_s:.0f}초 뒤 삭제")

    def janitor(self):
        while not self.stop_ev.is_set():
            time.sleep(1.0)
            # 상한 때문에 버퍼에서 버려진 이벤트의 클립도 같은 규칙으로 삭제 예약
            ids = list(getattr(self.pub.outbox, "dropped_ids", []))
            with self.lock:
                for i in ids[self._dropped_seen:]:
                    p = self.clip_of.pop(i, None)
                    if p is not None:
                        self.delete_at[p] = time.time() + self.a.keep_s
                self._dropped_seen = len(ids)
                due = [p for p, t in self.delete_at.items() if t <= time.time()]
                for p in due:
                    self.delete_at.pop(p)
            for p in due:
                try:
                    Path(p).unlink()
                    print(f"[live] 클립 삭제 {Path(p).name}")
                except FileNotFoundError:
                    pass

    # 클립 저장 → 스켈레톤 → 이벤트 등록 (별도 스레드)
    def finalizer(self):
        pose = self.pose_factory()
        while not (self.stop_ev.is_set() and self.q.empty()):
            try:
                item = self.q.get(timeout=0.5)
            except queue.Empty:
                continue
            frames, meta = item
            t0 = time.time()
            dur = frames[-1][0] - frames[0][0]
            fps = (len(frames) - 1) / dur if dur > 0 else 30.0
            eid_stub = meta["stub"]
            path = self.clips / f"{eid_stub}.mp4"
            h, w = frames[0][1].shape[:2]
            vw = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"mp4v"), fps, (w, h))
            for _, fr in frames:
                vw.write(fr)
            vw.release()
            # 저장한 클립에서 스켈레톤: 초당 sk_fps 프레임 (못 찾은 프레임은 넣지 않는다)
            stride = max(1, int(round(fps / self.a.sk_fps)))
            sk, n_try = [], 0
            cap = cv2.VideoCapture(str(path))
            i = -1
            while True:
                ok, fr = cap.read()
                if not ok:
                    break
                i += 1
                if i % stride:
                    continue
                n_try += 1
                res = pose.process(cv2.cvtColor(fr, cv2.COLOR_BGR2RGB))
                if res.pose_landmarks:
                    sk.append([[lm.x, lm.y, lm.z, lm.visibility] for lm in res.pose_landmarks.landmark])
            cap.release()
            ev = build_event("lighting fire", round(meta["p"], 4), round_skeleton(sk), self.a.device,
                             backend=self.a.backend, latency_ms=round(meta["lat_ms"], 2), duration_s=round(dur, 2))
            with self.lock:
                self.clip_of[ev["event_id"]] = str(path)
            self.pub.publish(ev)
            self.n_events += 1
            rate = len(sk) / n_try if n_try else 0.0
            print(f"[live] 이벤트 {ev['event_id'][:8]}: 클립 {dur:.1f}초 {fps:.1f}fps, 스켈레톤 {len(sk)}/{n_try}프레임 "
                  f"(검출률 {rate:.0%}), 후처리 {time.time()-t0:.1f}초")
            self._log_event(ev, meta, len(sk), n_try, time.time() - t0)

    def _log_event(self, ev, meta, n_sk, n_try, proc_s):
        p = Path(self.a.events_log)
        new = not p.exists()
        with p.open("a", newline="") as f:
            w = csv.writer(f)
            if new:
                w.writerow(["event_id", "time", "p_max", "run_windows", "clip_s", "skeleton_frames", "tried_frames", "post_s"])
            w.writerow([ev["event_id"], ev["timestamp"], f"{meta['p']:.4f}", meta["run"], ev["duration_s"], n_sk, n_try, f"{proc_s:.1f}"])

    # ---- 메인 루프
    def loop(self, cap, is_file, src_fps):
        a = self.a
        win = collections.deque()              # (t, 172x172 RGB) 최근 span 초
        pre = collections.deque()              # (t, 저장용 BGR) 최근 pre_s 초
        wlog = open(a.windows_log, "w", newline="")
        ww = csv.writer(wlog)
        ww.writerow(["t_s", "p_lighting_fire", "latency_ms"])
        t_next = None
        run_len, last_alarm = 0, -1e18
        rec, rec_until, meta = None, None, None
        idx, t0 = 0, time.monotonic()
        try:
            while not self.stop_ev.is_set():
                ok, fr = cap.read()
                if not ok:
                    break
                t = idx / src_fps if is_file else time.monotonic() - t0
                idx += 1
                small = cv2.cvtColor(cv2.resize(fr, (E.SIZE, E.SIZE)), cv2.COLOR_BGR2RGB)
                save = cv2.resize(fr, (a.save_w, int(fr.shape[0] * a.save_w / fr.shape[1])))
                win.append((t, small))
                pre.append((t, save))
                while win and t - win[0][0] > a.span + 0.5:
                    win.popleft()
                while pre and t - pre[0][0] > a.pre_s:
                    pre.popleft()
                if rec is not None:
                    rec.append((t, save))
                    if t >= rec_until:
                        self.q.put((rec, meta))
                        rec = None
                if t_next is None and win and t - win[0][0] >= a.span:
                    t_next = t
                if t_next is not None and t >= t_next:
                    t_next = t + a.stride
                    sel = [w for w in win if t - w[0] <= a.span]
                    pick = np.linspace(0, len(sel) - 1, E.N_FRAMES).astype(int)
                    x = E.to_input(np.stack([sel[i][1] for i in pick]))
                    ts = time.perf_counter()
                    p = float(E.softmax(np.asarray(self.run(x), dtype=np.float64))[self.target])
                    lat = (time.perf_counter() - ts) * 1000
                    ww.writerow([f"{t:.2f}", f"{p:.4f}", f"{lat:.1f}"])
                    run_len = run_len + 1 if p >= a.theta else 0
                    if run_len >= a.n:
                        if t - last_alarm >= a.cooldown and rec is None:
                            last_alarm = t
                            stub = datetime.now().strftime("%Y%m%d_%H%M%S") + f"_{self.n_marks}"
                            self.n_marks += 1
                            print(f"[live] 감지 t={t:.1f}s p={p:.3f} (연속 {run_len}구간) → 클립 저장 시작")
                            rec = list(pre)
                            rec_until = t + a.post_s
                            meta = {"p": p, "run": run_len, "lat_ms": lat, "stub": stub}
                    if a.verbose:
                        print(f"  t={t:6.1f}s p={p:.3f} {lat:.1f}ms")
                if is_file and a.realtime:
                    time.sleep(1.0 / src_fps)
        finally:
            if rec is not None and len(rec) > 8:       # 끝나는 순간 녹화 중이던 것도 마무리
                self.q.put((rec, meta))
            wlog.close()

    def run_all(self, cap, is_file, src_fps):
        self.purge_leftovers()
        self.run(np.zeros((1, 3, E.N_FRAMES, E.SIZE, E.SIZE), np.float32))     # 첫 호출은 느리므로 미리 한 번
        self.pub.start()
        th = [threading.Thread(target=self.finalizer, daemon=True), threading.Thread(target=self.janitor, daemon=True)]
        for t in th:
            t.start()
        try:
            self.loop(cap, is_file, src_fps)
        except KeyboardInterrupt:
            print("\n[live] 중단 요청")
        finally:
            self.stop_ev.set()
            th[0].join(timeout=120)               # 후처리 중인 이벤트는 마저 등록
            self.pub.wait_drained(timeout=self.a.drain_s)
            self.pub.stop()
            print(f"[live] 끝. 이벤트 {self.n_events}건. 남은 클립은 확인 뒤 {self.a.keep_s:.0f}초 후 또는 다음 시작 때 삭제된다.")


def open_source(src, w, h, fps):
    if src.isdigit():
        cap = cv2.VideoCapture(int(src), cv2.CAP_V4L2)
        cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*"MJPG"))     # C920: MJPG 로 받아야 720p 30fps
        cap.set(cv2.CAP_PROP_FRAME_WIDTH, w)
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, h)
        cap.set(cv2.CAP_PROP_FPS, fps)
        if not cap.isOpened():
            raise SystemExit(f"카메라 {src} 를 열지 못했습니다 (ls /dev/video*)")
        print(f"[live] 카메라 {src}: {int(cap.get(3))}x{int(cap.get(4))} {cap.get(5):.0f}fps")
        return cap, False, fps
    cap = cv2.VideoCapture(src)
    if not cap.isOpened():
        raise SystemExit(f"영상을 열지 못했습니다: {src}")
    return cap, True, cap.get(cv2.CAP_PROP_FPS) or 30.0


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--source", default="0", help="카메라 번호(0) 또는 영상 파일")
    ap.add_argument("--width", type=int, default=1280)
    ap.add_argument("--height", type=int, default=720)
    ap.add_argument("--fps", type=float, default=30)
    ap.add_argument("--backend", default="trt")
    ap.add_argument("--onnx", default="movinet_a0_folded.onnx")
    ap.add_argument("--onnx-fp16", default=None)
    ap.add_argument("--onnx-int8", default=None)
    ap.add_argument("--engine", default="movinet_a0_fp16.engine")
    ap.add_argument("--engine32", default=None)
    ap.add_argument("--engine-int8", default=None)
    ap.add_argument("--labels", default="kinetics_600_labels.txt")
    ap.add_argument("--theta", type=float, default=0.05)
    ap.add_argument("--n", type=int, default=1)
    ap.add_argument("--span", type=float, default=2.0)
    ap.add_argument("--stride", type=float, default=0.5)
    ap.add_argument("--cooldown", type=float, default=30.0)
    ap.add_argument("--pre-s", type=float, default=4.0, help="감지 시점 이전 몇 초부터 저장할지 (메모리에 둠)")
    ap.add_argument("--post-s", type=float, default=2.0, help="감지 뒤 몇 초까지 저장할지")
    ap.add_argument("--save-w", type=int, default=640, help="저장·스켈레톤용 프레임 너비 (추론 입력과 별개)")
    ap.add_argument("--sk-fps", type=float, default=10.0, help="스켈레톤을 초당 몇 프레임 뽑을지")
    ap.add_argument("--complexity", type=int, default=1, choices=[0, 1, 2])
    ap.add_argument("--clips", default="live_clips")
    ap.add_argument("--keep-s", type=float, default=600.0, help="ack 뒤 클립을 두는 시간(초)")
    ap.add_argument("--host", default=None, help="MQTT 브로커 주소")
    ap.add_argument("--port", type=int, default=1883)
    ap.add_argument("--device", default="jetson-01")
    ap.add_argument("--db", default="edge_buffer_live.db")
    ap.add_argument("--max-events", type=int, default=10)
    ap.add_argument("--dry-run", action="store_true", help="전송하지 않고 확인된 것으로 흉내냄 (서버 없이 시험)")
    ap.add_argument("--realtime", action="store_true", help="영상 파일도 재생 속도로 처리 (기본은 최대한 빠르게)")
    ap.add_argument("--drain-s", type=float, default=30.0)
    ap.add_argument("--windows-log", default="live_windows.csv")
    ap.add_argument("--events-log", default="live_events.csv")
    ap.add_argument("--verbose", action="store_true")
    a = ap.parse_args()
    if not a.dry_run and not a.host:
        raise SystemExit("--host (브로커 주소) 또는 --dry-run 을 주세요")

    labels = [l.strip() for l in Path(a.labels).read_text().splitlines() if l.strip()]
    target = next(i for i, l in enumerate(labels) if l.lower() == E.TARGET_NAME)
    run = E.make_backends([a.backend], a.onnx, a.engine, a.onnx_int8, a.onnx_fp16, a.engine32, a.engine_int8)[a.backend]

    def pose_factory():
        import mediapipe as mp
        return mp.solutions.pose.Pose(static_image_mode=False, model_complexity=a.complexity,
                                      min_detection_confidence=0.5, min_tracking_confidence=0.5)

    def publisher_factory(on_confirmed):
        if a.dry_run:
            return DryPublisher(on_confirmed)
        from edge_mqtt import EdgePublisher
        return EdgePublisher(a.host, a.port, a.device, a.db, max_events=a.max_events,
                             ack_log="ack_log_live.csv", on_confirmed=on_confirmed)

    cap, is_file, src_fps = open_source(a.source, a.width, a.height, a.fps)
    print(f"[live] θ={a.theta:g}, N={a.n}, 구간 {a.span}s/{a.stride}s, 쿨다운 {a.cooldown:g}s, 백엔드 {a.backend}")
    Live(run, target, a, pose_factory, publisher_factory).run_all(cap, is_file, src_fps)


if __name__ == "__main__":
    main()
