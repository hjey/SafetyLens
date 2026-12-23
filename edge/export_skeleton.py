#!/usr/bin/env python3
"""export_skeleton.py - 영상에서 서버로 가는 것과 같은 형식의 스켈레톤(JSON)을 뽑는다.

edge_live.py 가 이벤트를 만들 때와 같은 방식이다 (MediaPipe Pose, 초당 10프레임, 소수 4자리,
못 찾은 프레임은 넣지 않는다). 감지 이벤트가 나지 않는 영상(idle)에서도 스켈레톤을 얻기 위한 것이다.

사용 (Jetson, 영상이 있는 폴더에서):
    python3 export_skeleton.py clips/idle_201.mov --start 2 --dur 6 --out data/sk_idle_201.json
    python3 export_skeleton.py clips/idle_201.mov clips/idle_202.mov clips/idle_203.mov --start 2 --dur 6 --outdir data

여러 영상을 주면 영상마다 JSON 을 만들고, 어느 영상의 관절이 잘 잡혔는지 비교할 수 있게 요약을 출력한다.
출력은 관절 좌표(숫자)뿐이다. 영상이나 이미지는 저장하지 않는다.
"""
import argparse
import json
import statistics as st
from pathlib import Path

import cv2
import mediapipe as mp

HIPS = (23, 24)
WRISTS = (15, 16)


def extract(path, start, dur, sk_fps, complexity, width):
    cap = cv2.VideoCapture(str(path))
    if not cap.isOpened():
        raise SystemExit(f"영상을 열지 못했습니다: {path}")
    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    stride = max(1, int(round(fps / sk_fps)))
    first, last = int(start * fps), int((start + dur) * fps)
    pose = mp.solutions.pose.Pose(static_image_mode=False, model_complexity=complexity,
                                  min_detection_confidence=0.5, min_tracking_confidence=0.5)
    cap.set(cv2.CAP_PROP_POS_FRAMES, first)
    sk, tried, i = [], 0, first - 1
    while i < last:
        ok, fr = cap.read()
        if not ok:
            break
        i += 1
        if (i - first) % stride:
            continue
        if width:
            h = int(fr.shape[0] * width / fr.shape[1])
            fr = cv2.resize(fr, (width, h))
        tried += 1
        res = pose.process(cv2.cvtColor(fr, cv2.COLOR_BGR2RGB))
        if res.pose_landmarks:
            sk.append([[round(lm.x, 4), round(lm.y, 4), round(lm.z, 4), round(lm.visibility, 4)]
                       for lm in res.pose_landmarks.landmark])
    cap.release()
    return sk, tried


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("clips", nargs="+")
    ap.add_argument("--start", type=float, default=0.0, help="뽑기 시작할 시각(초)")
    ap.add_argument("--dur", type=float, default=6.0, help="뽑을 길이(초)")
    ap.add_argument("--sk-fps", type=float, default=10.0)
    ap.add_argument("--complexity", type=int, default=1, choices=[0, 1, 2])
    ap.add_argument("--width", type=int, default=640, help="처리 전 프레임 너비 (edge_live 의 --save-w 와 같게)")
    ap.add_argument("--out", help="영상이 하나일 때 출력 파일")
    ap.add_argument("--outdir", default=".", help="영상이 여럿일 때 출력 폴더")
    a = ap.parse_args()

    print(f"{'clip':<22}{'frames':>7}{'detect':>8}{'vis_mean':>10}{'wrists_ok':>11}{'hips_ok':>9}")
    for c in a.clips:
        p = Path(c)
        sk, tried = extract(p, a.start, a.dur, a.sk_fps, a.complexity, a.width)
        if not sk:
            print(f"{p.name:<22}{0:>7}   관절을 찾지 못함")
            continue
        vis = [lm[3] for f in sk for lm in f]
        wr = sum(all(f[j][3] >= 0.5 for j in WRISTS) for f in sk) / len(sk)
        hp = sum(all(f[j][3] >= 0.5 for j in HIPS) for f in sk) / len(sk)
        print(f"{p.name:<22}{len(sk):>7}{len(sk) / tried:>8.0%}{st.mean(vis):>10.2f}{wr:>11.0%}{hp:>9.0%}")
        if len(a.clips) == 1 and a.out:
            out = Path(a.out)
        else:
            out = Path(a.outdir) / f"sk_{p.stem}.json"
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(json.dumps(sk, separators=(",", ":")))
    print("JSON 은 관절 좌표만 들어 있다. 영상과 이미지는 저장하지 않았다.")


if __name__ == "__main__":
    main()
