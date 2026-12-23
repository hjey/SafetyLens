#!/usr/bin/env python3
"""skeleton_clips.py - 클립마다 MediaPipe 스켈레톤이 얼마나 잡히는지 잰다. (12/14)

사용 (Jetson, clips/ 폴더의 모든 영상):
    python3 skeleton_clips.py --clips clips --out skeleton_clips.csv
    python3 skeleton_clips.py --clips clips --out skeleton_clips.csv --complexity 1 --stride 1

클립마다 기록하는 것 (skeleton_clips.csv):
    frames          읽은 프레임 수 (--stride 1이면 전부)
    detect_rate     사람을 찾은 프레임의 비율
    vis_mean        찾은 프레임에서 33개 관절 가시성(visibility)의 평균
    wrists/elbows/shoulders/hips_ok
                    해당 관절 둘이 모두 가시성 0.5 이상인 프레임의 비율 (못 찾은 프레임은 '아님'으로 센다)
    proc_fps        MediaPipe 처리 속도 (프레임/초). 영상 읽기 시간은 빼고 pose.process 만 잰다.

끝에 전체와 클래스(fire/idle)별 요약을 출력한다.

주의:
    - 영상이나 스켈레톤 그림은 저장하지 않는다 (숫자만 CSV에). 사람 영상과 이미지는 GitHub에 올리지 말 것.
    - 가시성은 MediaPipe가 내놓는 '보일 확률'이고 정답과 비교한 정확도가 아니다.
    - 처리 속도는 이 장치 CPU 기준이며, 같은 설정(--complexity)으로 재야 비교할 수 있다.
"""
import argparse
import csv
import re
import statistics as st
import time
from pathlib import Path

import cv2
import mediapipe as mp

VIDEO_EXT = {".mp4", ".mov", ".avi", ".mkv"}
GROUPS = {"wrists": (15, 16), "elbows": (13, 14), "shoulders": (11, 12), "hips": (23, 24)}


def kind_of(path):
    m = re.match(r"([a-zA-Z]+)_", path.stem)
    return m.group(1).lower() if m else "?"


def measure(path, pose, stride, vis_thr):
    cap = cv2.VideoCapture(str(path))
    if not cap.isOpened():
        return None
    fps_video = cap.get(cv2.CAP_PROP_FPS)
    n = det = 0
    vis_sum = 0.0
    ok = {g: 0 for g in GROUPS}
    t_proc = 0.0
    i = -1
    while True:
        good, frame = cap.read()
        if not good:
            break
        i += 1
        if i % stride:
            continue
        n += 1
        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        t0 = time.perf_counter()
        res = pose.process(rgb)
        t_proc += time.perf_counter() - t0
        if not res.pose_landmarks:
            continue
        det += 1
        lm = res.pose_landmarks.landmark
        vis_sum += sum(p.visibility for p in lm) / len(lm)
        for g, idx in GROUPS.items():
            if all(lm[k].visibility >= vis_thr for k in idx):
                ok[g] += 1
    cap.release()
    if n == 0:
        return None
    return {
        "clip": path.name, "class": kind_of(path), "video_fps": round(fps_video, 2), "frames": n,
        "detect_rate": round(det / n, 3), "vis_mean": round(vis_sum / det, 3) if det else 0.0,
        **{f"{g}_ok": round(ok[g] / n, 3) for g in GROUPS},
        "proc_fps": round(n / t_proc, 1) if t_proc > 0 else 0.0,
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--clips", default="clips")
    ap.add_argument("--out", default="skeleton_clips.csv")
    ap.add_argument("--complexity", type=int, default=1, choices=[0, 1, 2], help="MediaPipe 모델 크기")
    ap.add_argument("--stride", type=int, default=1, help="N프레임마다 하나만 처리 (1이면 전부)")
    ap.add_argument("--vis-thr", type=float, default=0.5, help="관절이 '보인다'고 칠 가시성 기준")
    a = ap.parse_args()

    files = sorted(p for p in Path(a.clips).iterdir() if p.suffix.lower() in VIDEO_EXT)
    if not files:
        print("영상이 없습니다:", a.clips)
        return
    rows = []
    with mp.solutions.pose.Pose(static_image_mode=False, model_complexity=a.complexity,
                                min_detection_confidence=0.5, min_tracking_confidence=0.5) as pose:
        for p in files:
            r = measure(p, pose, a.stride, a.vis_thr)
            if r is None:
                print("건너뜀(읽기 실패):", p.name)
                continue
            rows.append(r)
            print(f"{r['clip']:16s} 프레임 {r['frames']:4d}  찾음 {r['detect_rate']:.2f}  가시성 {r['vis_mean']:.2f}  "
                  f"손목 {r['wrists_ok']:.2f} 팔꿈치 {r['elbows_ok']:.2f} 어깨 {r['shoulders_ok']:.2f} "
                  f"골반 {r['hips_ok']:.2f}  {r['proc_fps']:.1f} fps")
    if not rows:
        return
    with open(a.out, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)

    print(f"\n== 요약 (complexity {a.complexity}, stride {a.stride}, 가시성 기준 {a.vis_thr}) ==")
    for name, sel in [("전체", rows)] + [(k, [r for r in rows if r["class"] == k]) for k in sorted({r["class"] for r in rows})]:
        if not sel:
            continue
        print(f"{name:6s} 클립 {len(sel):3d}개  찾음 평균 {st.mean(r['detect_rate'] for r in sel):.3f} "
              f"(최저 {min(r['detect_rate'] for r in sel):.3f})  손목 {st.mean(r['wrists_ok'] for r in sel):.3f}  "
              f"골반 {st.mean(r['hips_ok'] for r in sel):.3f}  처리 속도 중앙값 {st.median(r['proc_fps'] for r in sel):.1f} fps")
    print(f"저장: {a.out}")


if __name__ == "__main__":
    main()
