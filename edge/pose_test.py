"""MediaPipe 포즈 테스트: 사진에서 스켈레톤이 나오는지 확인한다.

사용법:
    python3 pose_test.py 사진1.jpg 사진2.jpg ...

결과: 각 사진마다 'pose_out_<이름>.png' 저장 (검은 배경에 뼈대만 그림 = 프라이버시 출력 형태).
주의: 사람 사진과 결과 이미지는 GitHub에 올리지 말 것.
"""
import sys
from pathlib import Path

import cv2
import mediapipe as mp
import numpy as np

mp_pose = mp.solutions.pose
mp_draw = mp.solutions.drawing_utils


def main(paths):
    if not paths:
        print("사용법: python3 pose_test.py 사진1.jpg [사진2.jpg ...]")
        return
    with mp_pose.Pose(static_image_mode=True, model_complexity=1) as pose:
        for p in paths:
            img = cv2.imread(p)
            if img is None:
                print(f"[읽기 실패] {p}")
                continue
            result = pose.process(cv2.cvtColor(img, cv2.COLOR_BGR2RGB))
            if not result.pose_landmarks:
                print(f"[사람 못 찾음] {p}")
                continue
            lm = result.pose_landmarks.landmark
            vis = float(np.mean([l.visibility for l in lm]))
            print(f"[성공] {p}: 관절점 {len(lm)}개, 평균 가시성 {vis:.2f}")
            canvas = np.zeros_like(img)  # 검은 배경: 원본 얼굴/몸이 남지 않는다
            mp_draw.draw_landmarks(canvas, result.pose_landmarks, mp_pose.POSE_CONNECTIONS)
            out = f"pose_out_{Path(p).stem}.png"
            cv2.imwrite(out, canvas)
            print(f"        저장: {out}")


if __name__ == "__main__":
    main(sys.argv[1:])
