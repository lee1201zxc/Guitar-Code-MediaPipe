import os
from collections import deque

import cv2
import mediapipe as mp

from utils import draw_custom_landmarks, save_landmarks

# =========================
# 저장 경로 설정
# =========================
DATA_DIR = "data"
CSV_PATH = os.path.join(DATA_DIR, "chord_landmarks.csv")
os.makedirs(DATA_DIR, exist_ok=True)

# =========================
# MediaPipe Hands 설정
# =========================
mp_hands = mp.solutions.hands
hands = mp_hands.Hands(
    static_image_mode=False,      # 실시간 추적 모드
    max_num_hands=1,              # 기타 코드용: 한 손만 인식
    min_detection_confidence=0.7,
    min_tracking_confidence=0.7,
)

# =========================
# 화면 표시 옵션
# =========================
show_thumb = False  # t 키로 엄지(1~4) 표시 ON/OFF

# =========================
# 웹캠 실행
# =========================
cap = cv2.VideoCapture(0)

# 최근 10프레임 평균으로 landmark smoothing
landmark_history = deque(maxlen=10)

print("키 안내")
print("c: C 코드 저장")
print("g: G 코드 저장")
print("d: D 코드 저장")
print("e: Em 코드 저장")
print("f: F 코드 저장")
print("t: 엄지 표시 ON/OFF")
print("ESC: 종료")

while True:
    ret, frame = cap.read()
    if not ret:
        print("카메라를 열 수 없습니다.")
        break

    # 거울처럼 보이도록 좌우 반전
    frame = cv2.flip(frame, 1)

    # "깨끗한 프레임"을 별도로 보관해두고,
    # 화면에 글자/landmark를 그리는 작업은 frame에만 한다.
    clean_frame = frame.copy()

    # OpenCV는 BGR, MediaPipe는 RGB를 사용한다.
    rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)

    result = hands.process(rgb_frame)
    current_hand = None

    if result.multi_hand_landmarks:
        current_hand = result.multi_hand_landmarks[0]

        # 최근 10프레임 landmark를 모아서 평균(스무딩) 적용
        current_coords = [(lm.x, lm.y, lm.z) for lm in current_hand.landmark]
        landmark_history.append(current_coords)

        for i in range(21):
            avg_x = sum(frames[i][0] for frames in landmark_history) / len(landmark_history)
            avg_y = sum(frames[i][1] for frames in landmark_history) / len(landmark_history)
            avg_z = sum(frames[i][2] for frames in landmark_history) / len(landmark_history)

            current_hand.landmark[i].x = avg_x
            current_hand.landmark[i].y = avg_y
            current_hand.landmark[i].z = avg_z

        # 화면 표시용(저장 이미지에는 그리지 않음)
        draw_custom_landmarks(frame, current_hand, show_thumb)
        status_text = "Hand detected"
    else:
        landmark_history.clear()
        status_text = "No hand"

    # 화면 안내 문구
    cv2.putText(frame, status_text, (20, 40), cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2)

    thumb_text = "Thumb: ON" if show_thumb else "Thumb: OFF"
    cv2.putText(frame, thumb_text, (20, 80), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)

    cv2.putText(
        frame,
        "c:C  g:G  d:D  e:Em  f:F  t:thumb  ESC:quit",
        (20, 115),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.65,
        (255, 255, 255),
        2,
    )

    cv2.imshow("Collect Guitar Chord Landmarks", frame)

    key = cv2.waitKey(1) & 0xFF

    # ESC
    if key == 27:
        break

    # 엄지 표시 ON/OFF
    if key == ord("t"):
        show_thumb = not show_thumb
        print("엄지 표시 ON" if show_thumb else "엄지 표시 OFF")

    # 손이 인식된 상태에서만 저장
    if current_hand is not None:
        if key == ord("c"):
            save_landmarks("C", current_hand, clean_frame)
        elif key == ord("g"):
            save_landmarks("G", current_hand, clean_frame)
        elif key == ord("d"):
            save_landmarks("D", current_hand, clean_frame)
        elif key == ord("e"):
            save_landmarks("Em", current_hand, clean_frame)
        elif key == ord("f"):
            save_landmarks("F", current_hand, clean_frame)

# =========================
# 종료 처리
# =========================
cap.release()
hands.close()
cv2.destroyAllWindows()
