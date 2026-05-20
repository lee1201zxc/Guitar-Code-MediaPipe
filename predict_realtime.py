from collections import Counter, deque
import os

import cv2
import joblib
import mediapipe as mp
import numpy as np
import pandas as pd

# middle-ring feature를 추가한 학습 코드에서 feature 생성 함수 가져오기
from train_rf_engineered import make_features


# =========================
# 모델 경로
# =========================

MODEL_PATH = "models/rf_engineered_middle_ring.pkl"

if not os.path.exists(MODEL_PATH):
    raise FileNotFoundError(
        f"{MODEL_PATH} 파일이 없습니다. "
        "먼저 python train_rf_engineered.py 를 실행하세요."
    )

model = joblib.load(MODEL_PATH)


# =========================
# 캡처 저장 폴더
# =========================

CAPTURE_DIR = "captures"
os.makedirs(CAPTURE_DIR, exist_ok=True)


# =========================
# MediaPipe 설정
# =========================

mp_hands = mp.solutions.hands
mp_draw = mp.solutions.drawing_utils

hands = mp_hands.Hands(
    static_image_mode=False,
    max_num_hands=1,
    min_detection_confidence=0.7,
    min_tracking_confidence=0.7,
)


# =========================
# smoothing 설정
# =========================

LANDMARK_BUFFER_SIZE = 10
PRED_BUFFER_SIZE = 10

landmark_buffer = deque(maxlen=LANDMARK_BUFFER_SIZE)
pred_buffer = deque(maxlen=PRED_BUFFER_SIZE)


def landmarks_to_points(hand_landmarks):
    """
    MediaPipe landmark를 (21, 3) numpy 배열로 변환한다.
    """
    points = []

    for lm in hand_landmarks.landmark:
        points.append([lm.x, lm.y, lm.z])

    return np.array(points, dtype=float)


def get_smoothed_points(new_points):
    """
    최근 10프레임 landmark 평균으로 흔들림을 줄인다.
    """
    landmark_buffer.append(new_points)

    return np.mean(landmark_buffer, axis=0)


def points_to_feature_dataframe(points):
    """
    학습 때 사용한 make_features()와 같은 방식으로 feature를 만든다.
    Random Forest는 학습 때와 같은 feature 개수/순서가 필요하다.
    """
    features, feature_names = make_features(points)

    return pd.DataFrame([features], columns=feature_names)


def get_stable_prediction(pred):
    """
    최근 예측 결과 중 가장 많이 나온 코드를 최종 표시값으로 사용한다.
    """
    pred_buffer.append(pred)

    return Counter(pred_buffer).most_common(1)[0][0]


# =========================
# 웹캠 실행
# =========================

cap = cv2.VideoCapture(0)

while True:
    ret, frame = cap.read()

    if not ret:
        print("카메라를 열 수 없습니다.")
        break

    # 거울처럼 보기 편하게 좌우 반전
    frame = cv2.flip(frame, 1)

    # OpenCV는 BGR, MediaPipe는 RGB 사용
    rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)

    # 손 분석
    result = hands.process(rgb_frame)

    display_text = "No hand"

    if result.multi_hand_landmarks:
        hand_landmarks = result.multi_hand_landmarks[0]

        # 화면 확인용 skeleton 표시
        mp_draw.draw_landmarks(
            frame,
            hand_landmarks,
            mp_hands.HAND_CONNECTIONS,
        )

        # landmark 추출
        raw_points = landmarks_to_points(hand_landmarks)

        # 10프레임 평균 smoothing
        smoothed_points = get_smoothed_points(raw_points)

        # 학습 때와 같은 engineered feature 생성
        X_live = points_to_feature_dataframe(smoothed_points)

        # 예측
        pred = model.predict(X_live)[0]

        # 예측 확률
        proba = model.predict_proba(X_live)[0]
        confidence = np.max(proba)

        # 예측값 smoothing
        stable_pred = get_stable_prediction(pred)

        display_text = f"{stable_pred}  ({confidence:.2f})"

    else:
        landmark_buffer.clear()
        pred_buffer.clear()

    # =========================
    # 화면 출력
    # =========================

    cv2.putText(
        frame,
        display_text,
        (20, 50),
        cv2.FONT_HERSHEY_SIMPLEX,
        1.3,
        (0, 255, 0),
        3,
    )

    cv2.putText(
        frame,
        "P: capture   ESC: quit",
        (20, 90),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.7,
        (255, 255, 255),
        2,
    )

    cv2.imshow("Realtime Guitar Chord Prediction", frame)

    # =========================
    # 키 입력 처리
    # =========================

    key = cv2.waitKey(1) & 0xFF

    # ESC 종료
    if key == 27:
        break

    # p 누르면 화면 캡처 저장
    elif key == ord("p"):

        capture_count = len(os.listdir(CAPTURE_DIR))

        save_path = os.path.join(
            CAPTURE_DIR,
            f"capture_{capture_count:04d}.png"
        )

        cv2.imwrite(save_path, frame)

        print(f"캡처 저장 완료: {save_path}")


# =========================
# 종료 처리
# =========================

cap.release()
hands.close()
cv2.destroyAllWindows()
