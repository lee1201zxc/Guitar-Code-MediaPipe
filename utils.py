import csv
import os

import cv2
import mediapipe as mp

mp_hands = mp.solutions.hands


def _ensure_dir(path: str) -> None:
    """폴더가 없으면 생성한다."""
    os.makedirs(path, exist_ok=True)


def _next_image_index(dir_path: str, prefix: str) -> int:
    """
    label별로 순번 파일명을 만들기 위해,
    dir_path 안의 {prefix}_0001.jpg 같은 파일을 스캔해서 다음 번호를 구한다.
    """
    max_idx = 0
    if not os.path.isdir(dir_path):
        return 1

    for name in os.listdir(dir_path):
        # 예: C_0001.jpg
        if not (name.startswith(prefix + "_") and name.lower().endswith(".jpg")):
            continue

        stem = os.path.splitext(name)[0]  # C_0001
        parts = stem.split("_")
        if len(parts) < 2:
            continue

        try:
            idx = int(parts[-1])
        except ValueError:
            continue

        max_idx = max(max_idx, idx)

    return max_idx + 1


def save_landmarks(label, hand_landmarks, frame, csv_path=os.path.join("data", "chord_landmarks.csv")):
    """
    손 landmark와 현재 프레임 이미지를 함께 저장한다.

    - 이미지: data/images/{label}/{label}_0001.jpg 형식으로 JPG 저장
    - CSV: label,image_path,x0,y0,z0,...,x20,y20,z20 형식으로 저장
    """
    # -------------------------
    # 1) 이미지 저장 (JPG)
    # -------------------------
    data_dir = os.path.dirname(csv_path) or "data"
    images_root = os.path.join(data_dir, "images")
    label_dir = os.path.join(images_root, label)
    _ensure_dir(label_dir)

    next_idx = _next_image_index(label_dir, label)
    image_filename = f"{label}_{next_idx:04d}.jpg"
    image_path = os.path.join(label_dir, image_filename)

    # JPG 품질(0~100). 95 정도면 화질/용량 균형이 괜찮다.
    ok = cv2.imwrite(image_path, frame, [int(cv2.IMWRITE_JPEG_QUALITY), 95])
    if not ok:
        raise RuntimeError(f"이미지 저장 실패: {image_path}")

    # CSV에는 요청 예시처럼 data/... 형태로 기록
    csv_image_path = os.path.join(data_dir, "images", label, image_filename).replace("\\", "/")

    # -------------------------
    # 2) CSV 저장
    # -------------------------
    row = [label, csv_image_path]

    # 21개 landmark의 x,y,z를 전부 저장 (엄지 포함)
    for lm in hand_landmarks.landmark:
        row.extend([lm.x, lm.y, lm.z])

    file_exists = os.path.exists(csv_path)

    with open(csv_path, "a", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)

        # 파일이 처음 만들어졌을 때만 헤더를 쓴다.
        if not file_exists:
            header = ["label", "image_path"]
            for i in range(21):
                header.extend([f"x{i}", f"y{i}", f"z{i}"])
            writer.writerow(header)

        writer.writerow(row)

    print(f"{label} 샘플 저장 완료: {csv_image_path}")


def draw_custom_landmarks(frame, hand_landmarks, show_thumb):
    """
    show_thumb=False 이면 엄지(1~4) 점/연결선 표시를 숨긴다.
    show_thumb=True 이면 0~20 전체 landmark를 화면에 그린다.
    """
    h, w, _ = frame.shape

    # 표시할 landmark 인덱스 결정
    if show_thumb:
        visible_landmarks = list(range(21))
    else:
        visible_landmarks = [0] + list(range(5, 21))

    # 연결선 그리기
    for start_idx, end_idx in mp_hands.HAND_CONNECTIONS:
        if start_idx not in visible_landmarks or end_idx not in visible_landmarks:
            continue

        start_lm = hand_landmarks.landmark[start_idx]
        end_lm = hand_landmarks.landmark[end_idx]

        start_point = (int(start_lm.x * w), int(start_lm.y * h))
        end_point = (int(end_lm.x * w), int(end_lm.y * h))

        cv2.line(frame, start_point, end_point, (0, 255, 0), 2)

    # 점 + 번호 그리기
    for idx in visible_landmarks:
        lm = hand_landmarks.landmark[idx]
        x = int(lm.x * w)
        y = int(lm.y * h)

        cv2.circle(frame, (x, y), 4, (0, 255, 0), -1)
        cv2.putText(
            frame,
            str(idx),
            (x + 5, y - 5),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.45,
            (0, 0, 255),
            1,
        )
