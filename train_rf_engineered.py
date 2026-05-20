import os

import joblib
import numpy as np
import pandas as pd

from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
from sklearn.model_selection import train_test_split


# =========================
# 경로 설정
# =========================

CSV_PATH = "data/chord_landmarks.csv"

MODEL_DIR = "models"
MODEL_PATH = os.path.join(MODEL_DIR, "rf_engineered_middle_ring.pkl")

os.makedirs(MODEL_DIR, exist_ok=True)


# =========================
# landmark 설정
# =========================

# 손 크기 정규화에 사용할 기준 거리들
SCALE_PAIRS = [
    (5, 17),   # 손바닥 폭
    (5, 9),
    (9, 13),
    (13, 17),
    (5, 6),
    (9, 10),
    (13, 14),
    (17, 18),
]

# 손가락 끝 landmark
FINGERTIPS = {
    "index": 8,
    "middle": 12,
    "ring": 16,
    "pinky": 20,
}

# 손가락 끝끼리 거리
TIP_DISTANCE_PAIRS = [
    (8, 12),
    (8, 16),
    (8, 20),
    (12, 16),
    (12, 20),
    (16, 20),
]


# =========================
# 유틸 함수
# =========================

def calc_angle(a, b, c):
    """
    b를 중심으로 a-b-c 각도를 계산한다.
    """
    ba = a - b
    bc = c - b

    norm_ba = np.linalg.norm(ba)
    norm_bc = np.linalg.norm(bc)

    if norm_ba < 1e-8 or norm_bc < 1e-8:
        return 0.0

    cos_value = np.dot(ba, bc) / (norm_ba * norm_bc)
    cos_value = np.clip(cos_value, -1.0, 1.0)

    return np.degrees(np.arccos(cos_value))


def row_to_points(row):
    """
    CSV 한 줄을 (21, 3) landmark 배열로 변환한다.
    """
    points = []

    for i in range(21):
        points.append([
            row[f"x{i}"],
            row[f"y{i}"],
            row[f"z{i}"],
        ])

    return np.array(points, dtype=float)


def normalize_points(points):
    """
    손목 0번 기준 상대좌표로 바꾸고,
    여러 손바닥/손가락 거리 평균으로 크기 정규화한다.
    """
    relative_points = points - points[0]

    distances = []

    for start_idx, end_idx in SCALE_PAIRS:
        distance = np.linalg.norm(points[start_idx] - points[end_idx])
        distances.append(distance)

    scale = np.mean(distances)

    if scale < 1e-8:
        scale = 1.0

    return relative_points / scale


def make_features(points):
    """
    landmark에서 Random Forest용 feature를 만든다.
    """
    normalized_points = normalize_points(points)

    features = []
    feature_names = []

    # 1. 정규화된 전체 landmark 좌표
    for i in range(21):
        features.extend(normalized_points[i])
        feature_names.extend([
            f"norm_x{i}",
            f"norm_y{i}",
            f"norm_z{i}",
        ])

    # 2. fingertip 위치
    for finger_name, tip_idx in FINGERTIPS.items():
        features.extend(normalized_points[tip_idx])
        feature_names.extend([
            f"{finger_name}_tip_x",
            f"{finger_name}_tip_y",
            f"{finger_name}_tip_z",
        ])

    # 3. 손목에서 fingertip까지 거리
    for tip_idx in FINGERTIPS.values():
        distance = np.linalg.norm(
            normalized_points[tip_idx] - normalized_points[0]
        )
        features.append(distance)
        feature_names.append(f"dist_wrist_{tip_idx}")

    # 4. fingertip끼리 거리
    for start_idx, end_idx in TIP_DISTANCE_PAIRS:
        distance = np.linalg.norm(
            normalized_points[start_idx] - normalized_points[end_idx]
        )
        features.append(distance)
        feature_names.append(f"dist_tip_{start_idx}_{end_idx}")

    # 5. C vs Em 구분용: 중지-약지 거리 feature
    # 중지: 9,10,11,12 / 약지: 13,14,15,16
    middle_ring_pairs = [
        ("middle_ring_mcp_dist", 9, 13),
        ("middle_ring_pip_dist", 10, 14),
        ("middle_ring_dip_dist", 11, 15),
        ("middle_ring_tip_dist", 12, 16),
    ]

    for feature_name, start_idx, end_idx in middle_ring_pairs:
        distance = np.linalg.norm(
            normalized_points[start_idx] - normalized_points[end_idx]
        )
        features.append(distance)
        feature_names.append(feature_name)

    # 중지 끝과 약지 끝의 x/y/z 차이
    middle_tip = normalized_points[12]
    ring_tip = normalized_points[16]

    diff = np.abs(middle_tip - ring_tip)

    features.extend(diff)
    feature_names.extend([
        "middle_ring_tip_dx",
        "middle_ring_tip_dy",
        "middle_ring_tip_dz",
    ])

    # 6. 손가락 굽힘 각도
    angle_features = [
        ("index_bend_angle", 5, 6, 8),
        ("middle_bend_angle", 9, 10, 12),
        ("ring_bend_angle", 13, 14, 16),
        ("pinky_bend_angle", 17, 18, 20),
    ]

    for feature_name, a_idx, b_idx, c_idx in angle_features:
        angle = calc_angle(
            normalized_points[a_idx],
            normalized_points[b_idx],
            normalized_points[c_idx],
        )
        features.append(angle)
        feature_names.append(feature_name)

    return features, feature_names


def build_feature_dataframe(df):
    """
    CSV 전체를 feature DataFrame으로 변환한다.
    """
    all_features = []
    feature_names = None

    for _, row in df.iterrows():
        points = row_to_points(row)
        features, names = make_features(points)

        if feature_names is None:
            feature_names = names

        all_features.append(features)

    return pd.DataFrame(all_features, columns=feature_names)


# =========================
# 메인 학습 코드
# =========================

def main():
    df = pd.read_csv(CSV_PATH)

    print("전체 데이터 개수:", len(df))
    print("\n라벨별 개수")
    print(df["label"].value_counts())

    X = build_feature_dataframe(df)
    y = df["label"]

    print("\nFeature 개수:", X.shape[1])

    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        train_size=800,
        test_size=200,
        random_state=42,
        stratify=y,
    )

    print("Train 개수:", len(X_train))
    print("Test 개수:", len(X_test))

    model = RandomForestClassifier(
        n_estimators=500,
        max_depth=15,
        min_samples_leaf=3,
        random_state=42,
        n_jobs=-1,
    )

    model.fit(X_train, y_train)

    y_pred = model.predict(X_test)
    accuracy = accuracy_score(y_test, y_pred)

    print("\n=========================")
    print("Accuracy")
    print("=========================")
    print(f"{accuracy:.4f}")

    print("\n=========================")
    print("Classification Report")
    print("=========================")
    print(classification_report(y_test, y_pred))

    print("\n=========================")
    print("Confusion Matrix")
    print("=========================")

    labels = sorted(y.unique())
    cm = confusion_matrix(y_test, y_pred, labels=labels)

    cm_df = pd.DataFrame(
        cm,
        index=[f"True_{label}" for label in labels],
        columns=[f"Pred_{label}" for label in labels],
    )

    print(cm_df)

    print("\n=========================")
    print("Feature Importance Top 20")
    print("=========================")

    importance_df = pd.DataFrame({
        "feature": X.columns,
        "importance": model.feature_importances_,
    }).sort_values("importance", ascending=False)

    print(importance_df.head(20).to_string(index=False))

    joblib.dump(model, MODEL_PATH)

    print("\n=========================")
    print("모델 저장 완료")
    print("=========================")
    print(MODEL_PATH)


if __name__ == "__main__":
    main()