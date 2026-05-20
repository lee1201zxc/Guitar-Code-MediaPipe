import os
import joblib
import pandas as pd

from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix
)


# =========================
# 경로 설정
# =========================

CSV_PATH = "data/chord_landmarks.csv"

MODEL_DIR = "models"
MODEL_NAME = "rf_raw_landmark.pkl"
MODEL_PATH = os.path.join(MODEL_DIR, MODEL_NAME)

os.makedirs(MODEL_DIR, exist_ok=True)


# =========================
# 데이터 불러오기
# =========================

df = pd.read_csv(CSV_PATH)

print("전체 데이터 개수:", len(df))
print("\n라벨별 데이터 개수")
print(df["label"].value_counts())


# =========================
# X, y 분리
# =========================

# label: 정답 코드 이름
# image_path: 이미지 경로이므로 학습 feature에서 제외
X = df.drop(columns=["label", "image_path"])
y = df["label"]


# =========================
# Train / Test 분리
# =========================

# 총 1000개 기준:
# train 800개, test 200개
X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    train_size=800,
    test_size=200,
    random_state=42,
    stratify=y
)

print("\nTrain 개수:", len(X_train))
print("Test 개수:", len(X_test))


# =========================
# Random Forest 모델 생성
# =========================

model = RandomForestClassifier(
    n_estimators=300,       # 트리 개수
    max_depth=12,           # 트리 최대 깊이
    min_samples_leaf=3,     # leaf 노드 최소 샘플 수
    random_state=42,
    n_jobs=-1               # CPU 가능한 만큼 사용
)


# =========================
# 학습
# =========================

model.fit(X_train, y_train)


# =========================
# 평가
# =========================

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
    columns=[f"Pred_{label}" for label in labels]
)

print(cm_df)


# =========================
# 모델 저장
# =========================

joblib.dump(model, MODEL_PATH)

print("\n=========================")
print("모델 저장 완료")
print("=========================")
print(MODEL_PATH)