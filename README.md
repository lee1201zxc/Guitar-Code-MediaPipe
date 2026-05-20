# Guitar Chord Recognition with MediaPipe

MediaPipe Hands landmark를 수집하고, Random Forest 모델로 기타 코드(C, G, D, Em, F)를 분류하는 Python 프로젝트입니다.

## 주요 기능

- 웹캠으로 손 landmark 수집
- C/G/D/Em/F 코드 라벨을 CSV로 저장
- 수집 시 원본 프레임 이미지를 함께 저장
- raw landmark baseline Random Forest 학습
- 정규화 상대좌표, 손끝 거리, 손가락 굽힘 각도 기반 engineered feature 학습
- 실시간 기타 코드 예측

## 프로젝트 구조

```text
.
├── main.py
├── utils.py
├── train_rf_raw.py
├── train_rf_engineered.py
├── predict_realtime.py
├── requirements.txt
├── data/
│   └── chord_landmarks.csv
└── models/
```

`data/images/`, `captures/`, `models/*.pkl` 파일은 실행 중 생성되는 산출물이므로 Git에는 올리지 않도록 설정했습니다.

## 설치

Python 3.10 또는 3.11 환경을 권장합니다.

```powershell
python -m venv .venv
.\.venv\Scripts\activate
pip install -r requirements.txt
```

## 데이터 수집

```powershell
python main.py
```

키 입력:

- `c`: C 저장
- `g`: G 저장
- `d`: D 저장
- `e`: Em 저장
- `f`: F 저장
- `t`: 엄지 landmark 표시 ON/OFF
- `ESC`: 종료

CSV는 `data/chord_landmarks.csv`에 저장되고, 이미지는 `data/images/{label}/` 아래에 JPG로 저장됩니다.

## 모델 학습

raw landmark baseline:

```powershell
python train_rf_raw.py
```

engineered feature 모델:

```powershell
python train_rf_engineered.py
```

학습이 끝나면 `models/` 폴더에 `.pkl` 모델 파일이 생성됩니다.

## 실시간 예측

먼저 engineered feature 모델을 학습한 뒤 실행합니다.

```powershell
python train_rf_engineered.py
python predict_realtime.py
```

실시간 예측 화면에서 `ESC`를 누르면 종료됩니다.

## GitHub 업로드 예시

```powershell
git init
git add .
git commit -m "Initial commit"
git branch -M main
git remote add origin https://github.com/USER/REPOSITORY.git
git push -u origin main
```

`USER/REPOSITORY`는 본인의 GitHub 계정과 저장소 이름으로 바꿔서 사용하세요.

