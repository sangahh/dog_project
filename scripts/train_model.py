import os
import numpy as np
import tensorflow as tf
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Conv1D, MaxPooling1D, LSTM, Dense, Dropout
from tensorflow.keras.callbacks import EarlyStopping
import matplotlib.pyplot as plt

# ========================
# 1. 데이터 불러오기
# ========================
data_dir = "/data/SSA/dog_project/data/processed"

X_train = np.load(os.path.join(data_dir, "X.npy"))
y_train = np.load(os.path.join(data_dir, "y.npy"))
X_val = np.load(os.path.join(data_dir, "X_val.npy"))
y_val = np.load(os.path.join(data_dir, "y_val.npy"))

print("데이터 로드 완료")
print(f"X_train: {X_train.shape}, y_train: {y_train.shape}")
print(f"X_val: {X_val.shape}, y_val: {y_val.shape}")

# ========================
# 2. 입력 형태 조정
# ========================
# CNN-LSTM은 (샘플 수, 타임스텝, 특성 수) 형태 필요
# 여기서는 feature vector 전체를 하나의 시퀀스로 간주
X_train = np.expand_dims(X_train, axis=-1)
X_val = np.expand_dims(X_val, axis=-1)

# ========================
# 3. 모델 정의
# ========================
model = Sequential([
    Conv1D(32, 3, activation='relu', input_shape=(X_train.shape[1], 1)),
    MaxPooling1D(2),
    Dropout(0.2),

    Conv1D(64, 3, activation='relu'),
    MaxPooling1D(2),
    Dropout(0.2),

    LSTM(64, return_sequences=False),
    Dense(64, activation='relu'),
    Dropout(0.3),
    Dense(1, activation='linear')  # 회귀 문제 (슬개골 탈구 점수 예측)
])

model.compile(optimizer='adam', loss='mse', metrics=['mae'])
model.summary()

# ========================
# 4. 학습 설정
# ========================
es = EarlyStopping(monitor='val_loss', patience=5, restore_best_weights=True)

history = model.fit(
    X_train, y_train,
    validation_data=(X_val, y_val),
    epochs=30,
    batch_size=32,
    callbacks=[es],
    verbose=1
)

# ========================
# 5. 결과 시각화
# ========================
plt.figure(figsize=(10, 5))
plt.plot(history.history['loss'], label='Train Loss')
plt.plot(history.history['val_loss'], label='Validation Loss')
plt.title('Training vs Validation Loss')
plt.xlabel('Epochs')
plt.ylabel('MSE Loss')
plt.legend()
plt.grid()
plt.tight_layout()

# 그래프 저장
plt.savefig(os.path.join(data_dir, "training_curve.png"))
print("학습 완료 및 그래프 저장: training_curve.png")
