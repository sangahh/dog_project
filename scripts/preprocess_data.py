import os
import json
import pandas as pd
import numpy as np
from collections import defaultdict

# ==============================
# 설정
# ==============================
PROJECT_ROOT = "/data/SSA/dog_project"
PROCESSED_DIR = os.path.join(PROJECT_ROOT, "data", "processed")

INDEX_TRAIN = os.path.join(PROCESSED_DIR, "index_train.csv")
INDEX_VAL = os.path.join(PROCESSED_DIR, "index_val.csv")

# 키포인트 최대 개수 (쌍 기준: x,y 하나씩 → 32쌍 = 64값)
MAX_KEYPOINTS = 32   # 필요하면 나중에 조정 가능


def build_category_mappings(df: pd.DataFrame):
    """
    dog_type, age, size 를 숫자 ID로 바꾸기 위한 매핑 생성
    """
    mappings = {}
    for col in ["dog_type", "age", "size"]:
        vals = sorted(df[col].dropna().unique().tolist())
        mappings[col] = {v: i for i, v in enumerate(vals)}
        print(f"[INFO] {col} mapping:", mappings[col])
    return mappings


def encode_metadata(row, mappings):
    """
    한 행의 메타데이터(dog_type, age, size)를 정수 ID로 변환
    """
    dog_id = mappings["dog_type"].get(row["dog_type"], -1)
    age_id = mappings["age"].get(row["age"], -1)
    size_id = mappings["size"].get(row["size"], -1)
    return [dog_id, age_id, size_id]


def extract_keypoints(json_path: str):
    """
    JSON 파일에서 annotation_info 의 (x,y) 키포인트를 추출하고
    MAX_KEYPOINTS 개수에 맞게 패딩/자르기
    """
    try:
        with open(json_path, "r", encoding="utf-8") as f:
            data = json.load(f)
    except Exception as e:
        print(f"[ERROR] JSON 로드 실패: {json_path} ({e})")
        # 실패하면 전부 0으로 채운 벡터 반환
        return [0.0] * (MAX_KEYPOINTS * 2)

    keypoints = []
    ann_list = data.get("annotation_info", [])
    for ann in ann_list:
        try:
            x = float(ann["x"])
            y = float(ann["y"])
            keypoints.extend([x, y])
        except Exception as e:
            print(f"[WARN] annotation 파싱 실패 ({json_path}): {e}")
            continue

    # 길이 맞추기 (2 * MAX_KEYPOINTS)
    needed_len = MAX_KEYPOINTS * 2

    if len(keypoints) >= needed_len:
        keypoints = keypoints[:needed_len]
    else:
        keypoints = keypoints + [0.0] * (needed_len - len(keypoints))

    return keypoints


def process_split(index_path: str, mappings, split_name: str):
    """
    index_{split}.csv 를 읽어서
    X_{split}.npy, y_{split}.npy 생성
    """
    print(f"\n[INFO] ==== {split_name.upper()} 전처리 시작 ====")
    df = pd.read_csv(index_path)

    features = []
    labels = []

    for i, row in df.iterrows():
        if i % 1000 == 0:
            print(f"[INFO] {split_name}: {i}/{len(df)} 처리 중...")

        json_path = row["json_path"]
        severity = float(row["severity"])  # 회귀로 쓸 예정

        # 1) 키포인트 벡터
        kp_vec = extract_keypoints(json_path)

        # 2) 메타데이터 벡터(정수 ID 3개)
        meta_vec = encode_metadata(row, mappings)

        # 3) 최종 feature vector
        feat = kp_vec + meta_vec

        features.append(feat)
        labels.append(severity)

    X = np.array(features, dtype=np.float32)
    y = np.array(labels, dtype=np.float32)

    # 저장
    os.makedirs(PROCESSED_DIR, exist_ok=True)
    x_path = os.path.join(PROCESSED_DIR, f"X_{split_name}.npy")
    y_path = os.path.join(PROCESSED_DIR, f"y_{split_name}.npy")

    np.save(x_path, X)
    np.save(y_path, y)

    print(f"[INFO] {split_name} 저장 완료: {x_path}, {y_path}")
    print(f"[INFO] X_{split_name}.shape = {X.shape}")
    print(f"[INFO] y_{split_name}.shape = {y.shape}")


def main():
    # 1. train/val CSV 로드
    df_train = pd.read_csv(INDEX_TRAIN)
    df_val = pd.read_csv(INDEX_VAL)

    # 2. 두 개를 합쳐서 카테고리 매핑 (train/val 동일 매핑 사용)
    df_all = pd.concat([df_train, df_val], ignore_index=True)
    mappings = build_category_mappings(df_all)

    # 3. 각 split 전처리
    process_split(INDEX_TRAIN, mappings, split_name="train")
    process_split(INDEX_VAL, mappings, split_name="val")

    print("\n[INFO] 전체 전처리 완료!")


if __name__ == "__main__":
    main()