import os
import pandas as pd

PROJECT_ROOT = "/data/SSA/dog_project"
PROCESSED_DIR = os.path.join(PROJECT_ROOT, "data", "processed")

INDEX_TRAIN = os.path.join(PROCESSED_DIR, "index_train.csv")
INDEX_VAL   = os.path.join(PROCESSED_DIR, "index_val.csv")

# 1. train / val 인덱스 불러오기
df_train = pd.read_csv(INDEX_TRAIN)
df_val   = pd.read_csv(INDEX_VAL)

# 2. 하나로 합치기
df_all = pd.concat([df_train, df_val], ignore_index=True)

# 3. image_path 에서 view(Front/Back/Left/Right) 추출
def get_view(path: str) -> str:
    for v in ["Front", "Back", "Left", "Right"]:
        if f"/{v}/" in path or f"\\{v}\\" in path:
            return v
    return "Unknown"

df_all["view"] = df_all["image_path"].astype(str).apply(get_view)

# 4. 우리가 쓸 컬럼만 정리
df_out = df_all[["image_path", "severity", "view"]]

SAVE_PATH = os.path.join(PROJECT_ROOT, "data", "dataset_index.csv")
df_out.to_csv(SAVE_PATH, index=False)

print("dataset_index.csv 생성 완료! ->", SAVE_PATH)
print(df_out.head())
print("총 이미지 수:", len(df_out))
print("뷰 분포:")
print(df_out["view"].value_counts())
