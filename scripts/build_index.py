import os
import json
import pandas as pd
from tqdm import tqdm

# === 경로 설정 ===
BASE_DIR = "/data/SSA/dog_project"
TRAIN_IMG_DIR = os.path.join(BASE_DIR, "data/raw/60.반려견_보행영상_기반_건강관리_데이터/3.개방데이터/1.데이터/Training/01.원천데이터")
TRAIN_JSON_DIR = os.path.join(BASE_DIR, "data/raw/60.반려견_보행영상_기반_건강관리_데이터/3.개방데이터/1.데이터/Training/02.라벨링데이터")

VAL_IMG_DIR = os.path.join(BASE_DIR, "data/raw/60.반려견_보행영상_기반_건강관리_데이터/3.개방데이터/1.데이터/Validation/01.원천데이터")
VAL_JSON_DIR = os.path.join(BASE_DIR, "data/raw/60.반려견_보행영상_기반_건강관리_데이터/3.개방데이터/1.데이터/Validation/02.라벨링데이터")

OUTPUT_DIR = os.path.join(BASE_DIR, "data/processed")
os.makedirs(OUTPUT_DIR, exist_ok=True)

def build_index(img_dir, json_dir):
    data = []
    for root, _, files in os.walk(json_dir):
        for file in tqdm(files, desc=f"Indexing {os.path.basename(json_dir)}"):
            if file.endswith(".json"):
                json_path = os.path.join(root, file)
                try:
                    with open(json_path, "r", encoding="utf-8") as f:
                        js = json.load(f)
                    img_name = js["image_info"]["filename"] + ".jpg"
                    img_path = None
                    for subroot, _, img_files in os.walk(img_dir):
                        if img_name in img_files:
                            img_path = os.path.join(subroot, img_name)
                            break
                    if img_path:
                        data.append({
                            "image_path": img_path,
                            "json_path": json_path,
                            "dog_type": js.get("dog_type", ""),
                            "age": js.get("age", ""),
                            "size": js.get("size", ""),
                            "severity": js.get("severity", 0),
                        })
                except Exception as e:
                    print(f"Error reading {json_path}: {e}")
    return pd.DataFrame(data)

print("Building training index...")
train_df = build_index(TRAIN_IMG_DIR, TRAIN_JSON_DIR)
train_csv = os.path.join(OUTPUT_DIR, "index_train.csv")
train_df.to_csv(train_csv, index=False)
print(f" train index saved to {train_csv}")

print("Building validation index...")
val_df = build_index(VAL_IMG_DIR, VAL_JSON_DIR)
val_csv = os.path.join(OUTPUT_DIR, "index_val.csv")
val_df.to_csv(val_csv, index=False)
print(f" val index saved to {val_csv}")
