import pandas as pd

# dataset_index.csv 경로
csv_path = "/data/SSA/dog_project/data/dataset_index.csv"

# CSV 로드
df = pd.read_csv(csv_path)

# 우리가 필요한 4개 view
required_views = {"Front", "Back", "Left", "Right"}

# dog_id 별 view 목록을 set 형태로 수집
dog_view_sets = (
    df.groupby("dog_id")["view"]
      .apply(lambda x: set(x))   # 각 dog_id가 가진 view set
      .reset_index(name="views")
)

# ✔ 4개 view 모두 가진 dog_id
full_view_dogs = dog_view_sets[
    dog_view_sets["views"].apply(lambda v: required_views.issubset(v))
]

# ❌ 4개 view 중 하나라도 부족한 dog_id
missing_view_dogs = dog_view_sets[
    ~dog_view_sets["views"].apply(lambda v: required_views.issubset(v))
]

print("=====================================")
print("✔ 4개 view 모두 보유한 강아지 수:", len(full_view_dogs))
print("=====================================")

print("\n❌ 4개 view가 부족한 강아지 수:", len(missing_view_dogs))
print("=====================================\n")

# 부족한 개체들의 view 상태 표시 (앞 20개)
print("📌 부족한 view를 가진 dog_id 예시:")
for i in range(min(20, len(missing_view_dogs))):
    dog_id = missing_view_dogs.iloc[i]["dog_id"]
    views = missing_view_dogs.iloc[i]["views"]
    print(f" - Dog {dog_id}: {views}")
