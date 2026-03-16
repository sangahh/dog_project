import os

# 현재 실행 중인 스크립트가 위치한 디렉토리
project_root = os.getcwd()

print("📁 현재 프로젝트 루트 경로:")
print(project_root)

print("\n📄 이미지 파일 전체 경로:")

# 프로젝트 안을 모두 탐색
for root, dirs, files in os.walk(project_root):
    for file in files:
        # 이미지 확장자 검사
        if file.lower().endswith((".jpg", ".jpeg", ".png", ".bmp")):
            full_path = os.path.join(root, file)
            print(full_path)