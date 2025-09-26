import kagglehub

# Download dataset
dataset_path = kagglehub.dataset_download("ruizgara/socofing", local_dir="SOCOFing_Dataset")

print(f"✅ Dataset downloaded to: {dataset_path}")
