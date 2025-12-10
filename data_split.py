import os
import shutil
import random

# Paths
DATASET_DIR = "path/to/dataset_protect/combined"
IMAGES_DIR = os.path.join(DATASET_DIR, "images")
URETHRA_LABELS_DIR = os.path.join(DATASET_DIR, "labels_urethra")
PROSTATE_LABELS_DIR = os.path.join(DATASET_DIR, "labels_prostate")

PROCESSED_DATASET_DIR = os.path.join(DATASET_DIR, "processed")
TRAIN_DIR = os.path.join(PROCESSED_DATASET_DIR, "train")
TEST_DIR = os.path.join(PROCESSED_DATASET_DIR, "test")
VAL_DIR = os.path.join(PROCESSED_DATASET_DIR, "val")

# Ensure train/test directories exist
for subdir in ["images", "labels_urethra", "labels_prostate"]:
    os.makedirs(os.path.join(TRAIN_DIR, subdir), exist_ok=True)
    os.makedirs(os.path.join(TEST_DIR, subdir), exist_ok=True)
    os.makedirs(os.path.join(VAL_DIR, subdir), exist_ok=True)

# Get list of all image files
images = [f for f in os.listdir(IMAGES_DIR) if f.endswith(".nii.gz")]


# Filter images that have both urethra and prostate labels
valid_images = []
for image in images:
    base_name = image.replace(".nii.gz", "")
    urethra_label = f"{base_name}_urethra_mask.nii.gz"
    prostate_label = f"{base_name}_prostate_mask.nii.gz"

    if os.path.exists(os.path.join(URETHRA_LABELS_DIR, urethra_label)) and \
       os.path.exists(os.path.join(PROSTATE_LABELS_DIR, prostate_label)):
        valid_images.append(image)
    else:
        print(f"Skipping {image} (missing label(s))")

# Shuffle and split data
random.shuffle(valid_images)
total = len(valid_images)

print(f'Total valid images: {total}')

train_idx = int(total * 0.7)  # 70% for training
val_idx = int(total * 0.85)   # 15% for validation, next 15% for test

train_images = valid_images[:train_idx]
val_images = valid_images[train_idx:val_idx]
test_images = valid_images[val_idx:]


# Function to move files
def copy_files(image_list, target_dir):
    for image in image_list:
        base_name = image.replace(".nii.gz", "")

        # Copy image
        shutil.copy(os.path.join(IMAGES_DIR, image), os.path.join(target_dir, "images", image))


        # Copy labels
        shutil.copy(os.path.join(URETHRA_LABELS_DIR, f"{base_name}_urethra_mask.nii.gz"),
                    os.path.join(target_dir, "labels_urethra", f"{base_name}_urethra_mask.nii.gz"))
        
        shutil.copy(os.path.join(PROSTATE_LABELS_DIR, f"{base_name}_prostate_mask.nii.gz"),
                    os.path.join(target_dir, "labels_prostate", f"{base_name}_prostate_mask.nii.gz"))

# Copy files to respective directories
copy_files(train_images, TRAIN_DIR)
copy_files(val_images, VAL_DIR)
copy_files(test_images, TEST_DIR)

print(f"Splitting complete: {len(train_images)} train, {len(val_images)} validation, {len(test_images)} test.")
