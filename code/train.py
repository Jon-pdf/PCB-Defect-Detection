import sys
from pathlib import Path
from ultralytics import YOLO
import cv2
import yaml
import shutil

#!/usr/bin/env python3
"""
train.py - Train a baseline YOLOv12-style model on a PCB dataset.

Usage:
    python train.py
"""

# --- Hardcoded Variables ---
# All command-line arguments are replaced with these variables
model_name = "yolov8n.pt"
num_epochs = 75
image_size = 640
batch_size = 8 #16
device_name = "0" # '0' for CUDA, or 'cpu'
# experiment_name = "yolov12_baseline"
random_seed = 42
# ---------------------------

# def train_with_ultralytics_baseline(model, data, epochs, imgsz, batch, device, name, seed):
#     print(f"Starting training: model={model}, data={data}, epochs={epochs}, imgsz={imgsz}, batch={batch}, device={device}, name={name}")
#     y = YOLO(model)
#     # Example train kwargs: data, epochs, imgsz, batch, device, name, seed
#     y.train(data=str(data), epochs=epochs, imgsz=imgsz, batch=batch, device=device, name=name, seed=seed,
#             hsv_h = 0, hsv_s = 0, hsv_v = 0, translate = 0, scale = 0, fliplr = 0, mosaic = 0, erasing = 0) #removing augmentations
#     print("Training baseline finished.")

def train_with_ultralytics_enhanced(model, data, epochs, imgsz, batch, device, name, seed):
    print(f"Starting training: model={model}, data={data}, epochs={epochs}, imgsz={imgsz}, batch={batch}, device={device}, name={name}")
    y = YOLO(model)
    # Example train kwargs: data, epochs, imgsz, batch, device, name, seed
    y.train(data=str(data), epochs=epochs, imgsz=imgsz, batch=batch, device=device, name=name, seed=seed,
            degrees = 90,hsv_h = 0.015, hsv_s = 0.7, hsv_v = 0.4, translate = 0.1, scale = 0.5, fliplr = 0.5,flipud = 0.5, mosaic = 1, erasing = 0.35)
    print("Training enhanced finished.")

def apply_clahe(bgr_image):
    """
    Applies CLAHE (Contrast Limited Adaptive Histogram Equalization)
    to a BGR image.
    """
    # 1. Convert the image from BGR to LAB color space
    lab_image = cv2.cvtColor(bgr_image, cv2.COLOR_BGR2LAB)
    
    # 2. Split the LAB image into its 3 channels: L, A, B
    l_channel, a_channel, b_channel = cv2.split(lab_image)
    
    # 3. Create a CLAHE object
    # clipLimit=2.0 is a good starting point, it limits the contrast "boost"
    # tileGridSize=(8, 8) divides the image into an 8x8 grid for local enhancement
    clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
    
    # 4. Apply CLAHE only to the L-channel (the "lightness" channel)
    clahe_l_channel = clahe.apply(l_channel)
    
    # 5. Merge the enhanced L-channel back with the original A and B channels
    merged_lab_image = cv2.merge((clahe_l_channel, a_channel, b_channel))
    
    # 6. Convert the LAB image back to BGR color space
    enhanced_image = cv2.cvtColor(merged_lab_image, cv2.COLOR_LAB2BGR)
    
    return enhanced_image

def _process_split_clahe(orig_path: Path, clahe_images_root: Path):
    """Process all images under orig_path (dir) and write to clahe_images_root/preserve_subpath."""
    if not orig_path.exists():
        print(f"Warning: path does not exist, skipping: {orig_path}")
        return None

    # If orig_path points to a file list (not handled in depth), or single file, handle dir case primarily.
    if orig_path.is_file():
        # create destination file path inside clahe_images_root with same filename
        dest_file = clahe_images_root / orig_path.name
        dest_file.parent.mkdir(parents=True, exist_ok=True)
        img = cv2.imread(str(orig_path))
        if img is not None:
            cv2.imwrite(str(dest_file), apply_clahe(img))
        return str(dest_file)

    # orig_path is a directory; mirror inside clahe_images_root preserving subdirs
    created_any = False
    patterns = ("*.jpg","*.jpeg","*.png","*.bmp","*.tif","*.tiff")
    for ext in patterns:
        for img_path in orig_path.rglob(ext):
            rel = img_path.relative_to(orig_path)
            dest = clahe_images_root / rel
            dest.parent.mkdir(parents=True, exist_ok=True)
            if dest.exists():
                continue  # skip existing
            img = cv2.imread(str(img_path))
            if img is None:
                print(f"Skipping unreadable image: {img_path}")
                continue
            proc = apply_clahe(img)
            cv2.imwrite(str(dest), proc)
            created_any = True
    if not created_any:
        print(f"No images processed under {orig_path}")
    return str(clahe_images_root)

def create_clahe_dataset(data_yaml_path: Path) -> Path:
    """Read data.yaml, create sibling 'images_clahe' folders for train/val/test, write new YAML and return its path."""
    if not data_yaml_path.exists():
        raise FileNotFoundError(f"data yaml not found: {data_yaml_path}")
    with open(data_yaml_path, 'r') as f:
        data = yaml.safe_load(f)

    new_data = {}
    # Copy names and nc if present
    for k in ("names", "nc", "path"):
        new_data[k] = data[k]
    
    for split in ("train", "val", "test"):
        if split in data:
            source_root = Path(data["path"]) / split
            dest_root = Path(data["path"]) / f"{split}_clahe"
            dest_root.mkdir(parents=True, exist_ok=True)

            print(f"Processing {split} images: {source_root} -> {dest_root}")
            processed_root = _process_split_clahe(source_root, dest_root)
            if processed_root:
                new_data[split] = f"{split}_clahe"
                source_labels_dir = source_root / "labels"
                dest_labels_dir = dest_root / "labels"
                # Check if the source 'labels' directory exists before copying
                if source_labels_dir.is_dir():
                    # If the destination 'labels' directory already exists (e.g., from a previous run), 
                    # remove it first to avoid errors.
                    if dest_labels_dir.exists() and dest_labels_dir.is_dir():
                        shutil.rmtree(dest_labels_dir)
                    # Copy the entire 'labels' directory tree
                    shutil.copytree(source_labels_dir, dest_labels_dir)
                    print(f"Successfully copied labels to {dest_labels_dir}")
                else:
                    print(f"Warning: 'labels' directory not found at {source_labels_dir}, skipping copy.")
            else:
                # fallback to original
                new_data[split] = data[split] 

    # write new yaml next to original
    new_yaml_path = data_yaml_path.parent / "data_clahe.yaml"
    with open(new_yaml_path, 'w') as f:
        yaml.safe_dump(new_data, f)
    print(f"Wrote CLAHE data yaml: {new_yaml_path}")
    return new_yaml_path

def main():
    data_path = Path("data") / "PCB_DATASET" / "yolo" / "data.yaml"

    # --- Using hardcoded variables ---
    # No parser needed. We just check the data path.
    if not data_path.exists():
        print(f"ERROR: data file not found: {data_path}")
        sys.exit(2)

    try:
        processed_yaml = create_clahe_dataset(data_path)
    except Exception as e:
        print("CLAHE dataset creation failed, falling back to original data:", e)
        processed_yaml = data_path

    # try:
    #     train_with_ultralytics_baseline(
    #         model=model_name,
    #         data=data_path,
    #         epochs=num_epochs,
    #         imgsz=image_size,
    #         batch=batch_size,
    #         device=device_name,
    #         name="yolov12_baseline",
    #         seed=random_seed,
    #     )
    # except Exception as e:
    #     print("Training failed:", e)
    #     sys.exit(1)

    try:
        train_with_ultralytics_enhanced(
            model=model_name,
            data=processed_yaml,
            epochs=num_epochs,
            imgsz=image_size,
            batch=batch_size,
            device=device_name,
            name="yolov12_enhanced",
            seed=random_seed,
        )
    except Exception as e:
        print("Training failed:", e)
        sys.exit(1)

if __name__ == "__main__":
    main()