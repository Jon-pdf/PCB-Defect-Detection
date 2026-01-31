# from ultralytics import YOLO
# import os
# import cv2

# def infer_pic(model, source_path, output_path):
#     # Run inference on the source image
#     results = model.predict(source=source_path, save=False)[0]

#     # Get the annotated image as a NumPy array
#     plot = results.plot()

#     # Save the annotated image to the specified output path
#     cv2.imwrite(output_path, plot)
#     print(f"Prediction saved to {output_path}")

# def main():
#     # --- Hardcoded Variables ---
#     baseline_model_path = "runs/detect/yolov12_baseline7/weights/best.pt"
#     enhanced_model_path = "runs/detect/yolov12_enhanced2/weights/best.pt"
#     baseline_source_path = "data/PCB_DATASET/yolo/test/images"
#     enhanced_source_path = "data/PCB_DATASET/yolo/test_clahe/images"
#     output_dir = "outputs/sample_predictions"
#     # ---------------------------

#     # Ensure output directory exists
#     if output_dir: # Only create if output_path is not in the root
#         os.makedirs(output_dir, exist_ok=True) 

#     # Load the YOLO model
#     baseline_model = YOLO(baseline_model_path)
#     enhanced_model = YOLO(enhanced_model_path)

#     infer_pic(model, source_path, output_path)

# if __name__ == '__main__':
#     main()

from ultralytics import YOLO
import os
import cv2
import random  # <-- Added this import

def infer_pic(model, source_path, output_path):
    # Run inference on the source image
    try:
        results = model.predict(source=source_path, save=False)[0]
    except Exception as e:
        print(f"Error predicting on {source_path}: {e}")
        return

    # Get the annotated image as a NumPy array
    plot = results.plot()

    # Save the annotated image to the specified output path
    cv2.imwrite(output_path, plot)
    print(f"Prediction saved to {output_path}")

def main():
    # --- Hardcoded Variables ---
    baseline_model_path = "runs/detect/yolov12_baseline7/weights/best.pt"
    enhanced_model_path = "runs/detect/yolov12_enhanced2/weights/best.pt"
    baseline_source_path = "data/PCB_DATASET/yolo/test/images"
    enhanced_source_path = "data/PCB_DATASET/yolo/test_clahe/images"
    output_dir = "outputs/sample_predictions"
    num_samples = 5  # <-- Number of random pictures to pick
    # ---------------------------

    # Ensure output directory exists
    os.makedirs(output_dir, exist_ok=True) 

    # Load the YOLO models
    print("Loading models...")
    baseline_model = YOLO(baseline_model_path)
    enhanced_model = YOLO(enhanced_model_path)
    print("Models loaded.")

    # --- New Logic to Select and Process Random Images ---
    
    # 1. Get all image filenames from the baseline test directory
    try:
        all_images = [f for f in os.listdir(baseline_source_path) 
                      if os.path.isfile(os.path.join(baseline_source_path, f)) 
                      and f.lower().endswith(('.png', '.jpg', '.jpeg', '.bmp', '.webp'))]
    except FileNotFoundError:
        print(f"Error: Source directory not found at {baseline_source_path}")
        return

    if not all_images:
        print(f"Error: No images found in {baseline_source_path}")
        return

    # 2. Randomly pick 'num_samples' images
    # Use min() to avoid error if there are fewer images than num_samples
    num_to_pick = min(num_samples, len(all_images))
    if num_to_pick < num_samples:
        print(f"Warning: Found only {len(all_images)} images. Processing {num_to_pick} instead of {num_samples}.")
        
    selected_images = random.sample(all_images, num_to_pick)
    print(f"Selected random images: {selected_images}")

    # 3. Loop through selected images and run inference
    for i, img_filename in enumerate(selected_images, start=1):
        print(f"\n--- Processing Sample {i} ({img_filename}) ---")

        # Define paths for baseline model
        baseline_img_path = os.path.join(baseline_source_path, img_filename)
        baseline_output_path = os.path.join(output_dir, f"pred_baseline_{i}.jpg")
        
        # Define paths for enhanced model
        # Uses the *same filename* but from the *enhanced source folder*
        enhanced_img_path = os.path.join(enhanced_source_path, img_filename)
        enhanced_output_path = os.path.join(output_dir, f"pred_enhanced_{i}.jpg")

        # Run inference for baseline
        print(f"Running baseline inference on: {baseline_img_path}")
        infer_pic(baseline_model, baseline_img_path, baseline_output_path)

        # Run inference for enhanced
        print(f"Running enhanced inference on: {enhanced_img_path}")
        # Check if the corresponding enhanced file exists
        if not os.path.exists(enhanced_img_path):
            print(f"Warning: Enhanced image not found at {enhanced_img_path}. Skipping.")
        else:
            infer_pic(enhanced_model, enhanced_img_path, enhanced_output_path)

    print("\nProcessing complete.")


if __name__ == '__main__':
    main()