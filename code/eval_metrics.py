import json
from ultralytics import YOLO

def eval_model(model, yaml_path, output_name):
    metrics = model.val(data="data/PCB_DATASET/yolo/" + yaml_path, split="test", save = False)
    # Your list of class names (the order MUST match your dataset's)
    class_names = ['missing_hole', 'mouse_bite', 'open_circuit', 'short', 'spur', 'spurious_copper']

    # --- This is the dictionary structure you will build ---
    final_metrics = {
        "overall": {
            "map_50": metrics.box.map50.item(),
            "mean_precision": metrics.box.mp.item(),
            "mean_recall": metrics.box.mr.item(),
            "mean_f1_score": (metrics.box.mp.item() * metrics.box.mr.item() * 2) / (metrics.box.mp.item() + metrics.box.mr.item() + 1e-6)  # F1 score formula
        },
        "per_class": {}
    }

    # --- Fill in per-class metrics ---
    for idx, class_name in enumerate(class_names):
        ap_50 = metrics.box.ap50[idx].item()
        precision = metrics.box.p[idx].item()
        recall = metrics.box.r[idx].item()
        f1_score = metrics.box.f1[idx].item()

        final_metrics["per_class"][class_name] = {
            "ap_50": ap_50,
            "precision": precision,
            "recall": recall,
            "f1_score": f1_score
        }
    # --- Save to JSON file ---
    with open("metrics/" + output_name, "w") as f:
        json.dump(final_metrics, f, indent=4)

def main():
    baseline_model = YOLO("runs/detect/yolov12_baseline7/weights/best.pt")
    eval_model(baseline_model, "data.yaml", "results_baseline.json")

    enhanced_model = YOLO("runs/detect/yolov12_enhanced2/weights/best.pt")
    eval_model(enhanced_model, "data_clahe.yaml","results_enhanced.json")

if __name__ == '__main__':
    main()