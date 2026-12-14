from pathlib import Path
import json
from datetime import datetime, timezone

from ultralytics import YOLO

ROOT = Path(__file__).resolve().parents[2]

DATA_YAML = (
    ROOT / "intelligence" / "data" / "processed"
    / "drone_datasets" / "boreal_subset_a"
    / "yolo_dataset" / "boreal_smoke.yaml"
)

ARTIFACTS = ROOT / "intelligence" / "artifacts" / "boreal_smoke_yolo"

MODEL_NAME = "yolo11n.pt"
RUN_NAME = "boreal_smoke_yolo11n"

EPOCHS = 20
IMAGE_SIZE = 320
BATCH_SIZE = 2
SEED = 42

if not DATA_YAML.is_file():
    raise FileNotFoundError(DATA_YAML)

ARTIFACTS.mkdir(parents=True, exist_ok=True)

print("BOREAL SMOKE DETECTOR TRAINING")
print("------------------------------")
print(f"Dataset: {DATA_YAML}")
print(f"Initial model: {MODEL_NAME}")
print(f"Epoch limit: {EPOCHS}")
print(f"Image size: {IMAGE_SIZE}")
print(f"Batch size: {BATCH_SIZE}")
print("Device: CPU")
print("Workers: 0")
print("\nLoading pretrained YOLO11n...")

model = YOLO(MODEL_NAME)

print("MODEL LOAD: PASS")
print("\nStarting training...")

model.train(
    data=str(DATA_YAML),
    epochs=EPOCHS,
    imgsz=IMAGE_SIZE,
    batch=BATCH_SIZE,
    device="cpu",
    workers=0,
    patience=5,
    optimizer="AdamW",
    seed=SEED,
    deterministic=True,
    pretrained=True,
    amp=False,
    cache=False,
    save=True,
    save_period=5,
    plots=True,
    val=True,
    close_mosaic=5,
    project=str(ARTIFACTS),
    name=RUN_NAME,
    exist_ok=False,
    verbose=True,
)

run_dir = Path(model.trainer.save_dir)
best_weights = run_dir / "weights" / "best.pt"
last_weights = run_dir / "weights" / "last.pt"

if not best_weights.is_file():
    raise FileNotFoundError(
        f"Best checkpoint was not created: {best_weights}"
    )

print("\nTRAINING FINISHED")
print(f"Best checkpoint: {best_weights}")
print(f"Last checkpoint: {last_weights}")

# Evaluate the selected best checkpoint on the held-out test videos.
# The test split is not used during training or model selection.
print("\nEvaluating once on the held-out TEST split...")

best_model = YOLO(str(best_weights))

test_metrics = best_model.val(
    data=str(DATA_YAML),
    split="test",
    imgsz=IMAGE_SIZE,
    batch=BATCH_SIZE,
    device="cpu",
    workers=0,
    plots=True,
    project=str(ARTIFACTS),
    name=f"{RUN_NAME}_test_evaluation",
    exist_ok=True,
)

box_metrics = test_metrics.box

summary = {
    "project": "VanDrishti AI",
    "dataset": "Boreal Forest Fire Subset A",
    "task": "UAV RGB smoke object detection",
    "model": "YOLO11n",
    "pretrained_weights": MODEL_NAME,
    "training_configuration": {
        "epochs_max": EPOCHS,
        "image_size": IMAGE_SIZE,
        "batch_size": BATCH_SIZE,
        "device": "CPU",
        "workers": 0,
        "optimizer": "AdamW",
        "patience": 5,
        "seed": SEED,
    },
    "test_evaluation": {
        "precision": float(box_metrics.mp),
        "recall": float(box_metrics.mr),
        "map50": float(box_metrics.map50),
        "map50_95": float(box_metrics.map),
    },
    "paths": {
        "run_directory": str(run_dir),
        "best_weights": str(best_weights),
        "last_weights": str(last_weights),
        "test_evaluation_directory": str(test_metrics.save_dir),
    },
    "limitations": [
        "Dataset imagery is from Finland, not Uttarakhand.",
        "Video-group separation reduces frame leakage but does not establish independent flight or operator generalisation.",
        "Test metrics measure performance on the held-out dataset only.",
        "The model is a smoke-detection prototype, not a verified fire incident detector.",
        "Local field validation is still required.",
    ],
    "completed_utc": datetime.now(timezone.utc).isoformat(),
}

summary_path = run_dir / "boreal_smoke_training_summary.json"

summary_path.write_text(
    json.dumps(summary, indent=2),
    encoding="utf-8",
)

print("\nHELD-OUT TEST METRICS")
print("--------------------")
print(f"Precision: {box_metrics.mp:.4f}")
print(f"Recall: {box_metrics.mr:.4f}")
print(f"mAP50: {box_metrics.map50:.4f}")
print(f"mAP50-95: {box_metrics.map:.4f}")

print(f"\nTraining summary: {summary_path}")
print(f"Best model: {best_weights}")
print("\nBOREAL SMOKE TRAINING AND TEST EVALUATION: COMPLETE")