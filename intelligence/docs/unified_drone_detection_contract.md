# VanDrishti AI - Unified UAV Fire and Smoke Detection Contract

**Version:** 1.2  
**Date:** 5 December 2026  
**Status:** Implemented; single-image and 766-image batch inference tests passed  
**Scope:** UAV RGB imagery - visible fire and smoke candidate detection

## 1. Purpose

Provide a consistent output structure for two independently trained object-detection models:

- **Fire detector:** UAVs-FFDB YOLO11n, trained on international fire imagery.
- **Smoke detector:** Boreal Forest Fire Subset A YOLO11n, trained on international smoke imagery.

The models operate independently. Their confidence scores must not be treated as directly comparable or combined into a single probability.

## 2. Input

The inference script accepts:

- One supported image, or
- A directory containing supported images.

Supported formats: JPG, JPEG, PNG, BMP, TIF and TIFF.

Each input image is processed by both detectors.

Original input images are preserved; the inference workflow does not modify them.

## 3. Detection-level output

Each candidate detection contains the following schema fields:

| Field | Meaning |
|---|---|
| `detection_id` | Unique detection record identifier |
| `image_name` | Source image filename |
| `model_id` | Identifier of the model producing the detection |
| `detected_class` | Predicted class: `fire` or `smoke` |
| `confidence` | Model-specific confidence score between 0 and 1 |
| `bounding_box` | Structured bounding-box object |
| `image_width` | Original image width in pixels |
| `image_height` | Original image height in pixels |
| `inference_timestamp` | UTC inference timestamp in ISO 8601 format |
| `verification_status` | `UNVERIFIED_CANDIDATE` |

The bounding-box object uses:

- `format`: `xyxy`
- `coordinate_space`: `original_image_pixels`
- `values`: `[x_min, y_min, x_max, y_max]`

The implementation also retains compatibility fields:

- `detector`
- `class`
- `class_id`
- `bbox_xyxy_pixels`
- `coordinate_format`

These compatibility fields do not replace the schema fields.

## 4. Image-level output

Each processed image record contains:

- Image filename and source path
- Original image dimensions
- Inference timestamp
- Fire candidate count
- Smoke candidate count
- Candidate detection records
- Image-level status
- Interpretation and validation disclaimer

Possible image-level statuses:

- `CANDIDATE_DETECTION`: at least one model returned a detection above its configured threshold.
- `NO_MODEL_DETECTION`: neither model returned a detection above its configured threshold.
- `PROCESSING_ERROR`: image processing failed.

`NO_MODEL_DETECTION` does not mean that the image is fire-free or smoke-free.

Failed images are recorded separately in the output summary.

## 5. Output files

The inference workflow produces:

- `unified_detection_results.json` - image-level summary, detection records, processing status and model information.
- `unified_detection_results.csv` - tabular records for each model and image.

The CSV includes detection identity, model identity, class, confidence, image path, image dimensions, timestamp, verification status and bounding-box coordinates.

When a model returns no candidate for an image, its CSV row contains the model identity and `NO_MODEL_DETECTION` status, with detection-specific fields left blank. Such a row is not a detection.

Default output directory:

`intelligence/outputs/unified_drone_detection/`

## 6. Default inference configuration

| Setting | Fire detector | Smoke detector |
|---|---:|---:|
| Model | YOLO11n | YOLO11n |
| Input size | 224 | 320 |
| Confidence threshold | 0.25 | 0.25 |
| Device | CPU | CPU |

Thresholds are configurable. They are starting values, not calibrated operational thresholds.

Model checkpoints are loaded from the paths defined in the project configuration and inference implementation.

## 7. Model evaluation status

### Fire detector

- Dataset: UAVs-FFDB.
- Training: completed.
- Dataset validation: completed.
- Validation results: precision 0.976, recall 0.945, mAP50 0.950, mAP50-95 0.550.
- Independent held-out test evaluation: not established.
- Uttarakhand field validation: not performed.

### Smoke detector

- Dataset: Boreal Forest Fire Subset A.
- Training: completed.
- Dataset validation: completed.
- Independent held-out test: completed on 766 images containing 732 ground-truth instances.
- Held-out test results:
  - Precision: 0.827854
  - Recall: 0.906621
  - mAP50: 0.906091
  - mAP50-95: 0.528977
- Uttarakhand field validation: not performed.

These metrics describe evaluation on the respective international datasets. They must not be represented as Uttarakhand field-performance measurements.

## 8. Interpretation and limitations

1. Outputs are visual candidate detections, not verified fire incidents.
2. The two confidence scores come from separate models and are not directly comparable.
3. Fire and smoke detections may refer to the same visible event; do not count them automatically as separate incidents.
4. The models use international datasets and have not been validated on representative Uttarakhand field imagery.
5. Dataset-level validation and held-out test metrics do not establish field accuracy.
6. A missing detection does not establish the absence of fire or smoke.
7. Satellite thermal observations from NASA FIRMS remain a separate evidence source and must not be merged with UAV detections without an explicit spatial and temporal association procedure.
8. Human or authorised ground verification is required before classifying an observation as a confirmed incident.
9. Model confidence is not a calibrated probability of fire, smoke, incident severity or operational risk.

## 9. Backend integration

Suggested endpoint:

`POST /api/intelligence/drone-detections`

The backend may accept an uploaded image or a reference to an authorised stored image, invoke the inference service and persist the resulting candidate detections.

Suggested response envelope:

```json
{
  "status": "success",
  "task": "uav_fire_smoke_candidate_detection",
  "image": {
    "filename": "example.jpg"
  },
  "summary": {
    "fire_candidates": 0,
    "smoke_candidates": 0
  },
  "detections": [],
  "interpretation": "Candidate visual detections only; not verified incidents."
}
```

This endpoint and response envelope are proposed integration guidance. They are not an implemented backend API.

The backend should preserve model identity, detection identifiers, original-image coordinates, timestamps and verification status. It should distinguish an empty detection result from a processing failure.

## 10. Frontend display guidance

Display:

- Fire and smoke as distinct detection categories.
- Model confidence separately for each detection.
- Bounding boxes over the original image.
- Image date and location only when supplied by trusted metadata.
- A visible candidate/unverified status.
- Processing errors separately from successful no-detection results.

Do not display model confidence as fire probability, incident severity or verified threat level.

## 11. Implementation and validation status

| Component | Status |
|---|---|
| Fire model training and dataset validation | Completed |
| Smoke model training and dataset validation | Completed |
| Smoke independent held-out evaluation | Completed |
| Model registry | Updated |
| Unified inference implementation | Implemented |
| Python syntax check | Passed |
| Fire and smoke checkpoint loading | Passed |
| Single-image smoke inference test | Passed |
| Single-image fire and smoke inference test | Passed |
| JSON and CSV generation | Passed |
| Output-field and bounding-box inspection | Passed |
| 766-image directory inference test | Passed |
| Batch JSON summary validation | Passed |
| Batch CSV consistency validation | Passed |
| Selected detection visual review | Completed |
| Mixed-format batch testing | Not yet separately established |
| Backend endpoint implementation | Pending |
| Frontend integration and end-to-end testing | Pending |
| Uttarakhand field validation | Pending |

### 11.1 Single-image integration tests

**Smoke test:**

- Input: one Boreal held-out test image.
- Images processed: 1.
- Processing failures: 0.
- Fire candidate boxes: 0.
- Smoke candidate boxes: 1.
- Smoke candidate confidence: 0.863674.
- Original image dimensions: 4096 x 2160.
- Output JSON and CSV generated successfully.

**Fire and smoke test:**

- Input: one UAVs-FFDB test image (`efi_301.png`).
- Images processed: 1.
- Processing failures: 0.
- Fire candidate boxes: 1.
- Smoke candidate boxes: 1.
- Both candidate records were retained with separate model identities.
- The fire prediction was visually reviewed against the available fire annotation.
- The additional smoke prediction is not classified as a false positive because the source annotation does not establish exhaustive smoke labelling.

### 11.2 Multi-image batch integration test

- Input directory: Boreal Forest Fire Subset A held-out test images.
- Images discovered: 766.
- Images processed: 766.
- Images failed: 0.
- Fire candidate boxes: 346.
- Smoke candidate boxes: 726.
- JSON schema version: 1.0.
- JSON summary validation: passed.
- CSV rows: 1,599.
- Unique images in CSV: 766.
- Fire candidate rows: 346.
- Smoke candidate rows: 726.
- JSON and CSV candidate counts agree.

The CSV contains both candidate detection rows and model/image status rows. Its total row count is therefore not the number of detections.

### 11.3 Preserved test evidence

The batch results are preserved separately from the default inference output directory:

- `intelligence/reports/drone_inference_tests/boreal_test_directory_unified_results.json`
- `intelligence/reports/drone_inference_tests/boreal_test_directory_unified_results.csv`

Single-image fire and smoke integration evidence:

- `intelligence/reports/drone_inference_tests/uavs_ffdb_efi301_unified_results.json`
- `intelligence/reports/drone_inference_tests/uavs_ffdb_efi301_unified_results.csv`

These are inference integration tests, not additional accuracy evaluations or evidence of Uttarakhand field performance.

## 12. Contract principle

Preserve the source, model identity, confidence, image coordinates and uncertainty of every candidate observation. Never convert an unverified visual detection into a confirmed incident without appropriate verification.