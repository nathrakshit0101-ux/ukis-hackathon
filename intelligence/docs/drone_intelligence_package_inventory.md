# VanDrishti AI - Drone Intelligence Package Inventory

**Version:** 1.1  
**Date:** 5 December 2026  
**Status:** Both models trained; unified single-image and batch inference implemented and tested

## 1. Fire detection model

- Model: YOLO11n
- Dataset: UAVs-FFDB
- Task: Visible fire object detection in RGB drone imagery
- Checkpoint: `intelligence/artifacts/uavs_ffdb_yolo/uavs_ffdb_fire_yolo11n/weights/best.pt`
- Training: Completed
- Validation precision: 0.976
- Validation recall: 0.945
- Validation mAP50: 0.950
- Validation mAP50-95: 0.550
- Independent held-out test evaluation: Not established
- Local Uttarakhand field validation: Not performed

## 2. Smoke detection model

- Model: YOLO11n
- Dataset: Boreal Forest Fire Subset A
- Task: Visible smoke detection in RGB drone imagery
- Checkpoint: `intelligence/artifacts/boreal_smoke_yolo/boreal_smoke_yolo11n/weights/best.pt`
- Training: Completed
- Validation precision: 0.936
- Validation recall: 0.896
- Validation mAP50: 0.917
- Validation mAP50-95: 0.616
- Independent held-out test: Completed
- Held-out test images: 766
- Held-out ground-truth instances: 732
- Held-out test precision: 0.827854
- Held-out test recall: 0.906621
- Held-out test mAP50: 0.906091
- Held-out test mAP50-95: 0.528977
- Local Uttarakhand field validation: Not performed

## 3. Supporting integration files

- `scripts/run_unified_drone_detection.py`
- `configs/drone_model_registry.json`
- `docs/unified_drone_detection_contract.md`
- `docs/unified_drone_output_schema.json`
- `docs/drone_intelligence_package_inventory.md`
- `reports/drone_model_validation_status.json`

## 4. Dataset preparation evidence

- UAVs-FFDB classification and detection datasets prepared and validated.
- Boreal Subset A group-separated train, validation and test splits prepared.
- Five smoke-positive images with missing annotations excluded from the prepared dataset.
- Original source archives and extracted images preserved.
- Dataset split separation was used to reduce source-video leakage between training, validation and test subsets.

## 5. Unified inference implementation

The unified inference script loads both independently trained detectors and processes either a single image or a directory of images.

**Default configuration:**

| Setting | Fire detector | Smoke detector |
|---|---:|---:|
| Model | YOLO11n | YOLO11n |
| Input size | 224 | 320 |
| Confidence threshold | 0.25 | 0.25 |
| Device | CPU | CPU |

**Supported image formats:** JPG, JPEG, PNG, BMP, TIF and TIFF.

**Output formats:**

- JSON with image-level summaries and detection records.
- CSV with model/image status and candidate detection records.

**Output directory:**

`intelligence/outputs/unified_drone_detection/`

## 6. Integration test evidence

### 6.1 Single-image smoke test

- One Boreal held-out image processed.
- Zero processing failures.
- One smoke candidate and zero fire candidates.
- JSON and CSV generated and inspected.

### 6.2 Single-image fire and smoke test

- One UAVs-FFDB test image processed.
- Zero processing failures.
- One fire candidate and one smoke candidate.
- Both model outputs retained independently.
- Fire prediction visually reviewed against its available annotation.

### 6.3 Full directory batch test

Input: Boreal held-out test image directory.

| Measurement | Result |
|---|---:|
| Images discovered | 766 |
| Images processed | 766 |
| Images failed | 0 |
| Fire candidate boxes | 346 |
| Smoke candidate boxes | 726 |
| JSON schema version | 1.0 |
| CSV rows | 1,599 |
| Unique CSV images | 766 |
| CSV fire candidate rows | 346 |
| CSV smoke candidate rows | 726 |

JSON and CSV summary counts were checked and found consistent.

**Preserved evidence:**

- `reports/drone_inference_tests/boreal_test_directory_unified_results.json`
- `reports/drone_inference_tests/boreal_test_directory_unified_results.csv`
- `reports/drone_inference_tests/uavs_ffdb_efi301_unified_results.json`
- `reports/drone_inference_tests/uavs_ffdb_efi301_unified_results.csv`

These results establish that the unified inference workflow executes and produces consistent outputs on the tested images. They do not establish local field accuracy or additional model evaluation metrics.

## 7. Operational limitations

- Both drone datasets originate outside Uttarakhand.
- Dataset metrics are not local field-performance measurements.
- The fire model has not yet had an independent held-out test evaluation.
- Model confidence scores are independent and must not be combined.
- Drone detections are unverified visual candidates.
- Ground verification is required before an incident is treated as confirmed.
- A no-detection result does not establish the absence of fire or smoke.
- Satellite thermal observations remain a separate evidence source.
- Backend and frontend integration have not yet been completed.
- Mixed-format directory testing and Uttarakhand field validation remain outstanding.

## 8. Remaining work

1. Complete any remaining robustness checks on unified inference, including mixed-format directory testing if required.
2. Keep the model registry, output schema, contract and validation reports consistent with the implemented package.
3. Implement AI/ML-side automated NASA FIRMS NRT ingestion and reprocessing.
4. Extend source-aware refresh to suitable new Sentinel-2 scenes, available weather updates and newly uploaded drone imagery.
5. Complete end-to-end new-data handling tests and document execution, scheduling and limitations.
6. Complete licensing, provenance, reproducibility and deployment-readiness checks.
7. Finalise and push the integration-ready intelligence package to the existing UKIS_HACKATHON repository.

## 9. Integration boundary

The AI/ML package supplies candidate detections, model identity, confidence, image coordinates, timestamps and verification status.

Backend persistence, API endpoints, alert/history services and frontend/GIS presentation are separate integration responsibilities. Their implementation must preserve the uncertainty and provenance of the AI/ML outputs.