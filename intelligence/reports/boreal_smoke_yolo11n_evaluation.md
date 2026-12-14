# Boreal Smoke Detection Model — Evaluation Report

## 1. Model identification

- **Model:** YOLO11n
- **Task:** Drone-image smoke detection
- **Training dataset:** Boreal Forest Fire Dataset — Subset A
- **Dataset geography:** Finland
- **Dataset licence:** Creative Commons Attribution 4.0 (CC BY 4.0)
- **Training framework:** Ultralytics
- **Input image size:** 320 × 320
- **Training epochs:** 20
- **Evaluation date:** 5 December 2026

## 2. Dataset preparation and split

The dataset was prepared using source-video-grouped splitting to reduce the risk of related frames appearing across different subsets.

| Split | Images | Smoke-positive images | Empty images | Bounding boxes |
|---|---:|---:|---:|---:|
| Training | 3,342 | 3,170 | 172 | 3,302 |
| Validation | 841 | 794 | 47 | 828 |
| Held-out test | 766 | 729 | 37 | 732 |
| **Total** | **4,949** | **4,693** | **256** | **4,862** |

Five images with missing annotations were excluded after visual review because they contained smoke.

The source-video groups were separated between the three subsets.

## 3. Validation results

The following results were obtained on the validation split during model training:

| Metric | Validation result |
|---|---:|
| Precision | 0.936 |
| Recall | 0.896 |
| mAP@50 | 0.917 |
| mAP@50–95 | 0.616 |
| Inference speed | 15.6 ms/image |

These are validation results, not independent test results.

## 4. Independent held-out test results

The best trained checkpoint was evaluated separately on the 766-image held-out test split.

| Metric | Test result |
|---|---:|
| Precision | 0.8279 |
| Recall | 0.9066 |
| mAP@50 | 0.9061 |
| mAP@50–95 | 0.5290 |
| Inference speed | 21.5 ms/image |
| Test images | 766 |
| Ground-truth instances | 732 |

The held-out evaluation completed successfully using CPU inference.

### Interpretation

- The model detected a high proportion of annotated smoke objects on the held-out test set.
- Precision indicates that some predicted detections may be false positives.
- The lower mAP@50–95 compared with mAP@50 indicates that localization accuracy has room for improvement under stricter IoU thresholds.
- The independent test results are distinct from the validation results and should be used when reporting held-out performance.

## 5. Model checkpoint

Best checkpoint:

`intelligence/artifacts/boreal_smoke_yolo/boreal_smoke_yolo11n/weights/best.pt`

The checkpoint was evaluated without additional training during the held-out test run.

## 6. Evaluation artifacts

Ultralytics generated the following diagnostic files:

- `BoxF1_curve.png`
- `BoxPR_curve.png`
- `BoxP_curve.png`
- `BoxR_curve.png`
- `confusion_matrix.png`
- `confusion_matrix_normalized.png`
- `val_batch0_labels.jpg`
- `val_batch0_pred.jpg`
- `val_batch1_labels.jpg`
- `val_batch1_pred.jpg`
- `val_batch2_labels.jpg`
- `val_batch2_pred.jpg`

Evaluation output directory:

`runs/detect/intelligence/artifacts/boreal_smoke_yolo/held_out_test_evaluation/`

Note: Ultralytics uses `val_batch` in the diagnostic image filenames even when evaluating the explicitly selected test split. The reported metrics above were obtained with `split='test'`.

## 7. Limitations and responsible interpretation

1. The training and evaluation images originate from Finland, not Uttarakhand.
2. The reported metrics do not establish performance on Uttarakhand vegetation, terrain, weather, lighting or drone-camera conditions.
3. Local drone imagery and ground-truth annotations are required for Uttarakhand-specific validation.
4. Smoke-like visual patterns may produce false positives.
5. This model detects smoke-like visual objects in drone imagery. It does not independently confirm a forest fire.
6. It is not a satellite hotspot detector or a calibrated fire-probability model.
7. The model should be treated as an experimental supporting component until local validation is completed.

## 8. Conclusion

The YOLO11n Boreal smoke detector completed training, validation and independent held-out test evaluation.

Its held-out test mAP@50 was 0.9061, with precision 0.8279 and recall 0.9066.

The model is suitable for integration as an experimental drone-smoke detection component in VanDrishti AI, provided its international training-data origin and lack of Uttarakhand-specific validation are clearly disclosed.

---

**Status:** Training completed; validation completed; held-out test evaluation completed.  
**Next stage:** Unified drone inference integration and end-to-end testing.