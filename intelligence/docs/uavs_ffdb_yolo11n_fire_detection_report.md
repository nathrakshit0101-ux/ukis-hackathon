# VanDrishti AI — UAV Fire Detection Model Report

**Task:** UAV fire object detection  
**Dataset:** UAVs-FFDB  
**Model:** Ultralytics YOLO11n  
**Status:** Training completed; prototype evaluation recorded  
**Training date:** December 2026

## 1. Objective

Develop a computer-vision prototype that detects visible fire regions in RGB drone imagery. This model is intended to complement satellite-based fire intelligence by providing a separate image-based detection capability.

## 2. Dataset

UAVs-FFDB is a publicly available UAV fire dataset originating from Adana, Turkey.

| Split | Images | Fire bounding boxes |
|---|---:|---:|
| Training | 800 | — |
| Validation | 172 | 199 |
| Test | 173 | — |
| **Total** | **1,145** | **1,418** |

- One detection class: `fire`
- Images are RGB.
- Original annotations were converted into YOLO bounding-box format.
- Images were resized and letterboxed to 224 × 224 pixels.
- Split assignment used filename sequence ranges to reduce adjacent-frame leakage.

The split does not establish independent flight-session evaluation.

## 3. Model and training configuration

| Parameter | Value |
|---|---|
| Architecture | YOLO11n |
| Initial weights | `yolo11n.pt` |
| Epochs requested | 20 |
| Image size | 224 |
| Batch size | 2 |
| Device | CPU |
| Optimizer | AdamW |
| Random seed | 42 |
| Workers | 0 |
| Python | 3.13.7 |
| PyTorch | 2.15.0+cpu |
| Ultralytics | 8.4.226 |

**Hardware:** Intel Core i5-10210U CPU, 4 cores / 8 logical processors, approximately 7.8 GB RAM. CUDA was unavailable.

Training completed in approximately 0.657 hours (39.4 minutes).

## 4. Evaluation results

### Final epoch — epoch 20

| Metric | Result |
|---|---:|
| Precision | 0.95688 |
| Recall | 0.94472 |
| mAP@50 | 0.96513 |
| mAP@50–95 | 0.54602 |

### Best-checkpoint validation

| Metric | Result |
|---|---:|
| Precision | 0.976 |
| Recall | 0.945 |
| mAP@50 | 0.950 |
| mAP@50–95 | 0.550 |

Best-checkpoint validation used 172 images and 199 annotated instances.

The final-epoch and best-checkpoint results are separate evaluations. They should not be combined or presented as one metric set.

The relatively lower mAP@50–95 indicates that bounding-box localisation under stricter overlap requirements needs further evaluation.

## 5. Model artifacts

Best weights:

`intelligence/artifacts/uavs_ffdb_yolo/uavs_ffdb_fire_yolo11n/weights/best.pt`

Last-epoch weights:

`intelligence/artifacts/uavs_ffdb_yolo/uavs_ffdb_fire_yolo11n/weights/last.pt`

Training results:

`intelligence/artifacts/uavs_ffdb_yolo/uavs_ffdb_fire_yolo11n/results.csv`

Training configuration summary:

`intelligence/artifacts/uavs_ffdb_yolo/training_run_summary.json`

## 6. Limitations

1. Dataset imagery originates from Adana, Turkey, and does not establish performance in Uttarakhand forests.
2. The dataset split is sequence-based; independent flight-session generalisation has not been established.
3. Training and validation metrics do not establish operational field performance.
4. Performance under Uttarakhand-specific terrain, vegetation, lighting, smoke, camera altitude, and weather conditions remains untested.
5. The model detects visible fire objects in RGB images; it does not establish satellite hotspot detection, fire-risk probability, or incident verification.
6. The 20-epoch run is an initial prototype experiment, not a completed operational validation programme.

## 7. Intended role in VanDrishti AI

The model is a prototype UAV image-analysis component. Its outputs should be treated as candidate visual detections requiring review and corroboration.

It complements, rather than replaces:

- NASA FIRMS satellite thermal-anomaly observations.
- Sentinel-2 forest-condition and spectral-change screening.
- Environmental context from ERA5 reanalysis.
- Human verification and field reporting.

## 8. Future validation

Before operational use, the model requires:

- Authorised Uttarakhand UAV imagery.
- Independent flight-level train/validation/test splits.
- Evaluation across different forest types, seasons, lighting and terrain.
- False-positive and false-negative analysis.
- Confidence-threshold selection based on local validation.
- Human review before an alert is treated as a confirmed fire incident.

## 9. Conclusion

YOLO11n completed its initial 20-epoch training run on UAVs-FFDB and produced a saved best checkpoint. The recorded validation metrics demonstrate prototype performance on the supplied Turkish dataset.

This is an experimental UAV fire-detection capability. Uttarakhand-specific validation remains outstanding.
