# VanDrishti AI — Drone Dataset Provenance

## 1. UAVs-FFDB — Fire detection

- **Source:** Mendeley Data, UAVs-FFDB
- **Dataset DOI:** 10.1016/j.dib.2024.110706
- **Collection location:** Adana, Turkey
- **Imagery:** RGB drone images
- **Task used:** Visible fire object detection
- **Prepared images:** 1,145
- **Bounding boxes:** 1,418
- **Classes used:** Fire
- **Licence:** Creative Commons Attribution (CC BY), as stated by the dataset source
- **Model:** YOLO11n
- **Evaluation:** Dataset validation split

The model demonstrates a trained prototype for detecting visible fire objects in UAV RGB imagery. It has not been validated on Uttarakhand field imagery.

## 2. Boreal Forest Fire — Smoke detection

- **Source:** Boreal Forest Fire dataset, Subset A
- **Collection locations:** Evo, Heinola, Karkkila and Ruokolahti, Finland
- **Imagery:** RGB UAV images
- **Task used:** Visible smoke object detection
- **Prepared images:** 4,949
- **Smoke-positive images:** 4,693
- **Verified empty images:** 256
- **Bounding boxes:** 4,862
- **Problematic smoke-positive images excluded:** 5
- **Model:** YOLO11n
- **Evaluation:** Group-separated held-out test split, pending training completion
- **Licence:** CC BY 4.0, as stated by the dataset source

Images were separated by source-video group to reduce leakage between training, validation and test splits. Five smoke-positive images with missing annotations were excluded from the prepared dataset; original files were preserved.

## 3. Interpretation and limitations

- Both datasets were collected outside Uttarakhand.
- Their metrics measure performance on their respective dataset splits, not Uttarakhand field performance.
- Drone RGB detection is separate from satellite thermal hotspot monitoring.
- Fire and smoke detections are candidate visual observations, not confirmed incidents.
- No detection does not establish that a fire or smoke event is absent.
- Local deployment requires authorised local imagery, field validation and operational verification.

## 4. Project role

These datasets support prototype development of two complementary visual detection capabilities: visible fire and visible smoke in drone imagery. They do not replace FIRMS satellite observations or independent ground verification.