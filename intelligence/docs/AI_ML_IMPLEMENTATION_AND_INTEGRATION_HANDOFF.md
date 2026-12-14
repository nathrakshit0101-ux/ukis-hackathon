# VanDrishti AI — AI/ML Implementation and Integration Handoff

**Project:** UKIS Hackathon — PS ID P009  
**Project title:** AI for Forest Health and Fire Intelligence  
**Platform:** VanDrishti AI  
**Workstream:** AI/ML Intelligence Layer  
**Status:** AI/ML prototype developed; backend/frontend integration and end-to-end platform testing remain pending.  
**Last updated:** 13 December 2026

---

## 1. Project objective

VanDrishti AI is a geospatial intelligence platform designed to analyse satellite, weather, and drone data to identify potential forest-fire activity, monitor ecosystem change, and support timely conservation decisions across Uttarakhand.

The AI/ML workstream provides:

- Satellite-derived fire-observation and forest-change indicators.
- Weather-based fire-weather screening.
- Drone-based fire and smoke object detection.
- Structured, traceable outputs for backend ingestion and GIS presentation.
- Model evaluation, data provenance, validation reports, and documented limitations.

The platform distinguishes between sensor observations, model predictions, and confirmed incidents. Automated outputs are candidate intelligence for review, not ground-truth declarations.

## 2. System architecture and data flow

The AI/ML workstream contains four intelligence components:

1. **Fire observation intelligence:** NASA FIRMS VIIRS thermal detections, spatial aggregation, candidate event generation, and refresh.
2. **Forest-health intelligence:** Copernicus Sentinel-2 spectral indices and change-patch screening.
3. **Weather context:** ERA5-derived daily weather features and a fixed-baseline relative fire-weather screening index.
4. **Drone intelligence:** Separate fire and smoke object-detection models exposed through a unified inference interface.

The intended platform flow is:

1. Acquire permitted source data.
2. Preserve raw source snapshots and provenance.
3. Validate, preprocess, and transform the data.
4. Run the relevant intelligence pipeline or model.
5. Produce structured, timestamped outputs with source and model metadata.
6. Pass outputs to the backend through agreed contracts.
7. Display mapped candidate observations and supporting context in the frontend.
8. Allow human review and verification.

The backend and frontend/GIS layers are separate team responsibilities. This document describes the AI/ML outputs and integration requirements for those layers.

## 3. Data sources and governance

### 3.1 Sources retained in the intelligence workflow

| Source | Purpose | Licence / use notes |
|---|---|---|
| NASA FIRMS VIIRS | Satellite thermal-anomaly observations | NASA open-data terms; retain source attribution and acquisition metadata. |
| Copernicus Sentinel-2 L2A | Multispectral forest-health indicators | Copernicus data; retain attribution and source metadata. |
| ERA5 / Copernicus | Historical weather context | Follow applicable Copernicus Products licence and attribution requirements. |
| ESA WorldCover 2021 | Reference land-cover information | CC BY 4.0; attribution required. |
| UAVs-FFDB | Drone fire-detection training and evaluation | Mendeley Data, CC BY 4.0; dataset DOI and attribution required. |
| Boreal Forest Fire Subset A | Drone smoke-detection training and evaluation | Fairdata, CC BY 4.0; dataset DOI and attribution required. |

### 3.2 Sources excluded from production outputs

The following datasets are excluded from the production pipeline and public release:

- Bhuvan / NRSC NICES data and derived products.
- The FSI archival fire dataset.

They were excluded because the required usage and redistribution permissions were not established for this project.

Their data and derivatives must not be included in public repository outputs, deployed services, public maps, or reported production results.

### 3.3 Governance requirements

Before public release:

- Maintain a dataset licence and attribution register.
- Include source names, provider links, licence terms, access dates, and intended use.
- Verify redistribution rights for model weights and derived artifacts separately.
- Do not publish credentials, API keys, restricted source data, or unapproved raw datasets.
- Preserve source and processing provenance for generated outputs.

## 4. NASA FIRMS fire-observation intelligence

### 4.1 Source and coverage

The pipeline uses NASA FIRMS VIIRS NOAA-21 observations, including Standard Processing (SP) archive observations and Near Real-Time (NRT) observations.

Processing includes:

- Uttarakhand boundary filtering.
- A 5 km spatial grid in EPSG:32644.
- Spatial grouping and candidate fire-event generation.
- Source-aware summaries.

The historical processed dataset contains **45,464 Uttarakhand-filtered observations**:

- 45,092 SP observations.
- 372 NRT observations.
- Date coverage: 1 March 2023 to 30 November 2026.

The state grid contains 1,639 cells.

### 4.2 Candidate-event processing

The fire-intelligence workflow produces:

- Spatially grouped observations.
- Grid-level summaries.
- Daily clusters.
- Candidate fire events.
- Observation-to-event and observation-to-patch associations.
- Source-aware summaries and contextual features.

The event outputs are classified as `UNVERIFIED_CANDIDATE`.

FIRMS thermal anomalies are not confirmed fires. They may be affected by industrial heat, other thermal sources, observation conditions, and sensor limitations. A missing detection does not prove that no fire occurred.

### 4.3 Automated NRT refresh

The refresh workflow is implemented in:

`intelligence/scripts/run_firms_nrt_refresh.py`

The workflow:

- Requests a rolling five-day VIIRS NOAA-21 NRT window.
- Saves timestamped raw snapshots.
- Filters observations against the Uttarakhand boundary.
- Preserves existing NRT ledger records.
- Deduplicates and upserts observations using observation identity fields.
- Combines the NRT ledger with the SP archive.
- Rebuilds downstream fire-intelligence outputs.
- Writes refresh status and logs.

Important output locations:

- Raw snapshots: `intelligence/data/raw/firms_nrt_snapshots/`
- NRT ledger: `intelligence/data/processed/firms_uttarakhand_noaa21_nrt_ledger.csv`
- Refresh status: `intelligence/data/processed/firms_nrt_refresh_status.json`
- Logs: `intelligence/reports/firms_nrt_refresh_logs/`

A Windows Task Scheduler task named **VanDrishti FIRMS NRT Refresh** was configured to run periodically.

The first refresh retrieved 45 source rows, none of which fell inside Uttarakhand. Independent spatial checking confirmed that these observations were outside the state boundary. The existing 372-row NRT ledger was preserved.

This was a legitimate empty update, not evidence of a filtering failure. A successful refresh means the workflow completed; it does not mean new fires were detected.

**Operational limitation:** The scheduled task depends on the computer being available and logged in under its configured interactive execution conditions. Continuous cloud operation has not been established.

## 5. Sentinel-2 forest-health intelligence

### 5.1 Source and processing

The forest-health workflow uses Copernicus Sentinel-2 Level-2A imagery accessed through Microsoft Planetary Computer STAC.

The processing uses:

- B04 and B08 for vegetation-index calculations.
- B11 and B12 for moisture and burn-related indices.
- Scene Classification Layer (SCL) masking.
- Valid-pixel checks and nodata handling.
- Windowed raster processing.
- A 20 m output grid for processed indices.

Generated indicators include:

- NDVI — vegetation greenness.
- NDMI — vegetation moisture-related signal.
- NBR — burn-related spectral response.

These indices are indicators of spectral conditions. They are not direct measurements of tree mortality, deforestation, or confirmed fire damage.

### 5.2 Processing and change screening

The original October and November 2026 selection included 30 scenes across 15 MGRS tiles.

The incremental selector subsequently added 14 December 2026 month-to-date scenes, producing 44 selected scenes in total.

The latest 44-scene processing batch reported:

- 30 existing scenes skipped.
- 13 newly processed scenes successful.
- 1 scene failed: tile 43RGN.

The original 43RGN scene did not provide usable valid pixels within the Uttarakhand overlap. An alternative scene was investigated, but a remote Cloud-Optimized GeoTIFF read error prevented its recovery. The production manifest and existing validated outputs were preserved.

The failed scene must be documented as a processing gap. It must not be described as successfully processed.

### 5.3 Change-patch outputs

The existing validated four-neighbour change-patch export contains 216 large candidate patches.

These patches are screening results, not verified forest-loss events. They can be affected by:

- Seasonal vegetation changes.
- Moisture variation.
- Cloud and shadow conditions.
- Snow and terrain effects.
- Atmospheric differences.
- Image acquisition dates and resampling.
- Incomplete reference land-cover coverage.

ESA WorldCover 2021 was used as a reference layer where available. It does not constitute a complete, current ground-truth forest boundary for Uttarakhand.

The successful existing export must be preserved. A failed alternative export must not overwrite it.

### 5.4 Interpretation

Use descriptions such as:

- Spectral change candidate.
- Forest-health screening indicator.
- Potential vegetation or moisture change.
- Candidate patch requiring review.

Do not label a patch as confirmed deforestation, forest degradation, tree mortality, or fire damage without independent verification.

## 6. ERA5 weather intelligence

### 6.1 Weather data

The weather pipeline uses ERA5 historical weather data accessed through the Open-Meteo Historical Weather API.

The original daily dataset contains:

- 78 Uttarakhand sampling locations.
- Historical coverage beginning 1 March 2023.
- 106,548 original location-date records through 25 November 2026.

An incremental refresh added 312 valid records for 26–29 November 2026, giving **106,860 combined daily records through 29 November 2026**.

The incremental ledger preserves the new records separately from the original historical dataset.

### 6.2 Derived weather features

The feature pipeline derives weather-context variables, including:

- Temperature.
- Relative humidity.
- Vapour pressure deficit.
- Wind conditions.
- Rolling precipitation.
- Days since rainfall.

A fixed-baseline relative fire-weather screening index was also generated.

The baseline uses historical reference data and fixed scoring thresholds. Incremental processing preserved historical scores.

### 6.3 Interpretation and limitations

The index is a relative weather-screening indicator. It is not a calibrated fire probability, a fire forecast, or a confirmed risk measurement.

The sampling locations represent a spatial approximation of weather conditions. They are not direct measurements at every 5 km fire-grid cell or every forest patch.

Missing weather values are retained as unavailable rather than silently imputed.

## 7. Integrated FIRMS and weather context

The FIRMS-weather integration associates satellite detection grid-days with available weather and fixed-baseline screening context.

The latest incremental integration produced **23,949 grid-day rows**, representing 45,460 FIRMS observations within the shared period.

Key validation results:

- No duplicate grid-day records.
- No missing assigned weather location or weather model.
- Unavailable index values were retained.
- Missing precipitation windows were not silently filled.
- The maximum distance between a grid assignment and its nearest weather sampling location was approximately 38 km.

The maximum assignment distance is an important spatial limitation. Weather context must not be presented as a precise local measurement at the fire observation.

Forest-patch weather context was also generated using patch-grid and detection-day associations. The latest summary contains 216 patches, with weather context available for 209 and unavailable for 7.

This is historical context on associated detection days, not continuous weather monitoring at each patch.

## 8. Drone fire and smoke intelligence

Two separate object-detection models were trained using external drone datasets. Their metrics must be reported independently because they were trained on different datasets, classes, and input settings.

Neither model has been validated as an operational Uttarakhand field detector.

### 8.1 Fire detector — UAVs-FFDB

**Dataset:** UAVs-FFDB, Mendeley Data, CC BY 4.0.

The dataset contains drone imagery from Turkey. It was processed into a YOLO-compatible fire-detection dataset with sequence-aware splitting.

The fire model:

- Architecture: YOLO11n.
- Training: 20 epochs.
- Input size: 224 pixels.
- Training environment: CPU.
- Best checkpoint:  
  `intelligence/artifacts/uavs_ffdb_yolo/uavs_ffdb_fire_yolo11n/weights/best.pt`

Validation results:

| Metric | Result |
|---|---:|
| Precision | 0.976 |
| Recall | 0.945 |
| mAP50 | 0.950 |
| mAP50-95 | 0.550 |

The validation split contained 172 images and 199 fire instances.

An independent held-out test evaluation has not been completed for this model. Its reported results are validation metrics only.

### 8.2 Smoke detector — Boreal Forest Fire Subset A

**Dataset:** Boreal Forest Fire Subset A, Fairdata, CC BY 4.0.

The dataset contains drone imagery from Finland. Source-video grouping was used to reduce leakage between training, validation, and test splits.

The final prepared dataset contains:

- 4,949 images.
- 4,693 smoke-positive images.
- 256 verified negative images.
- 4,862 smoke bounding boxes.
- 31 source-video groups.

Split:

| Split | Images | Smoke-positive images | Negative images |
|---|---:|---:|---:|
| Train | 3,342 | 3,170 | 172 |
| Validation | 841 | 794 | 47 |
| Held-out test | 766 | 729 | 37 |

The smoke model:

- Architecture: YOLO11n.
- Input size: 320 pixels.
- Training: 20 epochs, resumed from the saved checkpoint.
- Training environment: CPU.
- Best checkpoint:  
  `intelligence/artifacts/boreal_smoke_yolo/boreal_smoke_yolo11n/weights/best.pt`

Validation results:

| Metric | Result |
|---|---:|
| Precision | 0.936 |
| Recall | 0.896 |
| mAP50 | 0.917 |
| mAP50-95 | 0.616 |

Independent held-out test results:

| Metric | Result |
|---|---:|
| Precision | 0.828 |
| Recall | 0.907 |
| mAP50 | 0.906 |
| mAP50-95 | 0.529 |

The held-out evaluation used 766 test images and 732 ground-truth smoke instances.

These are results on the Boreal dataset's held-out split. They must not be described as Uttarakhand field performance.

### 8.3 Smoke bounding-box localization audit

A separate validation-set localization audit examined 762 matched predictions across 841 validation images.

The audit reported:

- Mean IoU: approximately 0.831.
- Median IoU: approximately 0.852.
- Mean predicted-to-ground-truth area ratio: approximately 1.075.
- 25 of 762 matched boxes (3.28%) had an area ratio greater than 1.5.

The 25 larger-area cases were concentrated in two source sequences:

- `evoDJI_0001`: 19 cases.
- `evoDJI_0007`: 6 cases.

A separate inference run using the same checkpoint and settings reproduced the original IoU values for all 25 cases. This confirms reproducibility of the predictions, not correctness of the boxes.

#### Visual review findings

The validation outlier contact sheet was reviewed. Ground-truth boxes are shown in green and model predictions in red.

The visual review indicates that some predictions extend noticeably beyond the annotated smoke regions. In several examples, the predicted box includes substantial surrounding sky, forest, or other background.

The issue is particularly visible in multiple frames from `evoDJI_0001`. Similar over-localization is visible in some `evoDJI_0007` frames.

Smoke has diffuse boundaries, so the exact annotation boundary is not always unambiguous. Nevertheless, the visible extensions in several examples support a genuine localization weakness in this subset of predictions.

**Audit conclusion:** The smoke geometry issue has been investigated and characterised, but it has not been corrected. The current model has a measurable minority of oversized bounding-box predictions. This must be documented as a known limitation.

No retraining or held-out test-set tuning was performed as part of this audit. The current checkpoint and previously measured validation and held-out test metrics remain unchanged.

Visual audit artifacts:

`intelligence/reports/boreal_smoke_validation_outlier_visuals/validation_outlier_contact_sheet.jpg`

`intelligence/reports/boreal_smoke_validation_outlier_visuals/validation_outlier_visual_comparison.csv`

### 8.4 Drone model limitations

- UAVs-FFDB fire imagery originates from Turkey.
- Boreal smoke imagery originates from Finland.
- Local Uttarakhand drone validation has not been performed.
- Fire and smoke confidence scores are produced by separate models and are not directly comparable.
- A detector output is a candidate prediction, not a confirmed incident.
- A lack of detections does not prove that no fire or smoke is present.
- Environmental differences, camera altitude, image resolution, weather, vegetation, and smoke appearance can affect performance.
- The smoke detector has a documented minority of oversized localization predictions.

## 9. Unified drone inference interface

The two drone models are exposed through a common inference workflow.

Main implementation:

`intelligence/scripts/run_unified_drone_detection.py`

Model registry:

`intelligence/configs/drone_model_registry.json`

Output schema:

`intelligence/docs/unified_drone_output_schema.json`

Integration contract:

`intelligence/docs/unified_drone_detection_contract.md`

Package inventory:

`intelligence/docs/drone_intelligence_package_inventory.md`

### 9.1 Supported workflow

The unified inference script supports:

- Single-image inference.
- Directory/batch inference.
- Fire and smoke model loading through the registry.
- Model-specific image sizes.
- CPU inference.
- Per-image detection records.
- JSON and CSV output.
- Unique detection identifiers.
- Original image dimensions.
- Detection timestamps.
- Per-model candidate counts.
- Failure reporting.

The model registry identifies the models as prototype models and records their validation status and limitations.

### 9.2 Completed tests

The unified inference workflow was tested on:

- A Boreal held-out test image.
- A UAVs-FFDB fire image.
- The full 766-image Boreal held-out test directory.

The full directory test reported:

| Result | Count |
|---|---:|
| Images discovered | 766 |
| Images processed | 766 |
| Images failed | 0 |
| Fire candidate boxes | 346 |
| Smoke candidate boxes | 726 |
| CSV detection rows | 1,599 |

The batch outputs were saved under:

`intelligence/reports/drone_inference_tests/`

These are integration and inference tests. The candidate counts are not additional accuracy metrics and must not be presented as such.

## 10. AI/ML integration requirements

The backend and frontend teams should consume AI/ML outputs through the existing schema and contract files rather than independently interpreting model-specific files.

### 10.1 Required detection record information

Where applicable, each drone detection record should preserve:

- Unique detection ID.
- Source image identifier and filename.
- Detection timestamp.
- Model ID and model version.
- Detection class.
- Confidence score.
- Bounding box coordinates.
- Original image width and height.
- Image or source-data reference.
- Candidate/verification status.
- Processing status and relevant error details.

The exact field names, data types, and coordinate conventions must follow:

`intelligence/docs/unified_drone_output_schema.json`

Do not change the schema independently in the frontend or backend. If a change is needed, agree on it across the teams and update the contract and examples together.

### 10.2 Candidate status and verification

Automated detections should remain marked as unverified candidates until a suitable verification process changes their status.

The frontend should visually distinguish:

- Satellite thermal observations.
- Drone model predictions.
- Weather screening indicators.
- Spectral change candidates.
- Human-verified incidents, if such verification data is available.

A model confidence score must not be displayed as a probability of a real fire unless the model has been calibrated for that interpretation.

### 10.3 Expected integration tests

The team should test:

1. Backend acceptance of valid JSON and CSV-derived records.
2. Schema validation and rejection of malformed records.
3. Correct model and source attribution.
4. Correct coordinate and bounding-box interpretation.
5. Duplicate detection handling.
6. Missing and unavailable values.
7. Processing failures and error reporting.
8. Frontend display of candidate and verification status.
9. Map placement and spatial filtering.
10. Refresh behaviour when new data arrives.

## 11. Remaining AI/ML work before release

The following items remain outstanding or require final confirmation:

1. Implement and test inference for newly uploaded drone imagery, if this is part of the agreed backend upload workflow.
2. Finalise the dataset licence and attribution register.
3. Prepare concise model cards and provenance documentation for both drone models.
4. Confirm model-weight redistribution and release permissions.
5. Test the integration contract with the backend and frontend.
6. Run end-to-end tests using representative satellite, weather, and drone outputs.
7. Verify that excluded Bhuvan/NRSC NICES and FSI data and derivatives are not present in production exports or public release files.
8. Run repository security, secrets, and large-file checks.
9. Commit and push the approved integration-ready files to the existing project repository.

The Sentinel-2 43RGN scene remains a documented processing gap. Repeated recovery attempts are not a priority unless a specific integration requirement makes that scene essential.

The smoke localization audit is complete as an investigation. The limitation is documented; it should not be described as corrected.

## 12. Reproducibility and repository structure

The main project repository is:

`https://github.com/nidhyati-bisht-2026/UKIS_HACKATHON`

The AI/ML implementation is maintained under:

`intelligence/`

Important subdirectories include:

- `intelligence/scripts/` — processing, training, refresh, and inference scripts.
- `intelligence/configs/` — model and processing configurations.
- `intelligence/data/` — raw and processed datasets.
- `intelligence/artifacts/` — model checkpoints and training artifacts.
- `intelligence/reports/` — validation, processing, and inference reports.
- `intelligence/docs/` — integration contracts, inventories, and documentation.

For reproducibility:

- Preserve source scripts and configurations.
- Record dataset version and source.
- Record model checkpoint identity and configuration.
- Keep validation and held-out test results separate.
- Preserve raw source snapshots where permitted.
- Record processing dates and output paths.
- Do not include credentials or unapproved raw datasets in GitHub.

The public repository should contain only files approved for redistribution. Large raw datasets should not be committed merely to make the project appear complete.

## 13. Overall status and interpretation

VanDrishti AI has a functioning AI/ML prototype with:

- NASA FIRMS fire-observation processing and scheduled NRT refresh.
- Sentinel-2 forest-health indices and change-patch screening.
- ERA5 weather feature processing and relative fire-weather screening.
- Integrated FIRMS, weather, and forest-patch context.
- A trained UAV fire detector with validation results.
- A trained Boreal smoke detector with validation and independent held-out test results.
- A documented smoke bounding-box localization limitation.
- A unified drone inference interface, registry, schema, contract, and batch-test outputs.

However, the AI/ML prototype is not yet a fully integrated operational forest-monitoring platform.

The principal limitations are:

- No independent local Uttarakhand field validation of the drone models.
- No independent held-out test result for the UAVs-FFDB fire model.
- One failed Sentinel-2 December scene for tile 43RGN.
- Weather values are sampled and spatially approximated.
- Spectral change patches are not confirmed forest-loss events.
- FIRMS thermal observations are not confirmed fires.
- The smoke detector has a documented minority of oversized bounding-box predictions.
- Full backend/frontend integration and end-to-end platform testing remain pending.

**Release description:** VanDrishti AI is an AI/ML geospatial intelligence prototype with evaluated model components, automated data-refresh workflows, and integration-ready output contracts. Its outputs are candidate observations and screening indicators requiring appropriate interpretation and, where necessary, human verification.

---

**End of document**