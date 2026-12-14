
# VanDrishti AI — Burned-Area Segmentation Model Report

## 1. Model overview

- Model: VanDrishti U-Net
- Architecture: Encoder-decoder U-Net with skip connections
- Input: RGB drone imagery
- Input dimensions: 256 × 256 pixels
- Output: Binary burned-area segmentation mask
- Framework: PyTorch
- Training hardware: NVIDIA Tesla T4 GPU

## 2. Dataset

Training used the BurnedAreaUAV public dataset.

- Origin: Portugal
- Source: DJI Phantom 4 Pro RGB video of a prescribed burn
- Training pairs: 180
- Validation pairs: 46
- Official supplied test pairs: 23
- Total prepared pairs: 249

The dataset is not Uttarakhand imagery. It is used as a prototype dataset for developing and evaluating the RGB burned-area segmentation pipeline.

## 3. Training configuration

- Maximum epochs: 30
- Completed epochs: 30
- Optimizer: AdamW
- Initial learning rate: 0.0001
- Weight decay: 0.0001
- Loss: 0.5 BCE + 0.5 Dice loss
- Batch size: 4
- Image size: 256 × 256
- Prediction threshold: 0.5
- Best checkpoint: Epoch 30

The best checkpoint was selected using validation loss. The official supplied test set was reserved for final evaluation.

## 4. Evaluation results

### Official supplied test split

| Metric | Result |
|---|---:|
| Test loss | 0.0966 |
| Dice | 0.9636 |
| Intersection over Union | 0.9297 |
| Precision | 0.9592 |
| Recall | 0.9680 |

Test samples: 23 image-mask pairs.

These results describe performance on the supplied Portuguese prescribed-burn video dataset only.

## 5. Validation and independence limitations

The supplied training and test frames originate from the same video. Temporal independence between the training, validation and official test samples has not been established.

The validation split uses chronological contiguous blocks from the supplied training frames. It is not an independent geographic or video-sequence validation.

Consequently, these scores must not be interpreted as evidence of generalisation to Uttarakhand forests or operational wildfire conditions.

## 6. Intended use

The model demonstrates a prototype RGB drone-image segmentation capability.

Potential future applications include:
- Identifying candidate burned regions in drone imagery.
- Supporting post-fire visual assessment.
- Producing segmentation masks for GIS review.
- Supporting future integration with a drone imagery processing API.

## 7. Known limitations

- No Uttarakhand drone imagery has been used for validation.
- No independent local ground-truth burned-area dataset is available.
- RGB imagery does not provide NIR-based vegetation indices.
- The dataset represents a prescribed burn, not a representative sample of Uttarakhand wildfire conditions.
- Image resizing to 256 × 256 changes the original 16:9 aspect ratio.
- Model outputs require visual and geographic verification before operational use.

## 8. Artifacts

Location: `intelligence/artifacts/burned_area_unet/`

- `best_vandrishti_unet.pth`
- `official_test_metrics.json`
- `official_test_visual_comparison.png`
- `training_history.csv`
- `training_summary.json`

## 9. Responsible reporting

This is an experimentally trained burned-area segmentation prototype.

Its reported evaluation metrics are dataset-specific. It is not a validated Uttarakhand wildfire detection model, a fire-risk probability model, or an operational forest monitoring service.
