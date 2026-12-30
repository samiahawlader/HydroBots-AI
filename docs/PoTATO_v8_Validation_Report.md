# PoTATO V8 full transfer validation

## Dataset and method

The checksum-verified PoTATO release contains 4,600 colour frames and 12,378 bottle boxes. The corresponding paper reports 12,380 boxes. All released image–annotation pairs were validated, and the actual release counts are used here. The images were acquired from a boat-mounted camera on inland freshwater. RGB was reconstructed from the original sensor mosaic; the label geometry was preserved.

Recording days 1–5 (3,163 images) were used for training. Day 6 (459 images) was used for validation and day 7 (978 images) for testing. The existing original-domain training images were included with balanced replay. Ten fine-tuning epochs started from the selected YOLO11n v4 model, with AdamW, a 768-pixel training input, and 960-pixel validation input. Every epoch preserved its latest and best checkpoint in persistent project storage. The test set was evaluated after model selection.

## Held-out results

| Dataset | Images | V4 mAP50 | V8 mAP50 | V4 mAP50–95 | V8 mAP50–95 |
|---|---:|---:|---:|---:|---:|
| PoTATO validation, day 6 | 459 | 11.83% | 80.86% | 7.47% | 49.05% |
| PoTATO test, day 7 | 978 | 64.73% | 90.36% | 30.15% | 54.28% |
| RF100-VL natural-water validation | 438 | 84.75% | 83.26% | 43.71% | 42.38% |
| FloatingWaste-I validation | 265 | 88.62% | 87.62% | 46.85% | 46.20% |

V8 improved the independent PoTATO test mAP50 by 25.63 percentage points and mAP50–95 by 24.14 points, demonstrating a substantial improvement on the new camera domain. The natural-water validation mAP50–95 declined by 1.33 points, beyond the predeclared tolerance of one percentage point. The general-purpose V4 detector remains the selected deployment model and V8 is included as a research candidate for low-angle freshwater scenes. The test scores apply to the PoTATO recording-day holdout. Actual Bangladesh field performance and collection success require physical tests.

## Reproduce and deploy for comparison

- General deployment model `models/selected_bottle_mango_v4.pt`
- PoTATO specialist candidate `models/previous/potato_v8_candidate.pt`
- Resumable model checkpoints `models/previous/potato_v8_checkpoints/`
- Results and per-image manifest `results/potato_v8/`
- Acquisition and training scripts `training/download_potato.py`, `training/mango_potato_v8.py`

The V8 candidate SHA256 is `0f2dad38d5c74938241c67736272513f4e781a85b4fa69e96f46b15d45be4cf6`.

A disarmed camera comparison can use the existing Raspberry Pi dry-run command with `--model models/previous/potato_v8_candidate.pt`. Both models use the same YOLO11n architecture. Measure camera-to-command latency and detection behaviour before changing the live rover configuration.

Dataset citation: Batista et al., *PoTATO: A Dataset for Analyzing Polarimetric Traces of Afloat Trash Objects*, ECCV 2024 Workshops, 2025. [Paper](https://doi.org/10.1007/978-3-031-91569-7_13) and [dataset](https://zenodo.org/records/17117218), CC BY 4.0.
