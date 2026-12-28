# FloW full-video validation

## Experiment

The selected single-class YOLO11n detector was evaluated on all 70 available FloW videos in MangoLab. Every original AVI frame was decoded at native resolution, and all decoded frame counts matched the source metadata. Source video CRC32 and byte sizes matched the dataset inventory. No physical movement was enabled during replay.

The two inference policies used identical model weights and target-lock parameters. The baseline processes frames at 960 pixels. The experimental policy runs a second inference at 1280 pixels when the baseline has no detection with confidence of at least 0.30, and merges detections using non-maximum suppression at IoU 0.50.

## Video replay

| Measure | 960 baseline | Adaptive 1280 fallback |
|---|---:|---:|
| Videos tested | 70 | 70 |
| Frames decoded | 7,704 | 7,704 |
| Frames with detections | 4,530 | 5,495 |
| Observed target frames | 3,108 | 3,718 |
| Confirmed target frames | 1,240 | 1,652 |
| Videos with a confirmed target | 55 | 61 |
| Movement commands | 0 | 0 |

The fallback was invoked on 4,843 frames (62.86%). It increased predicted confirmed target frames by 412 (33.23%) and video-level coverage by six clips. These are qualitative prediction metrics from unlabelled footage. Quantitative tracking precision, ID switches and collection success require ground-truth tracks and physical testing.

## Labelled validation

A matched 101-point AP evaluation was performed on 703 independently labelled validation images from RF100-VL Floating Waste (natural subset) and FloatingWaste-I. Both policies used the same images, annotations, weights, AP thresholds and scoring implementation.

| Dataset | Images | Instances | Baseline mAP50 | Fallback mAP50 | Baseline mAP50–95 | Fallback mAP50–95 |
|---|---:|---:|---:|---:|---:|---:|
| RF100-VL Floating Waste, natural | 438 | 700 | 84.75% | 84.54% | 43.71% | 43.61% |
| FloatingWaste-I | 265 | 537 | 88.62% | 88.76% | 46.85% | 46.90% |

## Model selection

The 960-pixel v4 model remains selected for deployment. The fallback gives more predicted tracks in video replay but has mixed, very small changes in labelled AP and requires an additional inference on many video frames. It remains an experimental inference policy for further research. No model weights were changed. The v4 model's previously measured published inland-water test performance is 85.11% mAP50 and 40.64% mAP50–95 using the established test evaluation.

The selected model SHA256 is `1e5be01ec849e5611d9172604cfc089b7aa57477f36161cdaca6df021623324b`.

The next research validation requires manually annotated, site-separated rover-camera footage from local inland water environments, reporting detection AP, tracking identity continuity, acquisition latency and physical collection success. Physical deployment must follow the Raspberry Pi and ESP32 calibration and supervised water-test protocol described in the repository.

## Reproducibility

The benchmark source is `training/mango_flow70_runner.py`. The `results/flow70/` directory contains the model configuration, aggregate JSON, clip-level CSV, per-policy frame CSVs and labelled policy results. The full MangoLab result archive is backed up in Google Drive alongside the selected model, prepared datasets and earlier training checkpoints.
