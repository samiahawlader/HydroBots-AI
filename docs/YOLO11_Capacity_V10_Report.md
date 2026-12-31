# YOLO11 capacity comparison (V10)

The experiment compared YOLO11n V9 with pretrained YOLO11s and YOLO11m fine-tuned for 15 epochs at 768 pixels. Both new models used the same 5,917 training images and 1,162 validation images. They shared the same optimizer, learning schedule, and augmentation settings. The batch sizes were 4 and 2, respectively, due to the GPU allocation. Evaluation used the same 960-pixel inference procedure for every model. Source and split details are preserved in `results/capacity_v10/`.

## Validation (mAP50–95, %)

| Model | RF100-VL natural | FloatingWaste-I | PoTATO | Equal-weight mean |
|---|---:|---:|---:|---:|
| V9 (YOLO11n) | **43.03** | **47.00** | 48.13 | 46.05 |
| YOLO11s | 42.96 | 45.02 | **54.73** | **47.57** |
| YOLO11m | 41.21 | 44.78 | 54.11 | 46.70 |

## Independent tests (mAP50 / mAP50–95, %)

| Model | RF100-VL natural (171) | FloatingWaste-I (131) | PoTATO (978) | Regional (7) |
|---|---:|---:|---:|---:|
| V9 | 83.45 / 42.31 | 81.60 / 39.98 | 90.01 / 53.58 | 36.48 / 22.90 |
| YOLO11s | 86.64 / 43.75 | 83.49 / 38.63 | 95.01 / 59.92 | 63.36 / 29.74 |
| YOLO11m | 85.91 / 43.33 | 81.09 / 38.29 | 95.04 / 60.27 | 62.14 / 29.09 |

The selected model remains V9 under the predeclared per-domain preservation rule (validation mAP50–95 within one percentage point of V9 in every established domain, followed by highest equal-weight mean). YOLO11s has the strongest equal-weight mean on both validation and the three established independent test domains, and it improves the regional test. Its FloatingWaste-I validation score is 1.98 percentage points below V9. This makes it the leading research candidate for continued adaptation. YOLO11m is less suitable for the current speed-constrained rover and has a slightly lower cross-domain mean than YOLO11s. No new Raspberry Pi inference timing or physical collection measurements were made in this experiment.

The [Plastic Bottles in Rivers Dataset](https://github.com/m0-n/Plastic-Bottles-Dataset) was screened for low-oblique inland water and ordinary scene clutter. The final supplementary set includes 29 train images and seven independently held-out Bangladesh images from distinct capture sessions. Because seven images provide limited regional evidence, these measurements are exploratory. Additional candidate datasets were screened for camera angle and bottle-specific annotations. Regionally representative low-angle real-world footage remains valuable for further research.

## Reproduction and artifacts

- [Training pipeline](../training/mango_capacity_v10.py)
- [Dataset counts](../results/capacity_v10/dataset_counts.json)
- [Regional selection](../results/capacity_v10/regional_selection.json) and [manifest](../results/capacity_v10/regional_manifest.csv)
- [Validation scores](../results/capacity_v10/validation.json), [selection](../results/capacity_v10/selection.json), [independent tests](../results/capacity_v10/held_out_tests.json)
- [Small model training history](../results/capacity_v10/yolo11s_training.csv), [medium model training history](../results/capacity_v10/yolo11m_training.csv)
- [YOLO11s research model](../models/candidate_bottle_yolo11s_v10.pt), [YOLO11m research model](../models/candidate_bottle_yolo11m_v10.pt), [V9 deployment model](../models/selected_bottle_mango_v9.pt)
- [Model checksums](../models/SHA256SUMS.txt)
