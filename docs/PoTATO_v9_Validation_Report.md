# V9 multi-domain detector validation

V9 is the selected HydroBots bottle detector for low-angle inland-water camera trials. The experiment compared the established V4 detector, V8's PoTATO specialist, four parameter blends and a new four-epoch replay-trained candidate. Every candidate was evaluated at 960 pixels using the same single-class 101-point AP evaluator on the same validation partitions.

## Selection

V9 uses 85% of V8's parameters and 15% of V4's parameters. Model selection maximizes equally weighted mAP50–95 across three validation domains, subject to a maximum one-percentage-point decrease from V4 on each of the two earlier validation domains. Recording-day PoTATO splits were kept fixed. The replay candidate was trained from V8 at 768 pixels for four epochs, with 3,163 PoTATO and 5,175 earlier-domain training entries (1,725 replay images repeated three times), AdamW and an initial learning rate of 0.00005.

| Candidate | RF100-VL natural (438) | FloatingWaste-I (265) | PoTATO day 6 (459) | Eligible |
|---|---:|---:|---:|---|
| V4 | 43.71% | 46.85% | 7.47% | Yes |
| V8 | 42.38% | 46.20% | 49.05% | No |
| 50% V8 | 43.70% | 47.12% | 43.00% | Yes |
| 70% V8 | 43.40% | 47.26% | 46.56% | Yes |
| **85% V8 (V9)** | **43.03%** | **47.00%** | **48.13%** | **Yes** |
| 95% V8 | 42.73% | 46.54% | 48.77% | Yes |
| Four-epoch replay | 42.25% | 45.88% | 48.40% | No |

The percentages in this table are validation mAP50–95. V9 has the highest mean across the eligible candidates. The new replay training did not recover the earlier natural-domain score sufficiently.

## Independent held-out results

The test partitions were evaluated after selection. Each cell reports mAP50 / mAP50–95 using the same evaluator.

| Dataset | Images | V4 | V8 | V9 |
|---|---:|---:|---:|---:|
| RF100-VL natural | 171 | 84.41 / 43.39% | 84.04 / 42.53% | 83.45 / 42.31% |
| FloatingWaste-I | 131 | 84.18 / 40.20% | 80.63 / 39.34% | 81.60 / 39.98% |
| PoTATO day 7 | 978 | 64.73 / 30.15% | 90.36 / 54.28% | 90.01 / 53.58% |

V9 improves PoTATO test mAP50 by 25.28 percentage points over V4 and improves FloatingWaste-I over V8. V4 retains stronger natural and FloatingWaste-I test mAP50. V9's natural test mAP50–95 is 1.07 percentage points below V4, beyond the one-point validation tolerance by 0.07 points. The tolerance applies to validation, and the independent test result is disclosed without changing the selection. These datasets support a research benchmark; performance in Bangladesh still requires regional field trials.

## Tracking replay and deployment

All 70 FloW recordings have now been independently replayed with V9 in MangoLab. The exact sources and 7,704 decoded frames match the V4 benchmark. At 960 pixels V9 confirms targets in 66 videos and 3,956 frames, compared with V4's 55 videos and 1,240 frames. The optional 1280-pixel fallback confirms targets in 67 videos and 4,493 frames. The earlier three-clip comparison with V8 is also retained. See [full V9 FloW validation](FloW_V9_Validation_Report.md). There is no ground-truth target identity or physical collection success in this video replay.

The V9 NCNN export at 960 pixels scored 81.16% mAP50 and 39.37% mAP50–95 on the 131-image FloatingWaste-I test set. Pi 5 camera bench tests and supervised physical collection remain pending.

## Reproducibility

- Selected weights `models/selected_bottle_mango_v9.pt`.
- SHA-256 `e2c0b23f0fdd0f1d83b9f291f27a808c953693e10cd3540bac5f69a8badf020c`.
- NCNN export `models/selected_bottle_mango_v9_ncnn_model/`.
- Alternative model weights and replay optimizer checkpoints in `models/previous/potato_v9_candidates/`.
- Full precision metrics, training curves and per-frame tracking records in `results/potato_v9/`.
- Reproducible pipeline `training/mango_v9_refinement.py`, along with the executed MangoLab source and PoTATO preparation code.
- The source PoTATO archive was publisher-MD5 verified and contained 4,600 images and 12,378 bottle boxes. The recording-day split contains 3,163 train, 459 validation and 978 test images. See [PoTATO acquisition](PoTATO_Acquisition.md).
