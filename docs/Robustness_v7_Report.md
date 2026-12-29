# V7 inland-water robustness validation

## Method

Eight fine-tuning epochs in MangoLab started from the selected YOLO11n v4 weights. The original mixed training partition contained 1,725 labelled images, and 862 randomly selected training images received simulated reduced contrast, glare, motion blur or low light. The 438 natural-water and 265 external validation images were held out from fine-tuning. The two models were evaluated at 960 pixels with matched 101-point average precision and identical simulated conditions. Synthetic conditions are controlled perturbations of photographs and require real-world confirmation.

## Results

| Validation domain | Condition | V4 mAP50–95 | V7 mAP50–95 |
|---|---|---:|---:|
| Natural | Clean | 43.71% | 42.94% |
| Natural | Murky contrast | 41.19% | 40.74% |
| Natural | Glare | 43.50% | 42.56% |
| Natural | Motion blur | 40.50% | 41.36% |
| Natural | Low light | 42.85% | 42.25% |
| External | Clean | 46.85% | 47.50% |
| External | Murky contrast | 45.65% | 45.97% |
| External | Glare | 46.90% | 47.29% |
| External | Motion blur | 38.78% | 41.51% |
| External | Low light | 47.55% | 47.42% |

The candidate preserves clean AP within one percentage point on both validation domains. Its mean stress AP improvement is 0.27 percentage points, below the predefined 0.50-point selection threshold. The 960-pixel v4 model therefore remains the deployment default. The v7 weights are archived as a research candidate, with the strongest improvement under simulated motion blur.

The candidate SHA256 is `1d6d730a2d7b73cc2332fa7a1246c69ad8ae1e45f66990f6d66890dea0893ebe`.

See `results/robust_v7/` for all detailed detection metrics and the training CSV. The dataset screening is available in [Additional Inland-Water Datasets](Additional_Inland_Water_Datasets.md).

## Confidence calibration

Eight detection thresholds from 0.15 to 0.50 were evaluated across all ten domain-condition combinations. Mean F1 at 0.30 was 82.69%, while 0.35 reached 82.89%. With the predefined minimum F1 improvement of 0.50 percentage points and per-condition precision protection, 0.30 remains selected. The controller movement safeguards are retained. Full measurements are in `results/robust_v7/confidence_calibration.json`.

