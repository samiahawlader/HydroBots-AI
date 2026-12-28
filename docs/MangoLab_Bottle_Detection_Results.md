# HydroBots bottle detection — MangoLab experiment v3

## Model selection

The selected checkpoint is `MangoLab_selected_bottle_mango_v3.pt`, a single-class YOLO11n detector operating at 768 × 768 input resolution. The initial training used 60 epochs on 2,058 training images. A second stage fine-tuned the model for 15 epochs on 1,500 images ranked for natural-water scenes, using a low learning rate. Training resumed successfully following a MangoLab runtime interruption.

| Candidate | Input | Natural validation mAP50 | Natural validation mAP50–95 | All validation mAP50–95 |
|---|---:|---:|---:|---:|
| Full-data model | 640 | 73.52% | 36.89% | 42.79% |
| Full-data model | 768 | 79.92% | 39.93% | 45.97% |
| Natural-water fine-tuned model | 640 | 75.42% | 37.27% | 42.64% |
| **Natural-water fine-tuned model** | **768** | **80.66%** | **40.53%** | **45.70%** |

Selection maximized natural-water validation mAP50–95, with a preference for smaller input resolution if it was within 0.5 percentage points of the best candidate. This kept the 768-pixel natural-water model.

## Held-out evaluation

| Metric | All test (277 images) | Natural-water subset (171 images) |
|---|---:|---:|
| Precision | 86.22% | 83.34% |
| Recall | 78.20% | 75.68% |
| mAP50 | 85.48% | 81.78% |
| mAP50–95 | 49.74% | 41.02% |
| MangoLab GPU inference time per image | 2.15 ms | 3.72 ms |

The tests use held-out partitions of the public RF100-VL floating-waste dataset, with a scene-ranking heuristic for the natural subset. The bottle class includes both glass and plastic bottles. Recording-session independence and local Bangladesh field performance remain unverified. The measured GPU inference time excludes other parts of the rover's sensing and control system.

## FloW video checks

Three unlabelled FloW clips were processed, and annotated prediction videos are in the experiment archive.

| Video | Sampled frames | Frames with a detection |
|---|---:|---:|
| Sequence_24 | 37 | 2 |
| Sequence_102 | 48 | 1 |
| Sequence_85 | 129 | 52 |

These are detection counts, so accuracy on the clips requires bottle annotations. The low detection count in the first two clips is a reason to inspect failures and evaluate with labelled, low-angle inland-water footage before deploying autonomy.

## Run inference

With Ultralytics installed on a machine with a compatible Python environment:

```bash
yolo predict model=MangoLab_selected_bottle_mango_v3.pt source=your_video.mp4 imgsz=768 conf=0.25 save=True
```

The 0.25 threshold is an initial demonstration setting. Calibrate it using labelled footage from the rover's actual camera before using detection to command motors.

## Backups

- `MangoLab_bottle_v3_results.tar.gz` contains the selected model, best and final weights from both stages, experiment code and runbook, train/validation curves, held-out results, provenance, annotated prediction videos and training log.
- `mango_bottle_v3_train01.tar`, `mango_bottle_v3_train02.tar`, `mango_bottle_v3_train03.tar` and `mango_bottle_v3_holdout.tar` preserve the complete prepared dataset (2,934 images), labels and partition metadata. Extract all four into the same project directory, retaining paths. Update absolute paths in YAML and split-list files if the project is restored to a different location.
- `HydroBots_Code_Backup.zip`, the notebooks, `hydrobots_train.py`, `mango_round3.py` and `HydroBots_GPU_Runbook.md` preserve the implementation and prior workflow.
- `MangoLab_Scaffold_Backup.tar.gz` preserves the original MangoLab project scaffold.
- `MangoLab_full_768_epoch0.pt` and `MangoLab_resume_checkpoints_01.tar.gz` through `MangoLab_resume_checkpoints_03.tar.gz` preserve all 12 full-stage and all three natural-stage periodic checkpoints with optimizer state. The latest natural-stage recovery point is also available individually as `MangoLab_natural_768_epoch10.pt`. Restore the relevant checkpoint to the intended run's `weights/last.pt` when resuming an interrupted stage, and confirm the original dataset and training configuration are available. A completed model can instead serve as the starting weights for a new fine-tuning experiment.
- `HydroBots_SHA256SUMS.txt` records checksums for the local backup files.
- The three original FloW video ZIPs remain in the user's Downloads folder. The videos are unlabelled and should be preserved separately from the detection training data.

All three periodic checkpoint archives and the results archive were verified against MangoLab's SHA-256 digests. The prepared dataset archives were checked for matching image and label counts. The final results and prepared dataset are backed up locally. Google Drive was signed out during the final export, so a new cloud copy of these files was not verified.

Selected weight SHA-256: `39310a56d42adffcdb523d5e2f0ffe95e933e598e59a67b478644d00bdf2eedc`

Results archive SHA-256: `c41ddfbfb30353655415c93a633bb136d6e8602a6be4416b1ca66bd3f2b2dadd`

## Next milestone

Collect and annotate low-mounted camera footage in varied inland water, including muddy and green water, glare and shadows, vegetation, moving debris, partial submersion and negative scenes. Reserve complete recording sessions or sites for an independent test set. Establish detector precision and recall, target stability, distance limits and real device latency before integrating target tracking, approach control, independent stopping and supervised autonomous collection.
