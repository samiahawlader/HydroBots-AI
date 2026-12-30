# V9 FloW full-video validation

The selected HydroBots V9 detector was replayed on all 70 original FloW inland-water video recordings in MangoLab. All 7,704 native frames were decoded. Each recording's source CRC-32, source byte count, expected frame count and actual decoded frame count match the previous V4 benchmark. No model retraining or target annotations were introduced during replay.

## Matched comparison

| Metric | V4 at 960 | V9 at 960 | V4 with fallback | V9 with fallback |
|---|---:|---:|---:|---:|
| Completed videos | 70 | 70 | 70 | 70 |
| Decoded frames | 7,704 | 7,704 | 7,704 | 7,704 |
| Videos with a confirmed predicted target | 55 | 66 | 61 | 67 |
| Frames with detections | 4,530 | 6,576 | 5,495 | 7,056 |
| Frames with observed target | 3,108 | 5,519 | 3,718 | 5,949 |
| Frames with confirmed target | 1,240 | 3,956 | 1,652 | 4,493 |
| Additional 1280-pixel inference frames | 0 | 0 | 4,843 | 2,053 |

At the base resolution V9 produces 2,716 more confirmed target frames and a net increase of 11 videos with confirmed targets. The optional fallback adds 537 confirmed frames to V9's base result, with additional inference on 2,053 frames. Both models use identical tracking and inference parameters. V9 confirms a predicted target in 12 previously unconfirmed V4 recordings at 960 pixels, while Sequence_47 loses its previous confirmation. With fallback, two videos lose their previous confirmations, and eight additional videos gain confirmation.

## Interpretation and deployment

The replay uses a confidence threshold of 0.10, NMS IoU of 0.50 and a 1280-pixel fallback when the 960-pixel prediction has no confidence of at least 0.30. V9 at 960 pixels remains the default Raspberry Pi detector. Actual Pi frame rate and the fallback latency must be measured on hardware. The videos provide realistic tracking continuity evidence, but lack ground-truth bottle identities and vehicle position; these counts measure predicted target confirmations, and physical autonomous collection requires supervised tests.

The deployment dry-run was repeated using both V9 formats with Sequence_85 in MangoLab. PyTorch and NCNN processed the same 129 frames, confirmed 23 and 25 frames respectively, and issued zero motor motion commands. The MangoLab CPU median processing times were 191.58 ms (PyTorch) and 485.14 ms (NCNN). These timings describe the university runtime. Actual Pi 5 measurements are required before selecting a hardware backend. The closed-loop controller and Pi–ESP32 protocol also passed all 9 and 21 software regression checks respectively. Full outputs are in `results/deployment_v9/`.

## Reproducibility and artifacts

- Model SHA-256 `e2c0b23f0fdd0f1d83b9f291f27a808c953693e10cd3540bac5f69a8badf020c`.
- `results/flow70_v9/` contains each video's summary and native-frame baseline/fallback records, aggregate results, run configuration and worker logs.
- `results/flow70_v9/matched_comparison.json` records the verified V4/V9 comparison, including gained and lost video confirmations.
- `training/mango_flow70_runner.py` implements the identical inference and target-lock policy used in both benchmarks.
- `training/prepare_flow_batches.py` creates checksum-verified transfers using the source inventory; `training/mango_flow70_v9_worker.py` resumes replay as source batches arrive.
- `training/compare_flow_replays.py` validates the complete source identity and decoded frame counts before comparing models.
- MangoLab output archive SHA-256 `a2d7dd0c8f32ebdb4a7cddd7310fd0576359f78c158ac3b03efa822a9849f578`.
