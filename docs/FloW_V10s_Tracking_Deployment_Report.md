# V10 YOLO11s versus V9 FloW video and deployment benchmark

## Full video comparison

Both detectors were evaluated on all 70 original FloW recordings. Every video CRC32, source byte count, expected and decoded frame count was matched to the prior V9 run. All 7,704 native frames were evaluated at 960 pixels and under the conditional 1280-pixel fallback policy. Both runs used the same confidence, intersection-over-union and target-lock settings; the fallback ran when the standard detector had no box at confidence 0.30 or above.

| Metric | V9, 960 | YOLO11s, 960 | V9, fallback | YOLO11s, fallback |
|---|---:|---:|---:|---:|
| Videos with confirmed targets | 66/70 | **69/70** | 67/70 | **70/70** |
| Frames with detections | 6,576 | 6,336 | 7,056 | 6,961 |
| Frames with observed targets | 5,519 | 5,255 | 5,949 | 5,693 |
| Frames with confirmed targets | **3,956** | 3,450 | **4,493** | 4,022 |
| Sum of longest observed runs (frames) | **2,984** | 2,907 | **3,533** | 3,340 |
| Sum of distinct observed track IDs | 125 | 124 | 126 | 136 |
| Motion commands | 0 | 0 | 0 | 0 |

YOLO11s confirms targets in three additional recordings at both policies, with no previously confirmed recording lost. V9 provides 506 more confirmed frames at 960 and 471 more with the fallback. Conditional high-resolution inference was invoked 2,053 times for V9 and 2,471 times for YOLO11s. The videos lack independently annotated bottle identities and positions, so these are predicted tracking and continuity measurements; they cannot establish true detection accuracy, ID switches or physical collection success.

## Raspberry Pi deployment software benchmark

The two PyTorch models and their 960-pixel FP32 NCNN exports were replayed sequentially on the same 129-frame FloW recording in MangoLab after GPU evaluation completed. The disarmed controller, serial-protocol simulation and zero-motion assertion ran for each frame. Timings exclude the first frame for the reported median, p95 and approximate FPS. These results are a university x86_64 CPU software proxy with the assigned resource limits; actual Raspberry Pi 5 hardware timing and camera/ESC tests remain pending. The initial concurrent run is also retained in `deployment/` for reproducibility.

| Model/backend | Frames | Confirmed frames | Median ms | p95 ms | Approx. FPS | Motion frames |
|---|---:|---:|---:|---:|---:|---:|
| V9 PyTorch | 129 | 23 | 194.1 | 206.1 | 5.67 | 0 |
| YOLO11s PyTorch | 129 | 4 | 393.5 | 483.2 | 2.66 | 0 |
| V9 NCNN | 129 | 25 | 502.9 | 590.3 | 1.95 | 0 |
| YOLO11s NCNN | 129 | 7 | 910.3 | 998.2 | 1.07 | 0 |

## Deployment decision

V9 remains the default for initial rover deployment because it maintains stronger predicted lock continuity on FloW, preserves all established validation domains, and processes the disarmed video faster on both tested CPU backends. YOLO11s remains a research candidate because its independent low-angle image performance and video-level target coverage improve on V9. Run both on the actual Raspberry Pi 5 using the disarmed camera test in the README, then measure Pi-specific latency, tracking and collection outcomes before changing the default model.

The NCNN binary and parameter files are preserved from the tested exports. Their generated standalone helpers now resolve model files relative to themselves; the candidate metadata and exported summary paths are made portable in the repository. The PyTorch and NCNN reference weights themselves were untouched.

## Artifacts and reproduction

- [Matched comparison](../results/flow70_v10s/matched_comparison.json), [all 70 per-video measurements](../results/flow70_v10s/clip_results.csv), [aggregate](../results/flow70_v10s/aggregate.json)
- [Prior V9 replay](../results/flow70_v9/aggregate.json)
- [Isolated CPU benchmark](../results/flow70_v10s/deployment_isolated/comparison.json), [initial concurrent benchmark](../results/flow70_v10s/deployment/deployment_comparison.json)
- [Replay worker](../training/mango_flow70_v10_worker.py), [common runner](../training/mango_flow70_runner.py), [isolated CPU runner](../training/mango_v10_pi_isolated.py), [disarmed camera benchmark](../hydrobots_pi_camera_dryrun.py)
- [V9 PyTorch](../models/selected_bottle_mango_v9.pt), [V9 NCNN](../models/selected_bottle_mango_v9_ncnn_model/), [YOLO11s PyTorch](../models/candidate_bottle_yolo11s_v10.pt), [YOLO11s NCNN](../models/yolo11s_ncnn_model/), [model checksums](../models/SHA256SUMS.txt)

The original recordings are available from the FloW dataset. In the MangoLab project, the replay worker processes the original source-verified batches (created with `prepare_flow_batches.py`), preserves frame-level tracking results, and deletes consumed temporary transfer copies. The comparison JSON verifies source identity against the previous run. The CPU benchmark script reproduces the sequential disarmed tests with the same project directory layout.
