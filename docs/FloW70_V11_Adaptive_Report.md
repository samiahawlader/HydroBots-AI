# Full FloW evaluation of adaptive V11 for Raspberry Pi

## Selection

Adaptive V11 at 960 pixels is the preferred hybrid for disarmed Raspberry Pi 5 benchmarking. It uses the selected V9 (YOLO11n) as the continuous detector and YOLO11s as a bounded search assistant. When V9 does not produce a strong detection for two frames and the previous target observation is unconfirmed, the secondary model may run for up to three frames with a 15-frame minimum interval between bursts. A search burst ends early when YOLO11s produces no detection at confidence 0.30 or greater. Both model checkpoints are already included in the repository. Their hashes match those used in MangoLab.

V9 remains the initial integrated-control default while device-specific latency and the physical collection system are evaluated. The recommended adaptive hybrid is fully available through an optional disarmed bench configuration.

## Full source-matched replay

All 70 original FloW videos, comprising 7,704 native frames, were decoded in MangoLab. Video CRC32, byte counts and expected and decoded frame counts were matched to the previous V9 and V11 results. The original V11 conservative and aggressive policies were rerun alongside adaptive V11 using the same primary detections and secondary inference when requested. Every original-policy aggregate metric for every clip reproduced exactly. All 23,112 policy frame records were validated and no motion commands were issued.

| Policy (960 pixels) | Confirmed videos | Detected frames | Observed target frames | Confirmed target frames | Sum of longest observed runs | Secondary calls |
|---|---:|---:|---:|---:|---:|---:|
| V9 | 66/70 | 6,576 | 5,519 | 3,956 | 2,984 | 0 |
| Original V11, 15-frame interval | 67/70 | 6,694 | 5,568 | 3,981 | 3,044 | 464 (6.02%) |
| Original V11, 8-frame interval | 68/70 | 6,759 | 5,641 | 4,003 | 3,072 | 742 (9.63%) |
| Adaptive V11, 15-frame interval | 67/70 | 6,640 | 5,554 | 3,987 | 3,056 | 247 (3.21%) |

Adaptive V11 retains every recording with a confirmed V9 target and recovers Sequence_142.avi. Compared with V9, it adds 31 confirmed frames and 35 observed frames. Compared with the original conservative V11, it preserves all 67 confirmed recordings and adds six confirmed frames overall, while reducing secondary inference by 217 calls (46.8%). It has 14 fewer observed target frames and six clips with fewer confirmed frames, two with more, and 62 with equal confirmed-frame counts. Compared with aggressive V11, adaptive V11 has 16 fewer confirmed frames and misses one formerly confirmed recording (Sequence_47.avi), while reducing secondary calls by 495 (66.7%).

The video metrics represent model-predicted target coverage and tracking continuity. FloW recordings in this evaluation lack independently verified frame-level bottle boxes and track identities, so the counts cannot establish detection precision, recall or successful collection.

## CPU performance

The earlier controlled MangoLab x86_64 bench used the same 129-frame Sequence_85.avi for all policies, with 960-pixel primary inference. All bench runs were disarmed.

| Policy | PyTorch approx. FPS | PyTorch p95 ms | NCNN approx. FPS | NCNN p95 ms |
|---|---:|---:|---:|---:|
| V9 | 6.21 | 198.4 | 2.11 | 501.6 |
| Original V11, 15-frame interval | 5.42 | 484.1 | 1.86 | 1,295.1 |
| Adaptive V11, 15-frame interval | 6.16 | 397.1 | 2.09 | 499.3 |

Adaptive V11 improved measured throughput by 13.5% in PyTorch and 12.2% in NCNN relative to the original conservative V11. Its predicted confirmed target coverage on the CPU proxy remained the same (23 frames in PyTorch and 26 in NCNN). The full-video search-call rate of only 3.21% supports the lower-cost policy. Actual Raspberry Pi performance must be measured on-device. The 250 ms stale-frame guard remains in force; hardware camera frame age and command latency must be verified before actuating the rover.

The earlier seven-image held-out Bangladesh proxy favors the 960-pixel secondary detector. Its limited sample size and static search-state design require further independent regional testing. See the [Pi optimization report](V11_Pi_Optimization_Report.md).

## Disarmed Raspberry Pi benchmark

```bash
python hydrobots_pi_camera_dryrun.py --camera --model models/selected_bottle_mango_v9.pt --secondary-model models/candidate_bottle_yolo11s_v10.pt --imgsz 960 --secondary-imgsz 960 --gap-frames 15 --burst-frames 3 --abort-empty-burst --device cpu --limit 100 --output runs/pi_v11_adaptive
```

For a V9 comparison, omit the secondary model and its search options. For an NCNN comparison, use the corresponding NCNN model directories. All commands use the disarmed bench path. Compare live camera processing latency and detection continuity on representative inland water, then validate the ESP32 command timeout and supervised collection behavior.

## Reproducibility

- [Full adaptive replay worker](../training/mango_v11_adaptive_full.py)
- [Matched result verifier](../training/compare_v11_adaptive.py)
- [Configuration and checkpoint hashes](../results/flow70_v11_adaptive/configuration.json)
- [Matched full-replay comparison](../results/flow70_v11_adaptive/matched_comparison.json)
- [Per-clip results](../results/flow70_v11_adaptive/clip_results.csv)
- [Original V9 results](../results/flow70_v9/aggregate.json)
- [Original V11 results](../results/flow70_v11_hybrid/aggregate.json)

The checked MangoLab results archive has SHA-256 c1d6f2d791e9d782f2557c7c83d953e3ef510bf35c95d778590ec5243d0a4aa3.