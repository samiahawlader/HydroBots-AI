# V11 hybrid tracking and deployment comparison

V9 runs on every frame at 960 pixels, with YOLO11s assisting reacquisition after two consecutive weak or missed detections and an unconfirmed prior tracker observation. Secondary bursts are limited to three frames and use minimum intervals of 15 or 8 frames. The policy combines boxes using non-maximum suppression at IoU above 0.5. Both trained checkpoints are reused.

## FloW replay

All 70 original videos (7,704 frames) were decoded and their source CRC, byte and frame counts matched the prior V9 replay.

| Policy | Confirmed videos | Detection frames | Observed frames | Confirmed frames | Secondary calls |
|---|---:|---:|---:|---:|---:|
| V9 | 66/70 | 6,576 | 5,519 | 3,956 | 0 |
| YOLO11s | 69/70 | 6,336 | 5,255 | 3,450 | 7,704 |
| Hybrid interval 15 | 67/70 | 6,694 | 5,568 | 3,981 | 464 (6.02%) |
| Hybrid interval 8 | 68/70 | 6,759 | 5,641 | 4,003 | 742 (9.63%) |

Interval 15 recovers Sequence_142.avi and adds 25 confirmed frames. Interval 8 also recovers Sequence_47.avi and adds 47 confirmed frames. Both retain every recording confirmed by V9. These results measure predicted coverage and continuity; ground-truth annotation is required to establish accuracy and tracking identity errors.

## Sequential CPU deployment proxy

Six disarmed CPU-only runs used the same 129-frame Sequence_85.avi at 960 pixels on MangoLab x86_64. Earlier concurrent measurements are retained separately.

| Backend and policy | Confirmed frames | Secondary calls | Median ms | p95 ms | Approx. FPS | Motion frames |
|---|---:|---:|---:|---:|---:|---:|
| pytorch_v9 | 23 | 0 | 111.5 | 190.1 | 7.24 | 0 |
| pytorch_budget15 | 23 | 16 | 108.3 | 400.6 | 5.95 | 0 |
| pytorch_budget8 | 23 | 28 | 111.7 | 482.3 | 5.12 | 0 |
| ncnn_v9 | 25 | 0 | 407.0 | 487.6 | 2.33 | 0 |
| ncnn_budget15 | 26 | 13 | 407.1 | 1200.4 | 1.97 | 0 |
| ncnn_budget8 | 26 | 26 | 407.9 | 1201.0 | 1.71 | 0 |

Interval 15 is the preferred experimental search-assist candidate. Its full-set recovery gain costs 6.02% secondary calls. On this CPU clip PyTorch throughput decreased 17.7% and p95 latency rose to 400.6 ms. Interval 8 required 278 additional secondary calls across the full replay for 22 additional confirmed frames and one more confirmed recording.

V9 remains the deployment default. Test the hybrid disarmed on Raspberry Pi 5 using recorded and live Camera Module 3 footage, measuring frame age, processing latency and command timing. The existing stale-frame guard is 0.25 seconds; delayed frames may trigger a stop. Physical inland-water detection and collection testing is pending.

```bash
python hydrobots_pi_camera_dryrun.py --camera --model models/selected_bottle_mango_v9.pt --secondary-model models/candidate_bottle_yolo11s_v10.pt --gap-frames 15 --imgsz 960 --device cpu --limit 100 --output runs/pi_hybrid15
```

[Hybrid policy](../hydrobots_hybrid.py) | [Replay](../training/mango_hybrid_v11_worker.py) | [CPU benchmark](../training/mango_hybrid_v11_bench.py) | [Matched comparison](../results/flow70_v11_hybrid/matched_comparison.json) | [Sequential benchmark](../results/flow70_v11_hybrid/deployment_isolated/comparison.json)