# V11 hybrid optimization for Raspberry Pi

## Selected experimental policy

The adaptive V11 policy retains full-resolution V9 and YOLO11s inference at 960 pixels. V9 runs on every frame. During a weak-target search, YOLO11s can assist for up to three consecutive frames with a minimum 15-frame interval between bursts. The optimized policy cancels the remainder of a burst when the secondary detector produces no box at confidence 0.30 or greater. This removes repeated unsuccessful searches while preserving the three-frame acquisition opportunity when YOLO11s finds a strong candidate. The primary detector, existing tracker and disarmed control path are reused. No new weights are required.

## Matched video challenge

Ten native FloW recordings (608 frames) were evaluated in MangoLab, including the three retained recordings and seven selected challenge examples. Selection included clips where V9 missed a target or the earlier hybrid recovered one. Source CRC, byte count and frame count were verified against the earlier 70-recording replay. Ten policies were evaluated on all challenge frames.

| Policy | Confirmed videos | Confirmed frames | Observed frames | Detection frames | Secondary calls |
|---|---:|---:|---:|---:|---:|
| V9 | 7/10 | 188 | 312 | 405 | 0 |
| Original V11 (960, three-frame burst) | 8/10 | 190 | 326 | 425 | 60 |
| Secondary 768 | 7/10 | 188 | 326 | 421 | 60 |
| Secondary 640 | 8/10 | 189 | 321 | 419 | 60 |
| Secondary 768, one frame | 7/10 | 188 | 318 | 411 | 23 |
| Adaptive 960 | 8/10 | 190 | 323 | 417 | 32 |
| Adaptive 768 | 7/10 | 188 | 320 | 416 | 29 |
| Adaptive 640 | 8/10 | 189 | 318 | 411 | 26 |
| Secondary 640, two frames | 7/10 | 188 | 319 | 414 | 44 |
| Secondary 960, two frames | 7/10 | 188 | 324 | 418 | 44 |

Adaptive 960 preserves the original V11 confirmed-frame count on every clip and reduces secondary calls by 46.7% (60 to 32), from 9.87% to 5.26% of challenge frames. All V9-confirmed clips are retained. Adaptive 640 recovers Sequence_47.avi but loses Sequence_142.avi and one confirmed frame on Sequence_102.avi. Since the subset is intentionally challenging and the recordings lack independent frame-level box and identity labels, these are prediction-continuity metrics. The subsequent [full 70-video adaptive replay](FloW70_V11_Adaptive_Report.md) verifies the selection across all source-matched recordings.

## Labeled Bangladesh image check

The same seven reserved images from the Plastic Bottles in Rivers Dataset contain 12 annotated bottles. Original image SHA-256 hashes and annotation dimensions were verified against the prior regional manifest. Five images triggered the weak-primary search condition. This static-image check evaluates the predictions available during an active search, with a one-to-one greedy match to ground truth at IoU 0.50. It cannot measure temporal burst cancellation.

| Policy | TP at conf. 0.10 | FP | FN | Precision | Recall | TP at conf. 0.30 | FP at conf. 0.30 |
|---|---:|---:|---:|---:|---:|---:|---:|
| V9 | 3 | 1 | 9 | 75.0% | 25.0% | 3 | 0 |
| Conditional 960 search | 6 | 1 | 6 | 85.7% | 50.0% | 5 | 0 |
| Conditional 768 search | 4 | 2 | 8 | 66.7% | 33.3% | 4 | 1 |
| Conditional 640 search | 3 | 4 | 9 | 42.9% | 25.0% | 3 | 2 |

The full-resolution secondary preserves the strongest results on this small regional sample. Its recall remains limited, and larger independently labeled inland-water sets are required for a reliable regional estimate.

## Sequential CPU comparison

Fourteen disarmed runs used the same 129-frame Sequence_85.avi at 960-pixel primary resolution on MangoLab x86_64. All 1,806 frame records were verified to contain zero motion output and matching source identity. The finalist runs were conducted sequentially after screening; CPU load and timing can vary between runs.

| Backend | Policy | Approx. FPS | Median ms | p95 ms | Confirmed | Secondary calls | Motion frames |
|---|---|---:|---:|---:|---:|---:|---:|
| pytorch | v9 | 6.21 | 189.3 | 198.4 | 23 | 0 | 0 |
| pytorch | v11 | 5.42 | 183.6 | 484.1 | 23 | 16 | 0 |
| pytorch | secondary768 | 5.87 | 182.8 | 316.9 | 23 | 16 | 0 |
| pytorch | secondary640 | 5.29 | 192.3 | 386.9 | 23 | 16 | 0 |
| pytorch | secondary768_short | 6.04 | 189.2 | 199.8 | 23 | 6 | 0 |
| ncnn | v9 | 2.11 | 493.9 | 501.6 | 25 | 0 | 0 |
| ncnn | v11 | 1.86 | 487.0 | 1295.1 | 26 | 13 | 0 |
| ncnn | secondary768 | 1.89 | 414.7 | 1288.7 | 26 | 13 | 0 |
| ncnn | secondary640 | 1.93 | 410.7 | 1217.4 | 26 | 13 | 0 |
| ncnn | secondary768_short | 1.92 | 497.2 | 586.4 | 26 | 6 | 0 |
| pytorch | abort960 | 6.16 | 113.2 | 397.1 | 23 | 8 | 0 |
| pytorch | abort640 | 6.27 | 183.4 | 204.5 | 23 | 6 | 0 |
| ncnn | abort960 | 2.09 | 410.9 | 499.3 | 26 | 6 | 0 |
| ncnn | abort640 | 2.11 | 408.7 | 499.4 | 26 | 6 | 0 |

Adaptive 960 improved measured PyTorch throughput from 5.42 to 6.16 FPS (+13.5%) and NCNN throughput from 1.86 to 2.09 FPS (+12.2%) compared with the original V11. Confirmed frames were retained on both backends. The 640-pixel adaptive comparator was slightly faster but showed weaker labeled regional results, so adaptive 960 is selected for experimental Pi bench testing.

V9 remains the default until physical Raspberry Pi 5 timing and representative inland-water collection trials establish deployment performance. In the PyTorch proxy, adaptive 960 p95 processing latency was 397.1 ms, longer than the existing 250 ms stale-frame threshold. The disarmed bench logs frame processing times; evaluate real camera frame age, control timing, and the existing fail-safe before enabling motion.

## Raspberry Pi 5 disarmed benchmark

```bash
python hydrobots_pi_camera_dryrun.py --camera --model models/selected_bottle_mango_v9.pt --secondary-model models/candidate_bottle_yolo11s_v10.pt --imgsz 960 --secondary-imgsz 960 --gap-frames 15 --burst-frames 3 --abort-empty-burst --device cpu --limit 100 --output runs/pi_v11_adaptive
```

Use the V9 and YOLO11s NCNN directories for the equivalent NCNN benchmark. Use `--source /path/to/recording.avi` instead of `--camera` for recorded-video runs. The default arguments retain the original hybrid behavior.

## Reproducibility

- [Hybrid implementation](../hydrobots_hybrid.py)
- [Camera and CPU bench](../hydrobots_pi_camera_dryrun.py)
- [Ablation script](../training/mango_v11_pi_optimize.py)
- [Regional labeled evaluation script](../training/mango_v11_pi_regional.py)
- [Initial video comparison](../results/v11_pi_optimize/replay/comparison.json)
- [Adaptive video comparison](../results/v11_pi_optimize_followup/replay/comparison.json)
- [Regional measurements](../results/v11_pi_optimize/regional/comparison.json)
- [PyTorch finalist timing](../results/v11_pi_optimize_followup/pytorch/comparison.json)
- [NCNN finalist timing](../results/v11_pi_optimize_followup/ncnn/comparison.json)