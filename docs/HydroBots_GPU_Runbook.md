# HydroBots floating-bottle detector

## Storage layout

Keep the source code and notebooks in the private HydroBots Drive folder. Store raw FloW archives under `FloW_Raw_Videos`, prepared data under a separate data directory, and experiments under `BottleDetection/runs`. The dataset contains an explicit bottle class including both glass and plastic bottles. The original FloW video clips are unannotated and should remain qualitative tests until manually labelled.

## GPU VM setup

Copy `hydrobots_train.py` onto the VM, install CUDA-compatible PyTorch for its GPU, and install the dependencies in a virtual environment:

```bash
python -m pip install ultralytics huggingface_hub transformers pillow pyyaml
```

Use absolute paths to local working data and backed-up artifacts. The following examples assume `/mnt/project` is your approved persistent storage on the university VM. Substitute the actual approved persistent directory and GPU device.

```bash
python hydrobots_train.py prepare --data /mnt/project/data/bottles --backup /mnt/project/BottleDetection --workers 8
python hydrobots_train.py audit --data /mnt/project/data/bottles --backup /mnt/project/BottleDetection
python hydrobots_train.py train --data /mnt/project/data/bottles --backup /mnt/project/BottleDetection --stage full --epochs 50 --device 0
```

The data manifest records publisher splits, file names, bottle counts and SHA-256 hashes. Exact duplicate images are excluded from repeated partitions. Preserve the manifest and dataset with the code. The scene audit produces scores and a gallery. Review the high-ranked and low-ranked examples before using the natural-water subset. It is a scene classification heuristic; it does not prove Bangladesh field generalization.

For natural-water specialization, use the `natural.yaml` file created by the audit. Set its `val` to `natural_val.txt` and `test` to `natural_test.txt` for matching scene-focused validation. Initialize from the completed full-stage weights and preserve the original full model:

```bash
python hydrobots_train.py train --data /mnt/project/data/bottles --backup /mnt/project/BottleDetection --stage natural --epochs 15 --device 0 --init /mnt/project/BottleDetection/runs/full/weights/best.pt
```

If maintenance interrupts a run, rerun the relevant training command with the same stage and data directory. A resumable `last.pt` retains optimizer state and training resumes at the next epoch. The training writes checkpoints each epoch and archives periodic checkpoints every five epochs. A finished stage writes `completed.json` with the SHA-256 of `best.pt`.

Compare candidate models using the same natural-water validation images. Select the candidate on validation results before measuring its held-out test set. Run `evaluate` and `videos` for the selected model:

```bash
python hydrobots_train.py evaluate --data /mnt/project/data/bottles --backup /mnt/project/BottleDetection --checkpoint /mnt/project/BottleDetection/selected_bottle_yolo11n.pt
python hydrobots_train.py videos --data /mnt/project/data/bottles --backup /mnt/project/BottleDetection --checkpoint /mnt/project/BottleDetection/selected_bottle_yolo11n.pt --videos /mnt/project/flow_clips
```

## Dataset sources and evaluation

- Original camera-view FloW dataset: https://orca-tech.cn/datasets/FloW/FloW-Img
- RF100-VL floating-waste dataset mirror: https://huggingface.co/datasets/gatilin/rf100-vl
- Ultralytics training and checkpoint resumption: https://docs.ultralytics.com/modes/train

Use actual labelled pond imagery to evaluate deployment accuracy independently. A low rover-mounted camera, green or muddy water, vegetation, reflections and partly submerged bottles should be represented. Public images and unlabelled video predictions alone cannot verify safe autonomous collection. On the Raspberry Pi, measure accuracy, latency and target stability before enabling closed-loop movement; collect only after controlled supervision and an independent stop mechanism are ready.
