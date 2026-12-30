# Restore and reproduce the training experiments

The full datasets and recovery archives are stored in the private [Google Drive backup folder](https://drive.google.com/drive/folders/1iS1OhZIrEO4PGE44vno1m-4ucN7LIYwu). Raw FloW original ZIPs are separately available [here](https://drive.google.com/drive/folders/1nOsSimgL7cOAQG3Jh_3BYqbN8eXlhiMD). Access to the private backup folder is required. Verify downloads against `data/HydroBots_Final_Backup_Manifest.csv` and the raw-video integrity manifest stored with the private Drive backup.

## Prepared data and weights

| Backup | Contents |
|---|---|
| `mango_bottle_v3_train01.tar`, `train02.tar`, `train03.tar`, `mango_bottle_v3_holdout.tar` | All 2,934 v3 images, labels, partitions, provenance and ranking metadata |
| `MangoLab_v4_train01.tar`, `train02.tar`, `train03.tar`, `MangoLab_v4_holdout.tar` | All 1,621 v4 images, labels and partition metadata, plus the mixed replay split list |
| `MangoLab_bottle_v3_results.tar.gz` | Full v3 model checkpoints, training curves, evaluation, logs and qualitative video checks |
| `MangoLab_resume_checkpoints_01.tar.gz` through `_03.tar.gz`, `MangoLab_full_768_epoch0.pt` | Periodic optimizer recovery snapshots for the v3 stages |
| `MangoLab_v4_results.tar.gz` | Both v3-baseline and v4 transfer evaluations, selected checkpoint and 960-pixel ranking, tracking previews and reproducible code |
| `MangoLab_v5_Validation_Results.tar.gz` | Tested controller, replay CSV files and closed-loop logs |
| `MangoLab_v6_Deployment_Package.tar.gz`, `MangoLab_v6_Resolution_Benchmark.tar.gz` | NCNN export, CPU benchmarks, labelled holdout metrics, and deployment software |

The current selected detector is `models/selected_bottle_mango_v9.pt`, with SHA-256 `e2c0b23f0fdd0f1d83b9f291f27a808c953693e10cd3540bac5f69a8badf020c`. The GitHub repository contains the model, NCNN export, research candidates, replay checkpoints, source code and evaluation results. V4 remains available for reproducing historical experiments. See [V9 validation](PoTATO_v9_Validation_Report.md) and [PoTATO acquisition](PoTATO_Acquisition.md).

## Restore into MangoLab or another GPU workspace

1. Create a dedicated project directory with enough persistent disk space. Download the relevant archives. Extract the four v3 archives and the four v4 archives into the same project directory (they preserve the `HydroBots/dataset/...` hierarchy). Keep the source ZIP files separate.
2. Copy `training/hydrobots_train.py`, `training/mango_round3.py`, `training/mango_round4.py`, and `training/mango_resolution_audit.py` to the root of that project. The scripts resolve paths relative to the root. Copy deployment scripts and verified model weights from this repository as needed.
3. Install compatible GPU PyTorch and the training packages. The GPU run used Ultralytics 8.4.255 at the time of deployment preparation. If absolute project paths in YAML or image lists still refer to the old MangoLab VM, rebase them to the restored project path before training or evaluation.
4. Preserve original source splits, `manifest.csv`, `prepared.json`, and source annotation provenance. The v3 dataset has 2,058 training, 599 validation and 277 test images. The v4 dataset has 1,225 training, 265 validation and 131 published test images after duplicate screening. V4 also uses 500 v3 training images for replay during transfer learning. Do not move held-out images into training.
5. Restore the current v3 selected model to `HydroBots/models/detection/selected_bottle_mango_v3.pt` when reproducing v4. Restore periodic checkpoints to their matching run directories if resuming a stage. The stage training scripts can use a resumable `last.pt`; completed/stripped weights can initialize a new experiment rather than restoring optimizer state.

```bash
python -m pip install -r /path/to/HydroBots-AI/requirements-training.txt
python mango_round3.py
python mango_round4.py
python mango_resolution_audit.py
```

MangoLab originally trained v3 in two stages (60 full-data epochs and 15 natural-water epochs) followed by 25 v4 transfer epochs. V4 was selected using validation data; final reported held-out results are preserved under `results/`. The v4 dataset preparation script expects the pinned FloatingWaste-I repository archive extracted to `~/hydrobots_v4_source/FloatingWaste-I-5a9b169edbed5a176363772847fe82346e9fb174` if the prepared metadata is absent. The exact publisher repository and revision are recorded in `data/v4/prepared.json`.

The university GPU workspace quota is shared across projects; avoid storing repeated transfer archives alongside their extracted datasets. Keep Drive copies, checksums, and model artifacts before cleaning staging files. The existing MangoLab project already contains the prepared data, trained models, and v5/v6 software results. Hardware integration and research field testing are the next independent milestones.


