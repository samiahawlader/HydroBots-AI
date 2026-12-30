# PoTATO acquisition and validation plan

PoTATO is approved for supplementary RGB bottle detection because its vessel-mounted viewpoint, individual floating bottles, calm freshwater, shadow and reflection conditions match the intended camera perspective. The source was collected in France, so regional performance still needs validation with Bangladesh camera footage.

Source: [PoTATO](https://github.com/luisfelipewb/PoTATO), [Zenodo record 17117218](https://zenodo.org/records/17117218), [paper](https://doi.org/10.1007/978-3-031-91569-7_13).

The publisher reports 4,600 frames and 12,380 annotated bottles. The original archive is 16,084,835,869 bytes with MD5 `0d02d1695160025bc39caa088acd728a`. Acquire the archive in MangoLab scratch storage; verify the publisher checksum before conversion. Extract the RGB channel from the raw polarimetric mosaic using the authors' described demosaicing and averaging. Keep normalized bottle annotations only, validate label coordinates and record the source image identifier. Reserve full recording days for validation and test, then use the existing inland-water training set for replay to avoid regression. Save the compact RGB dataset, split manifest, candidate weights and evaluation results. Original archive can be re-acquired from its published DOI and checksum.

The full source release has been acquired, verified, converted and trained. See the [complete V8 validation report](PoTATO_v8_Validation_Report.md).

## Concurrent visibility experiment

A mild adaptive luminance contrast policy was tested on all 703 labelled validation images under five conditions using the existing YOLO11n v4 detector. Mean difficult-condition mAP50–95 changed by -0.30 percentage points, so the original image-processing policy remains selected. Detailed measurements are in `results/visibility_v8/comparison.json`.

The long-running PoTATO task uses `training/download_potato.py` to acquire and verify the publisher archive and `training/mango_potato_v8.py` for RGB conversion, recording-day partitioning and candidate training. The prepared dataset and metrics are saved separately after successful completion.


## Preliminary cross-camera evaluation

An exploratory audit evaluated 38 fully received RGB validation images with 102 labelled bottles from the contiguous archive prefix. V4 achieved 38.08% mAP50 and 18.23% mAP50–95. V7 achieved 33.18% mAP50 and 15.23% mAP50–95. These results describe only the preliminary subset because the source archive download and overall checksum validation are still in progress. They motivate real-data transfer learning and do not enter model selection. Reproducible metrics are in `results/potato_v8/preliminary.json`.


## Small-target inference and recovery

The overlapping-crop fallback was evaluated on 703 labelled images. Its mean mAP50–95 change was -0.06 percentage points, so the full-frame baseline remains selected. See `results/tile_fallback_v8/comparison.json`.

The first full PoTATO acquisition verified the publisher MD5 and converted over 4,500 RGB frames, but a paper-total assumption prevented the prepared manifest from being saved. The runtime was recycled. The recovery pipeline validates every labelled frame and annotation against the downloaded annotation JSONs, records release totals alongside reported paper totals, and copies model checkpoints to persistent project storage after each epoch.


## Reproduce in a Linux GPU workspace

Restore the selected v4 model and the existing labelled dataset partitions described in [Training and Backup Restore](Training_and_Backup_Restore.md). Paths below assume the established MangoLab project layout. The PoTATO release is CC BY 4.0; cite Batista et al. (ECCV 2024 Workshops, 2025, DOI 10.1007/978-3-031-91569-7_13).

```bash
# Run from the project root with the MangoLab training scripts on PYTHONPATH.
export PYTHONPATH="$PWD:$PWD/training"
python training/download_potato.py --directory "$HOME/hydrobots_potato_v8" --workers 6
python training/mango_potato_v8.py --scratch "$HOME/hydrobots_potato_v8" \
  --output HydroBots/experiments/potato_v8 --device 0 --epochs 10
```

The raw publisher archive is approximately 16 GB. The downloader resumes downloaded ranges and verifies the original archive MD5. During preparation, the RGB image is reconstructed from each raw mosaic, and the original bounding boxes are normalized using the released annotation dimensions. The original source metadata and actual release counts are preserved in the generated manifest. Run the experiment in a runtime with sufficient temporary storage, and preserve the prepared data or source URL for later reconstruction. Persistent model checkpoints are written to the experiment output after each epoch.

## Rapid provisional transfer result

A four-epoch pilot trained on 59 PoTATO RGB frames containing 160 bottles and an 800-image replay subset. Nineteen frames from different recording days containing 60 bottles served as provisional validation. V4 mAP50 improved from 82.95% to 92.96% on that subset, and mAP50–95 from 40.31% to 59.64%. The natural-water mAP50–95 declined from 43.71% to 40.28%, and the FloatingWaste-I validation mAP50–95 declined from 46.85% to 45.79%. The pilot therefore remains a research candidate until full-source validation. Candidate SHA256: 9533b211effc82f454cb26136fc1e92aabc8d38b979fc27645d78b8191f57fda. The detailed metrics and frame identifiers are under `results/potato_pilot/`.


## Completed full experiment

Source verification and ten-epoch balanced transfer training completed. The actual release contains 4,600 images and 12,378 annotations, and all recording-day split counts are recorded in the manifest. The archived V8 specialist achieved 90.36% mAP50 on the independent 978-image PoTATO holdout. The full selection, original-domain retention and test results are documented in [PoTATO V8 validation](PoTATO_v8_Validation_Report.md).


