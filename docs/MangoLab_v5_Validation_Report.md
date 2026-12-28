# HydroBots v5 — MangoLab validation complete

The v5 autonomy code was uploaded to `HydroBots_AI_Development` and tested on the university GPU using the v4 selected single-class bottle model at a 960-pixel input size. The run processed the three existing, unlabelled FloW clips and repeated all controller and closed-loop simulation checks.

## Recorded video tracking

| Clip | Frames | Previous v4 tracked frames (960) | V5 observed target frames | Previous stable target frames | V5 confirmed target frames | V5 longest observed run |
|---|---:|---:|---:|---:|---:|---:|
| Sequence_102 | 48 | 5 | 9 | 0 | 0 | 3 |
| Sequence_24 | 37 | 2 | 21 | 0 | 1 | 6 |
| Sequence_85 | 129 | 19 | 42 | 7 | 15 | 18 |
| Total | 214 | 26 | 72 | 7 | 16 | 18 |

V5 uses a different confidence-gated target lock rather than ByteTrack's original stable-target definition. The counts characterize observed continuity and target confirmation, but neither tracker has ground-truth identities on these clips, so they cannot establish tracking precision, recall, or identity accuracy. The short confirmed runs are a reason to label additional low-angle recordings before relying on autonomous control. No motor or intake commands were issued during replay.

## Controller validation

- 26 of 26 component simulation checks passed on MangoLab.
- Nine of nine closed-loop scenarios passed with zero simulated actuation safety violations.
- Seven scenarios completed simulated collection. Emergency-stop and jammed-intake scenarios stopped as expected.
- The test plant is illustrative; the rover-mounted camera, distance association, obstacle sensing, stopping distance, and intake mechanism must be calibrated and tested in controlled physical trials.

## Project and archive

- MangoLab project: https://mango.uiu.ac.bd/lab/p/df742727-59c2-4e02-8296-61b553ae1f4b
- GPU experiment: `HydroBots/experiments/autonomy_v5`
- Selected detector: `HydroBots/models/detection/selected_bottle_mango_v4.pt`
- GPU results archive: `MangoLab_v5_Validation_Results.tar.gz`
- Archive SHA-256: `7669b1c8facb9268138a45a638537fa426687526906cd0506f9bd22cde2c9ed6`

The archive contains the v5 source code, selected model, frame-level replay logs, component simulation results, all nine closed-loop scenario logs, and the MangoLab experiment log. The earlier v3 and v4 model and prepared-data archives remain separately reproducible.
