# PoTATO acquisition and validation plan

PoTATO is approved for supplementary RGB bottle detection because its vessel-mounted viewpoint, individual floating bottles, calm freshwater, shadow and reflection conditions match the intended camera perspective. The source was collected in France, so regional performance still needs validation with Bangladesh camera footage.

Source: [PoTATO](https://github.com/luisfelipewb/PoTATO), [Zenodo record 17117218](https://zenodo.org/records/17117218), [paper](https://doi.org/10.1007/978-3-031-91569-7_13).

The publisher reports 4,600 frames and 12,380 annotated bottles. The original archive is 16,084,835,869 bytes with MD5 `0d02d1695160025bc39caa088acd728a`. Acquire the archive in MangoLab scratch storage; verify the publisher checksum before conversion. Extract the RGB channel from the raw polarimetric mosaic using the authors' described demosaicing and averaging. Keep normalized bottle annotations only, validate label coordinates and record the source image identifier. Reserve full recording days for validation and test, then use the existing inland-water training set for replay to avoid regression. Save the compact RGB dataset, split manifest, candidate weights and evaluation results. Original archive can be re-acquired from its published DOI and checksum.

The download has been started. The data are not yet incorporated into a trained model.
