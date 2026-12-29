# Additional inland-water dataset screening

Dataset suitability is based on camera position, inland-water setting, annotation quality and class compatibility.

| Dataset | Environment and viewpoint | Proposed use |
|---|---|---|
| [PoTATO](https://github.com/luisfelipewb/PoTATO) | Low-angle USV-mounted camera, freshwater bottles, variable reflections and illumination | Approved for RGB transfer learning after archive verification and recording-day split |
| [University of Frontier Technology Bangladesh River Floating Debris](https://universe.roboflow.com/university-of-frontier-technologybangladeshuftb/river-floating-debris-ztst9) | Turbid surface water, predominantly elevated sample viewpoint | Screened and excluded from bottle training; broad debris classes |
| [Surface Water Floating Waste Dataset](https://data.mendeley.com/datasets/7c5gdjbhpt/1) | Published by Southeast University, Dhaka; surface-water pollution categories including algae and mixed litter | Priority for local-context image screening and manually annotated bottle detection; publisher image access currently failed; image-level labels alone cannot train a detector |
| [FloatWaste](https://huggingface.co/datasets/OliviaWuYJ/sc-floatwaste) | Indonesian Citarum basin, muddy water, vegetation and fixed high camera positions | Screened and excluded from training because of high viewpoints and excessively congested litter; bottle-specific COCO categories available |
| [CWG-RGB](https://github.com/xushuran/CWG-RGB) | Urban waterways, turbid water, ripples, reflections and vegetation; viewpoint metadata included | Explicit background negatives are useful for false-positive evaluation; bottle/can labels need manual separation before bottle-only training |
| [IWHR_AI_Lable_Floater_V1](https://doi.org/10.6084/m9.figshare.27376851.v1) | Grand Canal in Beijing; shore cameras and mobile devices | Additional freshwater debris evaluation after checking low-angle images and bottle label semantics |
| [USVInland](https://github.com/ORCAUBOAT/USVInland-Dataset) | Inland waterway imagery from an unmanned surface vehicle | Water segmentation and obstacle-awareness research |

No new source is included in the training split until its viewpoint, class mapping and provenance are verified. Synthetic photometric stress conditions are measured separately from new real-world data.


