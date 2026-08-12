# Image Reconstruction Metrics

This document details the quantitative metrics evaluated on our own trained **AstroPT MAE** model (11.3M parameters, 1000 steps of pre-training, 75% masking ratio) on the test/validation set of the DESI Legacy Survey galaxy images from the `Smith42/galaxies` dataset.

## Reconstruction Quality

To quantitatively assess the reconstruction quality, we compute the **Structural Similarity Index (SSIM)** and **Peak Signal-to-Noise Ratio (PSNR)** in true pixel space (0 to 1 normalization) after inverting the per-patch standardisation.

| Metric | Value (Mean ± SD) |
|:---|:---:|
| **SSIM (Structural Similarity Index)** | $0.746 \pm 0.044$ |
| **PSNR (Peak Signal-to-Noise Ratio)** | $26.71 \pm 2.35$ dB |

## Interpretation and Observations

* **SSIM ($0.746 \pm 0.044$):** An SSIM score of 0.746 indicates that the model has successfully captured the macro-structures, such as the overall shape (ellipticity, central bulge, and general disk profile) of the galaxies. The low standard deviation (0.044) suggests that the reconstruction quality is relatively stable across different galaxy morphologies.
* **PSNR ($26.71 \pm 2.35$ dB):** A PSNR of 26.71 dB is a solid result for a 75% masking ratio. It demonstrates that the reconstruction is not merely producing blurry, generalized blobs but is actively restoring high-frequency details (bulge-to-disk ratio, core brightness, and faint outer envelopes).
* **Per-Patch Normalization:** Inverting the per-patch standardisation (standardised patch features scaled back by patch-level mean and standard deviation) was crucial. Without inverting this normalisation, metrics calculated on raw patch predictions would be severely mismatched and visually uninterpretable.

## Qualitative Progress

Our observations indicate a clear evolution in the quality of the reconstructed patches as training progressed:
1. **Step 0**: Reconstructions resemble fragmented noise or highly-correlated grid patterns. The model has no concept of spatial correlation or astronomical shapes.
2. **Step 400**: Bulges and overall global structure of the galaxies begin to emerge, though boundaries are still blocky and pixelated.
3. **Step 1000**: High-quality reconstruction of coherent galaxy-like morphologies. The transition from masked to original patches is seamless, showing that the model has learned physical priors about galaxy structures.
