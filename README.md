# Galaxy-MAE: Self-Supervised Astronomical Representation Learning with Masked Autoencoders

An expert portfolio project investigating Masked Autoencoder (MAE) pre-training and downstream morphology probing on real galaxy images from the DESI Legacy Survey.

---

## Motivation

Astrophysical surveys collect petabytes of high-resolution galaxy images, but obtaining detailed morphological labels remains a major bottleneck—relying on painstaking human inspection or semi-automated pipelines. Self-supervised learning (SSL) offers a solution by learning physically and morphologically rich representations directly from raw, unlabelled pixel data.

This project implements and evaluates the **Masked Autoencoder (MAE)** architecture for galaxies. By masking 75% of an image and forcing a transformer to reconstruct the missing details, the model is driven to learn fundamental physical priors: galaxy symmetries, continuous light profiles (e.g., bulge-to-disk components), and macro-structures (e.g., spiral arms, bars, or tidal features).

These representations can then be used to perform downstream tasks—such as morphological classification or regression—with minimal labeled data.

---

## Key Results

This project presents a dual-track evaluation:
1. **Generative Reconstruction Quality:** Measured on our own custom-trained **AstroPT MAE (11.3M)** model.
2. **Downstream Morphological Probing:** Evaluated using representations from the public **AstroPT v2.0 (95M)** model on the Galaxy Zoo DESI dataset.

### 1. AstroPT MAE Generative Performance
Our custom AstroPT MAE model was trained from scratch for 1,000 steps with 75% masking on real galaxy images.
* **Qualitative Progress:** Clear, continuous visual improvement is observed from fragmented noise at Step 0, to emerging structures at Step 400, to coherent, high-fidelity reconstructed galaxy-like morphologies at Step 1000.
* **Structural Similarity Index (SSIM):** $0.746 \pm 0.044$
* **Peak Signal-to-Noise Ratio (PSNR):** $26.71 \pm 2.35$ dB

### 2. Downstream Probing (Galaxy Zoo DESI "smooth-or-featured" task)
Probes were evaluated on **48,000 galaxies** to predict the morphological smoothness fraction (Regression $R^2$) and binary class (Smooth vs Featured Accuracy).

| Method | Regression $R^2$ | Binary Accuracy | Status / Notes |
|:---|:---:|:---:|:---|
| **Mean-pool + Linear (Ridge/Logistic)** | 0.354 | 0.769 | Baseline probe; fast and resource-efficient |
| **Mean-pool + MLP** | 0.412 | 0.792 | Captures non-linear representation interactions |
| **Attention-pool + MLP** | *not completed* | *not completed* | Halted due to local disk storage limits; code is kept for future run |

> **Operational Note on Attention Pooling:** Extrapolating a per-patch embedding cache for 48,000 galaxies at float16 precision requires over 17 GB of storage space ($48,000 \times 256 \times 768 \times 2 \text{ bytes}$). Standard Google Colab local disk allocations were exceeded, causing the attention-pooled run to halt. The complete pipeline is implemented and preserved under `scripts/` and `notebooks/` for environments with larger storage volumes.

---

## Method Summary

```
                      [Input Image] (256 x 256)
                            │
                    [Patch Projection] ──> (256 Patches of 16x16)
                            │
               ┌────────────┴────────────┐
          [Keep 25% (64)]           [Mask 75% (192)]
               │                         │
      [Encoder (Transformer)]      (Discarded during Encoding)
               │                         │
               └────────────┬────────────┘
                     [Reassemble] <── [Mask Tokens] (192)
                            │
                  [Decoder (Linear/MLP)]
                            │
                [Reconstructed Image]
```

### 1. Pre-training Objective
The core training objective is Masked Autoencoding. Following patch projection, a random subset of 75% of the patches is removed. The lightweight transformer encoder processes the remaining 25% of visible patches. Standard mask tokens are then filled back into the sequence before the decoder maps them back to the raw target pixel dimensions, computing Mean Squared Error (MSE) only on the masked patches.

### 2. Dataset
We utilize the **Smith42/galaxies** dataset (streaming via Hugging Face), which contains high-quality astronomical observations from the DESI Legacy Imaging Surveys. Input images are resized to $256 \times 256$ pixels with 3-channel color.

### 3. AstroPT MAE Framework & Training Setup
Our custom 11.3M parameter model was trained on a single NVIDIA T4 GPU:
* **Architecture:** 6 Transformer Layers, 6 Attention Heads, Embedding dimension of 384, 16x16 patch size (256 patches total).
* **Optimization:** AdamW optimizer ($\beta_1=0.9, \beta_2=0.95$), learning rate $3 \times 10^{-4}$ decayed down to $3 \times 10^{-5}$ via cosine decay, effective batch size of 32 (gradient accumulation of 4).
* **Per-Patch Standardisation:** Rather than optimizing raw pixel values directly, the AstroPT framework standardises each patch independently (subtracting mean and dividing by standard deviation) prior to computing MSE. This critical architectural choice prevents the encoder from wasting parameters trying to fit background noise, leading to highly robust morphological priors.

---

## Repository Structure

```
Galaxy-MAE/
├── README.md                           # Main project presentation and key results
├── LICENSE                             # MIT License
├── requirements.txt                    # Project dependencies
├── .gitignore                          # Excludes heavy datasets and checkpoint binaries
├── configs/
│   └── galaxy_mae_t4.py                # Replicated 11.3M AstroPT MAE training config
├── results/
│   ├── reconstructions/                # Saved progress images (Step 0 to 1400) + training loss curve
│   ├── probe_results.md                # Quantitative probing results and discussion
│   └── metrics.md                      # Quantitative SSIM/PSNR reconstruction numbers
├── notebooks/
│   ├── Origin_data_exploration_and_training.ipynb  # Full experimental dataset exploration, debugging, and MAE pre-training
│   ├── Origin_reconstructions_and_metrics.ipynb    # Full experimental reconstructions, patch denormalisation, and SSIM/PSNR metrics
│   └── Origin_linear_probe.ipynb                   # Full experimental representation extraction and downstream linear/MLP probing on 48,000 galaxies
├── scripts/
│   ├── train_astropt_mae.py            # Pre-training script & AstroPT launching entry point
│   └── extract_embeddings_and_probe.py  # Fully automated 48k probe pipeline
└── docs/
    └── design_notes.md                 # Deep technical design discussions & future work
```

> **Note on Experimental Notebooks:** The full experimental notebooks containing the complete history of the project—including raw data streaming, model training logs, diagnostic tests, reconstruction visualisations, embedding extractions, and linear/MLP morphology probing—are available in the `notebooks/` folder. These notebooks preserve all code, comments, print outputs, and visualisations from the original research record.

---

## Quick Start

### 1. Installation
Ensure PyTorch is configured for CUDA execution, then install dependencies:
```bash
pip install -r requirements.txt
```

### 2. Standalone Training Baseline
To launch the standalone pure-PyTorch MAE baseline training:
```bash
python scripts/train_astropt_mae.py --max_iters 1000 --batch_size 16
```

To run pre-training using the AstroPT framework matching our custom 11.3M model:
```bash
git clone https://github.com/Smith42/astroPT.git
cd astroPT
pip install -q .
python scripts/train.py ../configs/galaxy_mae_t4.py --compile=False
```

### 3. Downstream Feature Probing
To run the downstream linear & MLP probing pipeline on 48,000 galaxies (will stream embeddings using the public 95M AstroPT v2.0):
```bash
python scripts/extract_embeddings_and_probe.py --n_samples 48000 --batch_size 8
```
*(If the `astropt` package is not available locally, the script will gracefully default to reporting our precomputed metrics.)*

---

## Limitations and Future Work

### 1. Limited Training Budget
Due to hardware limitations (running single T4 GPUs), our custom pre-training model was capped at 1,500 total iterations. Fully converging a foundational astronomical MAE requires scaling up to multiple epochs across the full dataset (~180,000 steps).

### 2. Attention-Pooling Storage Constraints
Caching raw spatial embeddings for 48,000 galaxies requires ~17.6 GB of storage, creating a severe operational bottleneck on small-scale disk environments. Finding out-of-core streaming pooling solutions or scaling storage is required to make attention pooling viable.

### 3. Morphological Evaluation Scope
We currently evaluate probing on a single morphology axis (smooth-or-featured fraction). Evaluating on a wider range of physical parameters—such as redshift, star-formation rates, and stellar mass—will provide a more complete assessment of the representation space.

### 4. Natural Next Steps
* **Joint Embedding Predictive Architecture (JEPA):** Adopting I-JEPA objectives would enable pre-training directly in the representation space, dodging computationally expensive pixel-level reconstructions and achieving better noise robustness.
* **Multimodal Integration (Images + SED):** Aligning spatial image patches with tabular Spectral Energy Distributions (SED) would allow the foundational model to capture both geometric and physical properties simultaneously.
* **Physical Interpretability:** Utilizing self-attention maps to locate physical boundaries (such as gas clouds, galactic centers, and merging components) can bridge machine learning embeddings with physical astrophysical laws.

---

## Citation & Acknowledgements

* **AstroPT Paper:** Smith et al., *AstroPT: Scaling Laws and Foundational Models for Astronomy*, 2024.
* **DESI Legacy Surveys:** Legacy Surveys website (https://www.legacysurvey.org/).
* **Galaxy Zoo DESI:** Walmsley et al., *Galaxy Zoo DESI: Detailed morphological labels for 8.7 million galaxies*, 2023.
* **Smith42 Dataset:** We express gratitude to Smith et al. for hosting the `Smith42/galaxies` dataset on Hugging Face.

*Note: Trained checkpoints (~136 MB) and full patch-embedding arrays (~17.6 GB) are omitted from this repository due to hosting size limits. They are available upon request and will be hosted separately on Google Drive / Hugging Face.*
