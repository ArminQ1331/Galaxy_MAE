# Probe Results

This document presents the results of probing the representations extracted from the public **AstroPT v2.0 (95 M)** model. The probe was evaluated on the **Galaxy Zoo DESI** "smooth-or-featured" task using a dataset of **48,000 galaxies**.

The goal of this evaluation is to assess how well self-supervised pre-training on galaxy images captures morphological features that are useful for downstream tasks. We evaluated two completed probe architectures and set up a third architecture for future execution.

## Probe Performance Summary

| Method | Regression $R^2$ | Binary Accuracy | Status / Notes |
|:---|:---:|:---:|:---|
| **Mean-pool + Linear (Ridge/Logistic)** | 0.354 | 0.769 | Baseline probe; fast and resource-efficient. |
| **Mean-pool + MLP** | 0.412 | 0.792 | Captures non-linear feature interactions; improves performance. |
| **Attention-pool + MLP** | *not completed* | *not completed* | Halted due to local disk storage limits. Code is fully implemented. |

## Detailed Findings

### 1. Mean-pool + Linear / Logistic Regression
* **Description**: Features are averaged across all spatial patches (mean-pooled) to form a single 768-dimensional embedding per galaxy. A linear Ridge regression probe is used for predicting the smooth-or-featured fraction, and a Logistic Regression probe is used for binary classification.
* **Results**:
  * **Regression $R^2$**: 0.354
  * **Binary Accuracy**: 0.769
* **Interpretation**: Linear probes demonstrate that even a simple averaging of spatial patches retains a decent level of global structure.

### 2. Mean-pool + MLP
* **Description**: Using the same 768-dimensional mean-pooled embeddings, a multi-layer perceptron (MLP) with dropout is trained as a probe.
* **Results**:
  * **Regression $R^2$**: 0.412
  * **Binary Accuracy**: 0.792
* **Interpretation**: Moving to an MLP yields a solid relative performance boost (+5.8% $R^2$, +2.3% Accuracy). This indicates that the representation space contains non-linear correlations representing galaxy morphology which linear classifiers cannot fully exploit.

### 3. Attention-pool + MLP (Discussion of Disk Constraints)
To extract the most detailed representation, we designed an **Attention-pooling** mechanism. Instead of flat-averaging the patch embeddings, the probe learns an attention query over the 256 individual patch representations (each of dimension 768) per galaxy.
* **The Constraint**: Storing the per-patch embeddings for 48,000 galaxies at half-precision (`fp16`) requires:
  $$\text{Size} = 48,000 \times 256 \times 768 \times 2 \text{ bytes} \approx 17.6 \text{ GB}$$
  On standard Google Colab T4 runtimes, this exceeded the available local disk limit, causing disk exhaustion and preventing completion of training.
* **Current Status**: The training script and pipeline are fully implemented and included in `scripts/extract_embeddings_and_probe.py` and `notebooks/03_linear_probe.ipynb`. This code is ready for run environments with larger disk allocations (e.g., Colab Pro, AWS, or local workstations).
