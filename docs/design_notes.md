# Technical Design Notes

These technical design notes cover the architecture, decision-making, lessons learned, limitations, and future directions for the **Galaxy-MAE** project.

---

## 1. Architectural Strategy & Context

Galaxy-MAE explores self-supervised representation learning on astronomical images. Unlike standard natural images (e.g., ImageNet), galaxy images exhibit unique properties:
* **High sparsity:** Backgrounds are largely dark, empty, and noisy.
* **Continuity:** Galaxies exhibit smooth transitions from dense cores to diffuse envelopes.
* **Rotational Symmetry:** There is no "up" or "down" in space.

To investigate this representation space, the project followed a dual path:
1. **Custom MAE Model (AstroPT MAE, 11.3M parameters):** Trained from scratch for 1,000 steps using a 75% masking ratio to evaluate generative reconstruction capabilities.
2. **Pretrained AstroPT v2.0 (95M parameters):** Evaluated via downstream linear and MLP probes on 48,000 galaxies to test morphological representation power.

---

## 2. Key Insights & Lessons Learned

### Pure-PyTorch MAE vs. AstroPT MAE
Early pure-PyTorch MAE implementations were built with standard ViT encoders and standard patch projection. These trials served as a useful lesson-learned:
* **Lesson 1:** Generative modeling of raw pixels in astronomy is highly sensitive to background noise. Standard pixel-level MSE loss forces the encoder to expend significant capacity reconstructing empty, noisy background patches rather than focusing on the galaxy.
* **Lesson 2 (AstroPT's solution):** AstroPT implements *per-patch standardisation*. Standardising each patch independently (subtracting the mean and dividing by the standard deviation of that specific patch) removes background-amplitude bias and ensures the model reconstructs the relative structure within each patch. This allows the model to learn meaningful morphological priors much faster.

---

## 3. Limitations

### Limited Training Budget
Due to hardware and budget constraints on single-GPU (T4) systems, our custom AstroPT MAE model was pre-trained for only 1,000-1,500 steps with an effective batch size of 32. While this was sufficient to transition from noisy block reconstructions to coherent astronomical shapes, a fully convergent model would require several epochs over the entire dataset (~180,000 steps).

### Disk Constraints with Attention Pooling
When implementing the downstream Attention-pooling probe on the 95M AstroPT model, extracting per-patch representations for 48,000 galaxies generated a massive `fp16` array on disk:
$$\text{Storage} = 48,000 \times 256 \times 768 \times 2 \text{ bytes} \approx 17.6 \text{ GB}$$
Standard T4 runtime limits (typically ~15-20 GB total disk storage) led to disk exhaustion errors. Consequently, attention-pooled MLP training was halted. A mean-pooled MLP representation was used as a robust alternative and performed strongly, but storing the full per-patch embeddings remains an operational bottleneck for larger datasets.

### Single Morphology Axis
The downstream evaluation focused specifically on the Galaxy Zoo DESI "smooth-or-featured" task (which assesses a single fraction axis of galaxy smoothness vs features). While this is a robust test, it does not assess other important physical properties such as redshift, stellar mass, or star-formation rates.

---

## 4. Future Directions

### Joint Embedding Predictive Architecture (JEPA)
Instead of reconstructing raw pixels (or standardised patch values), future work could adopt a **JEPA-style objective** (e.g., I-JEPA). Under JEPA, the target is defined in the representation space rather than pixel space. This completely bypasses the need for decoding pixels, making the model more robust to high-frequency image noise and saving significant computational overhead.

### Multimodal Objectives (Images + SED)
Galaxies are complex physical systems best represented by combining visual morphology with Spectral Energy Distributions (SEDs) or tabular metadata. Expanding AstroPT into a multimodal model—using a shared transformer block or a cross-attention layer to align image patches with spectral bins—would create a much more powerful foundation model for astrophysics.

### Scaling & Interpretability
Scaling the parameter size to over 1B parameters and performing physical interpretability checks (e.g., visualizing self-attention maps to locate spiral arms, tidal tails, or merging companions) will bridge the gap between machine learning representations and physical astrophysics.
