# Evaluation Metrics

Also called: Benchmark Evaluation Metrics, Image Quality Metrics, PSNR and SSIM Calculation, Rendering Quality Assessment, Rendering Quality Metrics, Visual Quality and Semantic Alignment Metrics

## Overview

Evaluation Metrics provide a quantitative framework to assess the visual fidelity, 3D structural coherence, and semantic alignment of rendered volume data against ground truth or human perception [S1, S4, S5]. Unlike qualitative inspection, these metrics compute numerical scores—such as Mean Squared Error (MSE), Peak Signal-to-Noise Ratio (PSNR), and Structural Similarity Index (SSIM)—to objectively compare rendered images with reference data [S3, unofficial], while Chamfer Distance compares extracted isosurfaces [S5]. They are distinct from [Mesh Quality Evaluation](8534-mesh-quality-evaluation.md) which focuses on geometric topology, and [Reference-free Image Quality Metrics](15295-reference-free-image-quality-metrics.md) which operate without ground truth [S1, S2].

## How it works

### Inputs and Outputs
*   **Inputs:** Rendered image(s) $I_{render}$, Ground Truth image(s) $I_{GT}$, or 3D volumes/meshes for structural metrics [S4, S5]. For perceptual metrics, a pre-trained deep neural network (e.g., AlexNet) is required [S5].
*   **Outputs:** Scalar scores for MSE, PSNR, SSIM, LPIPS, CD, etc. Lower MSE, DSSIM, LPIPS, and CD indicate better quality; higher PSNR and SSIM indicate better quality [S1, S5].

### Data Structures
*   **Image Tensors:** $I \in \mathbb{R}^{H \times W \times C}$, where $C=3$ for RGB. Data range is typically normalized to $[0, 1]$ [S3, unofficial][S6].
*   **Point Clouds/Meshes:** For Chamfer Distance, two sets of points $P_{pred}$ and $P_{gt}$ are used, typically sampled from isosurfaces or meshes [S2, S5].

### Formulas and Steps

1.  **Mean Squared Error (MSE):**
    $$ \text{MSE} = \frac{1}{N} \sum_{i=1}^{N} (I_{render}(i) - I_{GT}(i))^2 $$
    Where $N$ is the total number of pixels [S6].

2.  **Peak Signal-to-Noise Ratio (PSNR):**
    $$ \text{PSNR} = 10 \cdot \log_{10} \left( \frac{\text{MAX}_I^2}{\text{MSE}} \right) $$
    Where $\text{MAX}_I$ is the maximum possible pixel value (1.0 for normalized data) [S6].

3.  **Structural Similarity Index (SSIM):**
    $$ \text{SSIM}(x, y) = \frac{(2\mu_x\mu_y + C_1)(2\sigma_{xy} + C_2)}{(\mu_x^2 + \mu_y^2 + C_1)(\sigma_x^2 + \sigma_y^2 + C_2)} $$
    Where $\mu$ denotes mean, $\sigma^2$ variance, $\sigma_{xy}$ covariance, and $C_1, C_2$ are stabilization constants [S6]. Multi-scale SSIM (MS-SSIM) computes this across multiple resolutions [S6].

4.  **Structural Dissimilarity (DSSIM):**
    $$ \text{DSSIM} = 1 - \text{SSIM} $$
    Used in benchmarks where lower is better [S1].

5.  **Learned Perceptual Image Patch Similarity (LPIPS):**
    Extract deep features from both images using a pre-trained network (e.g., AlexNet) [S5]. Compute the weighted $L_2$ distance between these feature vectors:
    $$ \text{LPIPS} = \sum_l w_l \| \phi_l(I_{render}) - \phi_l(I_{GT}) \|_2^2 $$
    Where $\phi_l$ is the feature map at layer $l$ and $w_l$ are learned weights [S1, S5].

6.  **Chamfer Distance (CD):**
    For 3D structures, sample points $P_{pred}$ and $P_{gt}$. Compute the average minimum distance:
    $$ \text{CD} = \frac{1}{|P_{pred}|} \sum_{p \in P_{pred}} \min_{q \in P_{gt}} \| p - q \|_2^2 + \frac{1}{|P_{gt}|} \sum_{q \in P_{gt}} \min_{p \in P_{pred}} \| q - p \|_2^2 $$
    For readability, all reported Chamfer distances are scaled by a factor of $10^5$ [S2].

7.  **Benchmark-Specific Metrics (VfxDB):**
    *   **KID (Kernel Inception Distance):** Unbiased score for visual quality on rendered views [S4].
    *   **FVD (Fréchet Video Distance):** For temporal coherence in sequences [S4].
    *   **Set-level MMD (Maximum Mean Discrepancy):** Checks 3D structural coherence by comparing distributions of rendered views [S4].
    *   **CLIP-Text:** Measures semantic alignment between rendered output and text labels using CLIP embeddings [S4].

### Parameters
*   **channel_axis:** Set to -1 for RGB channels in the last dimension [S3, unofficial].
*   **data_range:** Set to 1.0 for normalized [0,1] image data [S3, unofficial].
*   **F1 Threshold:** Set to 0.003 for mesh evaluation to ensure sensitivity to fine details [S2].
*   **Storage Footprint:** Reported in KB, accounting for intrinsic parameters, network weights, and topological overheads (e.g., UV coordinates), stored with identical zip compression across methods [S6].

### Pseudocode

> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import numpy as np
from numpy.lib.stride_tricks import sliding_window_view

def compute_mse(img_pred: np.ndarray, img_gt: np.ndarray) -> float:
    """Compute Mean Squared Error between two images."""
    pred = img_pred.astype(np.float32)
    gt = img_gt.astype(np.float32)
    return float(np.mean((pred - gt) ** 2))

def compute_psnr(mse: float, max_val: float = 1.0) -> float:
    """Compute Peak Signal-to-Noise Ratio from MSE."""
    if mse == 0:
        return float('inf')
    return float(10 * np.log10((max_val ** 2) / mse))

def compute_ssim(img_pred: np.ndarray, img_gt: np.ndarray, 
                 data_range: float = 1.0, win_size: int = 11) -> float:
    """Compute Structural Similarity Index using local windows."""
    if img_pred.ndim == 3:
        img_pred = img_pred.astype(np.float32).mean(axis=-1)
        img_gt = img_gt.astype(np.float32).mean(axis=-1)
    else:
        img_pred = img_pred.astype(np.float32)
        img_gt = img_gt.astype(np.float32)
        
    pad = win_size // 2
    img_pred_padded = np.pad(img_pred, pad, mode='edge')
    img_gt_padded = np.pad(img_gt, pad, mode='edge')
    
    windows_pred = sliding_window_view(img_pred_padded, (win_size, win_size))
    windows_gt = sliding_window_view(img_gt_padded, (win_size, win_size))
    
    mu_x = windows_pred.mean(axis=(-2, -1))
    mu_y = windows_gt.mean(axis=(-2, -1))
    
    sigma_x_sq = windows_pred.var(axis=(-2, -1))
    sigma_y_sq = windows_gt.var(axis=(-2, -1))
    sigma_xy = (windows_pred * windows_gt).mean(axis=(-2, -1)) - mu_x * mu_y
    
    C1 = (0.01 * data_range) ** 2
    C2 = (0.03 * data_range) ** 2
    
    ssim_map = ((2 * mu_x * mu_y + C1) * (2 * sigma_xy + C2)) / \
               ((mu_x ** 2 + mu_y ** 2 + C1) * (sigma_x_sq + sigma_y_sq + C2))
    return float(ssim_map.mean())

def compute_lpips(features_pred: list, features_gt: list, weights: list) -> float:
    """Compute LPIPS as weighted L2 distance between feature maps."""
    # Sources do not provide the exact AlexNet layer weights; standard implementation extracts features from layers conv1, conv2, fc7, etc. [S5]
    dist = 0.0
    for f_pred, f_gt, w in zip(features_pred, features_gt, weights):
        dist += w * np.mean((f_pred - f_gt) ** 2)
    return float(dist)

def compute_chamfer_distance(points_pred: np.ndarray, points_gt: np.ndarray) -> float:
    """Compute Chamfer Distance between two point clouds."""
    dist_matrix = np.linalg.norm(points_pred[:, np.newaxis, :] - points_gt[np.newaxis, :, :], axis=2)
    min_dist_pred = np.min(dist_matrix, axis=1)
    min_dist_gt = np.min(dist_matrix, axis=0)
    cd = np.mean(min_dist_pred ** 2) + np.mean(min_dist_gt ** 2)
    return float(cd * 1e5)
```

### Edge Cases and Pitfalls
*   **Real-world Degradation:** Performance degrades on real-world data (e.g., BlendedMVS, Bag of Chips) due to varying exposures, rough geometry, and insufficient background for ambient illumination reconstruction [S7].
*   **Variance in Path Tracing:** Methods without importance sampling exhibit high per-pixel variance at higher detail levels [S10].
*   **Storage Comparison:** Storage footprint comparisons must use identical compression formats (e.g., zip) to be fair [S6].
*   **Metric Interpretation:** PSNR/SSIM higher is better; MSE/DSSIM/LPIPS/CD lower is better [S1, S5].

## Subtopics

### [Reference-free Image Quality Metrics](15295-reference-free-image-quality-metrics.md)
Provides objective assessment when ground truth is unavailable, evaluating intrinsic statistical properties like chaos, clarity, and contrast.

### [Pearson's Correlation Coefficient (PCC)](15333-pearson-s-correlation-coefficient-pcc.md)
Computes correlation between predicted and subjective scores to validate metric reliability.

### [Statistical Correlation and Consistency Metrics](18584-statistical-correlation-and-consistency-metrics.md)
Assesses linearity and monotonicity of objective metrics against Mean Opinion Scores (MOS).

### [Target-Focused Quantitative Evaluation](18844-target-focused-quantitative-evaluation.md)
Computes PSNR, SSIM, and LPIPS within a foreground bounding box to isolate local fidelity from background noise.

### Real-world Dataset Evaluation
Evaluates methods on real-world scenes (BlendedMVS, Bag of Chips) using last 10 images or last 1/5 of images respectively [S7]. Performance degrades due to exposure variance and rough geometry [S7].

### Differentiable Vectorization Benchmark
Evaluates multi-scale methods by recovering positions of 2D disks with known colors from a reference image (128x128) [S8]. Uses Wasserstein distance on histograms for comparison, unlike L2 error used by others [S8]. Parameters: $\alpha \in [1, 5, 15]$, $\sigma \in [1, 5, 15, 45]$ [S8].

### Pixel Accuracy
Computes the proportion of correctly classified pixels over the total number of pixels [S9]. Simple but insensitive to class imbalance [S9].

### TLIP Error Metric
Approximates perceived difference when alternating between rendered and ground truth images [S10]. Requires unlimited path depth with Russian Roulette killing [S10]. High variance at high detail levels due to lack of importance sampling [S10].

### Human-Aligned Evaluator
Uses Multimodal Large Language Models (MLLMs) to perform qualitative assessments aligned with human visual perception and user intent [S11, unofficial]. Inputs include rendering pairs, evaluation aspects, and user intent specifications [S11, unofficial].

## Operating characteristics

*   **Time Complexity:** Depends on the metric. MSE/PSNR/SSIM are $O(N)$ where $N$ is pixel count [G]. LPIPS requires forward pass through a CNN ($O(N \cdot C \cdot K^2)$) [G]. Chamfer Distance is $O(N \cdot M)$ for point clouds, often optimized with KD-trees [G].
*   **Memory Complexity:** Minimal for pixel-wise metrics [G]. LPIPS requires storing network weights [G]. Chamfer Distance requires storing point clouds [G].
*   **Performance:** NVR+ achieves MSE 14.3, DSSIM 0.012, Perceptual 8.21, outperforming alternatives [S1]. For 256 disks, the proposed method achieves PSNR 21.57 and SSIM 0.90, significantly better than GP (PSNR 9.60) [S8].
*   **Strengths:** Standardized comparison; captures different aspects (pixel-level, structural, perceptual, geometric) [S1, S4, S5].
*   **Limitations:** Pixel-wise metrics (PSNR/SSIM) may not correlate perfectly with human perception [S5]. Real-world evaluation is sensitive to dataset artifacts [S7].

## Background

Originating from image processing and computer vision, these metrics have been adapted for volume rendering and neural rendering benchmarks [S1, S5]. The VfxDB benchmark introduced set-level MMD and CLIP-Text for 3D coherence and semantic alignment [S4]. The TLIP metric was introduced for path tracing evaluation [S10]. Recent work incorporates MLLMs for human-aligned evaluation [S11, unofficial].

## Sources

[S1] Neural Voxel Renderer: Learning an Accurate and Controllable Rendering Tool, https://doi.org/10.1109/cvpr42600.2020.00546, fetched 2026-10-26
[S2] DCCVT: Differentiable Clipped Centroidal Voronoi Tessellation, https://arxiv.org/abs/2601.13603v1, fetched 2026-10-26
[S3] Fhz2346/3D-Gaussian-Splatting, https://github.com/Fhz2346/3D-Gaussian-Splatting, fetched 2026-10-27 (unofficial)
[S4] VfxDB: A Visual Effects Volume Dataset and Benchmark for ..., https://vfxdb-official.github.io/VfxDB/, fetched 2026-10-28
[S5] PDF MoE-INR: Implicit Neural Representation with Mixture-of-Experts for ..., https://academicweb.nd.edu/~cwang11/papers/vis25-moeinr.pdf, fetched 2026-10-29
[S6] Heat Kernel Textures the Geodesic Gaussians That Do Not Splat, https://doi.org/10.1007/978-3-032-37595-7_17, fetched 2026-10-29
[S7] A Pre-convolved Representation for Plug-and-Play Neural Illumination Fields, https://doi.org/10.1609/aaai.v38i7.28618, fetched 2026-10-29
[S8] Locally Orderless Images for Optimization in Differentiable Rendering, https://doi.org/10.1109/cvpr52734.2025.00541, fetched 2026-10-26
[S9] Semantically-aware Neural Radiance Fields for Visual Scene Understanding: A Comprehensive Review, https://link.springer.com/article/10.1007/s11263-025-02663-5, fetched 2026-10-27
[S10] Neural Prefiltering for Correlation-Aware Levels of Detail, https://zenodo.org/records/8420313, fetched 2026-10-26
[S11] IntuiTF: MLLM-Guided Transfer Function Optimization for Direct Volume Rendering, https://arxiv.org/abs/2506.18407v2, fetched 2026-10-26 (unofficial)
