# SSIM Metric Calculation

Also called: SSIM (Structural Similarity Index Measure), SSIM Map Computation, Structural Similarity, Structural Similarity Index, Structural Similarity Index Measure, Structural Similarity Index Metric (SSIM)

## Overview
SSIM is a full-reference image quality metric that evaluates perceptual fidelity by comparing local luminance, contrast, and structural information between a rendered image and a ground truth target [S2][S3, unofficial][S5]. It sets itself apart from pixel-wise metrics like MSE by modeling the Human Visual System's adaptation to structured natural scene information, providing a score that correlates better with human perception [S9, unofficial][S12]. The output is a similarity index ranging from -1 to 1, where 1 indicates identical images; in practice, it is often normalized to [0, 1] or used as a loss term ($1 - \text{SSIM}$) for optimization [S10][S16, unofficial].

## How it works
**Inputs and Outputs:**
- Input: Two images $I$ (reference) and $J$ (comparison/rendered), typically 4D tensors of shape $(B, C, H, W)$ with values in $[0, 1]$ or $[0, L]$ [S11, S14, unofficial].
- Output: A scalar Mean SSIM (MSSIM) score, computed by averaging the per-pixel SSIM values over all pixels and channels [S7][S14, unofficial]. The local SSIM error map is defined as $1 - \text{SSIM}$ [S6].

**Data Structures:**
- Gaussian Window $W$: A 2D tensor of size $11 \times 11$ containing circular symmetric Gaussian weights with standard deviation $\sigma_w = 1.5$, normalized such that $\sum w_i = 1$ [S7][S11, unofficial].
- Constants: $C_1 = (K_1 L)^2$, $C_2 = (K_2 L)^2$, where $L$ is the dynamic range (e.g., 1.0 for normalized float, 255 for 8-bit) [S2, S7]. Typical values: $K_1 = 0.01$, $K_2 = 0.03$ [S7][S11, unofficial].

**Steps:**
1. **Window Initialization**: Generate the $11 \times 11$ Gaussian kernel $W$ with $\sigma_w = 1.5$ [S7][S11, unofficial].
2. **Local Statistics Computation**: For each channel, compute local means and variances using 2D convolution with $W$ and padding $\text{window\_size} // 2$ [S14, unofficial]:
   - $\mu_I = I * W$
   - $\mu_J = J * W$
   - $\mu_I^2 = \mu_I \cdot \mu_I$
   - $\mu_J^2 = \mu_J \cdot \mu_J$
   - $\mu_{IJ} = \mu_I \cdot \mu_J$
   - $\sigma_I^2 = (I^2 * W) - \mu_I^2$
   - $\sigma_J^2 = (J^2 * W) - \mu_J^2$
   - $\sigma_{IJ} = (I \cdot J * W) - \mu_{IJ}$
   *(Note: The convolutional approximation computes $\mathbb{E}[X^2] - \mathbb{E}[X]^2$, which matches the population covariance normalization used in standard implementations [S6][S14, unofficial].)*
3. **Per-Pixel SSIM Calculation**: Apply the SSIM formula to each pixel location:
   $$ \text{SSIM}(I, J) = \frac{(2\mu_I \mu_J + C_1)(2\sigma_{IJ} + C_2)}{(\mu_I^2 + \mu_J^2 + C_1)(\sigma_I^2 + \sigma_J^2 + C_2)} $$
   [S2, S7][S14, unofficial].
4. **Aggregation**: Average the per-pixel SSIM values over all pixels and channels to obtain the final MSSIM score [S7][S14, unofficial].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import torch

def gaussian_kernel(window_size: int, sigma: float, device: torch.device) -> torch.Tensor:
    """Create a 2D Gaussian kernel."""
    coords = torch.arange(window_size, dtype=torch.float32, device=device) - window_size // 2
    g = torch.exp(-((coords ** 2) / (2 * sigma ** 2)))
    g = g / g.sum()
    return torch.outer(g, g)

def conv2d(input: torch.Tensor, kernel: torch.Tensor, padding: int) -> torch.Tensor:
    """Manual 2D convolution for multi-channel tensors."""
    channels = input.shape[1]
    out = torch.zeros_like(input)
    for c in range(channels):
        out[:, c] = torch.nn.functional.conv2d(input[:, c:c+1], kernel, padding=padding).squeeze(1)
    return out

def ssim(
    img1: torch.Tensor,
    img2: torch.Tensor,
    window_size: int = 11,
    sigma: float = 1.5,
    C1: float = 0.01 ** 2,
    C2: float = 0.03 ** 2,
) -> torch.Tensor:
    """
    Compute SSIM between two images.
    img1, img2: (B, C, H, W) tensors.
    """
    img1 = img1.float()
    img2 = img2.float()
    
    kernel = gaussian_kernel(window_size, sigma, img1.device)
    kernel = kernel.unsqueeze(0).unsqueeze(0).repeat(img1.shape[1], 1, 1, 1)
    padding = window_size // 2
    
    mu1 = conv2d(img1, kernel, padding)
    mu2 = conv2d(img2, kernel, padding)
    
    mu1_sq = mu1.pow(2)
    mu2_sq = mu2.pow(2)
    mu12 = mu1 * mu2
    
    sigma1_sq = conv2d(img1 * img1, kernel, padding) - mu1_sq
    sigma2_sq = conv2d(img2 * img2, kernel, padding) - mu2_sq
    sigma12 = conv2d(img1 * img2, kernel, padding) - mu12
    
    numerator = (2 * mu12 + C1) * (2 * sigma12 + C2)
    denominator = (mu1_sq + mu2_sq + C1) * (sigma1_sq + sigma2_sq + C2)
    
    ssim_map = numerator / denominator
    return ssim_map.mean()
```

**Parameters:**
- `window_size`: Size of the Gaussian window. Default is 11 [S11, S14, unofficial].
- `sigma`: Standard deviation of the Gaussian kernel. Default is 1.5 [S11, S14, unofficial].
- `C1`, `C2`: Stability constants. Default $C_1 = 0.01^2$, $C_2 = 0.03^2$ [S11, S14, unofficial].
- `data_range`: Dynamic range of pixel values. Default 1.0 for normalized RGB images, or 255 for 8-bit images [S7][S14, unofficial].

**Edge Cases and Pitfalls:**
- Input tensors must be 4D with shape $(B, C, H, W)$ [S11, unofficial].
- Image shape mismatch between rendered and ground truth tensors raises errors [S14, unofficial].
- SSIM assumes spatial alignment; it does not evaluate color fidelity or perceptual uniformity of the color space itself [S17].
- The metric is sensitive to noise and artifacts that disrupt local structure [S12].

## Subtopics

### [Accelerated SH and Differentiable Loss Computation](4475-accelerated-sh-and-differentiable-loss-computation.md)
Optimizes 3D Gaussian Splatting training by decoupling Spherical Harmonic updates and fusing SSIM loss kernels to reduce computational bottlenecks.

### [3D Distance-Aware SSIM](13360-3d-distance-aware-ssim.md)
Computes structural similarity in 3D world space rather than 2D image space to prevent invalid penalties between adjacent pixels originating from different viewpoints.

### [DSSIM Loss](16964-dssim-loss.md)
A composite loss combining weighted MSE and SSIM, adapted for 3D volumes via 2D slice averaging or full 3D neighborhoods to preserve high-frequency details.

### [SSIM Gradient via Convolution](24175-ssim-gradient-via-convolution.md)
Reforms the SSIM gradient as a weighted sum of three convolutions, enabling efficient computation via Fast Fourier Transform (FFT) for differentiable optimization.

### SSIM Window Initialization
Creates and caches a 2D Gaussian window (size 11x11, sigma 1.5) for efficient SSIM loss computation [S19, unofficial].

### GMSD Metric Calculation
Evaluates deviation in gradient magnitude between original and reconstructed images, effective for preserving edges and fine details [S20].

### Reverse SSIM (R-SSIM)
Defined as $1 - \text{SSIM}$, providing a more intuitive representation of image quality differences in AMR data visualization where standard SSIM values are too close to distinguish [S21].

### VET Error Metric Selection
Uses SSIM as an error metric in Visual Error Tomography (VET) to guide point spawning in thin locations, outperforming L1 and L2 errors [S22].

### MS-SSIM
Multi-Scale SSIM, which blurs images in stages, computes SSIM at each stage, and weights these values to obtain a final score, aligning better with human visual characteristics [S1, S15].

## Operating characteristics
- **Time and Memory Complexity**: Not given in the sources.
- **Performance**: SSIM correlates better with human perception than PSNR, especially for structural distortions [S12].
- **Strengths**: Captures structural information, luminance, and contrast [S12, S15].
- **Limitations**: Sensitive to spatial misalignment; not suitable for color fidelity evaluation alone; requires full-reference images [S17].
- **When to Use**: Evaluating perceptual quality of rendered images by comparing luminance, contrast, and structural integrity [S12].
- **When Not to Use**: When color fidelity is the primary concern, as SSIM measures structural similarity and luminance rather than colorimetric difference [S17].

## Background
SSIM was proposed by Wang et al. as a full-reference image quality metric that models the Human Visual System's sensitivity to structural information [S9, unofficial][S11, unofficial]. It is widely used in neural rendering pipelines (e.g., NeRF, 3DGS) as a loss function to optimize rendered images against ground truth [S16, unofficial][S12]. The metric is commonly used in image compression, transmission, and processing to assess image quality loss [S15].

## Sources
[S1] Visual Expression of Volumetric Smoke Animation by Dynamic Luminance Information, https://doi.org/10.12792/icisip2019.023, fetched 2026-10-28
[S2] Neural Radiance Fields in 3D Vision: A Comprehensive Review, https://doi.org/10.26599/cvm.2026.9450535, fetched 2026-10-28
[S3] From reconstruction to reasoning : neural radiance fields for comprehensive 3D scene understanding, https://theses.hal.science/tel-05693528v1, fetched 2026-10-26 (unofficial)
[S4] Differentiable Voxel-based X-ray Rendering Improves Sparse-View 3D CBCT Reconstruction, https://doi.org/10.48550/arxiv.2411.19224, fetched 2026-10-26 (unofficial)
[S5] Performance Evaluation and Optimization of 3D Gaussian Splatting in Indoor Scene Generation and Rendering, https://doi.org/10.3390/ijgi14010021, fetched 2026-10-26
[S6] Practical Evaluation of Standard 3D Gaussian Splatting for Real-World Scene Reconstruction., https://doi.org/10.3390/s26185754, fetched 2026-10-26
[S7] S3IM: Stochastic Structural SIMilarity and Its Unreasonable Effectiveness for Neural Fields, https://doi.org/10.1109/iccv51070.2023.01652, fetched 2026-10-26
[S8] Leveraging Neural Radiance Fields for Large-Scale 3D Reconstruction from Aerial Imagery, https://doi.org/10.3390/rs16244655, fetched 2026-10-26
[S9] Real-Time Ray Traced Voxel Global Illumination, https://doi.org/10.34626/0vdq-7m27, fetched 2026-10-26 (unofficial)
[S10] Neural Radiance Fields-Based 3D Reconstruction of Power Transmission Lines Using Progressive Motion Sequence Images., https://doi.org/10.3390/s23239537, fetched 2026-10-26
[S11] emmanueladutwum123/nerf-from-scratch, https://github.com/emmanueladutwum123/nerf-from-scratch, fetched 2026-10-26 (unofficial)
[S12] Semantically-aware Neural Radiance Fields for Visual Scene Understanding: A Comprehensive Review, https://link.springer.com/article/10.1007/s11263-025-02663-5, fetched 2026-10-27
[S13] Discretized Gaussian Representation for Tomographic Reconstruction, https://doi.org/10.1109/ICCV51701.2025.02325, fetched 2026-10-27
[S14] 3DAgentWorld/Advanced3DGS, https://github.com/3DAgentWorld/Advanced3DGS, fetched 2026-10-27 (unofficial)
[S15] Neural Radiance Field-based Visual Rendering: a Comprehensive Review, https://ieeexplore.ieee.org/abstract/document/11455380, fetched 2026-10-30
[S16] 3D Gaussian Splatting - Paper Explained, Training NeRFStudio, https://learnopencv.com/3d-gaussian-splatting/, fetched 2026-10-28 (unofficial)
[S17] A CIEDE2000-Based Framework for Evaluating Color Fidelity of 3D Gaussian Splatting in Immersive Media, https://doi.org/10.5909/jbe.2026.31.4.542, fetched 2026-10-29
[S18] Précision et qualité en reconstruction tomographique : algorithmes et applications, https://doi.org/10.70675/d2bc4875z6a5az46afz9289z2fe16b3a43f3, fetched 2026-10-30 (unofficial)
[S19] Show HN: Msplat – 3D Gaussian Splatting training in ~90s on M4 Max, native Metal, https://github.com/rayanht/msplat, fetched 2026-10-26 (unofficial)
[S20] The Adaption of Recent New Concepts in Neural Radiance Fields and Their Role for High-Fidelity Volume Reconstruction in Medical Images., https://doi.org/10.3390/s24185923, fetched 2026-10-26
[S21] Analyzing Impact of Data Reduction Techniques on Visualization for AMR Applications Using AMReX Framework, https://doi.org/10.1145/3624062.3625123, fetched 2026-10-27
[S22] VET: Visual Error Tomography for Point Cloud Completion and High-Quality Neural Rendering, https://doi.org/10.1145/3610548.3618212, fetched 2026-10-26
