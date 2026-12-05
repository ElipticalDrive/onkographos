# Frequency Regularization

Also called: Amplitude and Phase Discrepancy Regularization, Improved Optimization via Regularization

## Overview
Frequency Regularization (FR) is a training-time constraint for 3D Gaussian Splatting that minimizes the discrepancy between the frequency spectrum of rendered images and ground truth images to alleviate over-reconstruction and improve Gaussian densification [S2]. Unlike naive pixel-wise L1 loss, which results in small gradients in over-reconstructed regions and prevents effective densification, FR increases pixel gradients in these regions by explicitly disentangling frequency components [S2]. It operates in the Fourier domain rather than the spatial or geometric domain, directly targeting the spectral distribution of the rendering error [S2].

## How it works
**Inputs and Outputs:**
- **Inputs:** Rendered image $\hat{I} \in \mathbb{R}^{H \times W \times C}$ and ground truth image $I \in \mathbb{R}^{H \times W \times C}$, where $H$ and $W$ are height and width, and $C$ is the number of channels [S2].
- **Outputs:** Regularization loss terms $d_a$ (amplitude discrepancy) and $d_p$ (phase discrepancy) [S2].

**Data Structures:**
- Complex frequency values $F(u, v)$ and $\hat{F}(u, v)$ stored as pairs of real and imaginary components [S2].
- Amplitude $|F(u, v)|$ and phase $\angle F(u, v)$ derived from complex values [S2].

**Steps:**
1. **Compute 2D Discrete Fourier Transform (DFT):** Convert the rendered image $\hat{I}$ and ground truth image $I$ into their frequency representations $\hat{F}$ and $F$ [S2]. For each channel, the DFT is computed as [S2]:
   $$ F(u, v) = \sum_{x=0}^{H-1} \sum_{y=0}^{W-1} I(x, y) \cdot e^{-i2\pi(\frac{u}{H}x + \frac{v}{W}y)} $$
   where $(x, y)$ are image coordinates, $(u, v)$ are frequency coordinates, $I(x, y)$ is the pixel value, and $F(u, v)$ is the complex frequency value [S2]. This is performed for all channels [S2].
2. **Compute Amplitude and Phase:** For each frequency component $(u, v)$, calculate the amplitude and phase for both the rendered and ground truth spectra [S2]:
   $$ |F(u, v)| = \sqrt{\text{Re}(u, v)^2 + \text{Im}(u, v)^2} $$
   $$ \angle F(u, v) = \arctan\left(\frac{\text{Im}(u, v)}{\text{Re}(u, v)}\right) $$
   where $\text{Re}(u, v)$ and $\text{Im}(u, v)$ are the real and imaginary components of $F(u, v)$ [S2].
3. **Calculate Discrepancies:** Compute the total amplitude discrepancy $d_a$ and total phase discrepancy $d_p$ using the Euclidean metric averaged over the frequency grid [S2]:
   $$ d_a = \sqrt{\frac{1}{HW} \sum_{x=0}^{H-1} \sum_{y=0}^{W-1} (|F(u, v)| - |\hat{F}(u, v)|)^2} $$
   $$ d_p = \sqrt{\frac{1}{HW} \sum_{x=0}^{H-1} \sum_{y=0}^{W-1} (\angle F(u, v) - \angle \hat{F}(u, v))^2} $$
   where $F(u, v)$ and $\hat{F}(u, v)$ denote the complex frequency values of $I$ and $\hat{I}$ respectively [S2]. Note: The source notation uses $x, y$ as summation indices over the $H \times W$ grid, representing the frequency domain coordinates [S2].
4. **Combine Loss:** The total frequency regularization loss $\mathcal{L}_{freq}$ is computed as a weighted sum of $d_a$ and $d_p$ [S2]. The specific weighting coefficients are not detailed in the primary source [S2].

**Parameters:**
- **Optimizer:** Adam optimizer [S2].
- **Framework:** PyTorch [S2].
- **Rasterization:** Custom CUDA kernels from 3D-GS are retained [S2].
- **Frequency Annealing:** An advanced variant uses an annealing technique to progressively leverage low-to-high frequencies, employing a low-pass filter $H_l$ and dynamic high-pass filter $H_h$ in Fourier space to achieve coarse-to-fine densification [S2].

**Edge Cases and Pitfalls:**
- **Over-reconstruction vs. Under-reconstruction:** Naive FR without annealing can bias the splatting towards undesirable artifacts if low and high frequencies are not distinguished [S2].
- **Gradient Vanishing:** In well-reconstructed regions, gradients may be small; FR helps by maintaining significant gradients in over-reconstructed regions, facilitating densification [S2].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import torch

def compute_frequency_regularization(rendered_image: torch.Tensor, ground_truth_image: torch.Tensor) -> tuple:
    """
    Computes amplitude and phase discrepancies between rendered and ground truth images.
    Args:
        rendered_image: Tensor of shape (H, W, C).
        ground_truth_image: Tensor of shape (H, W, C).
    Returns:
        d_a: Amplitude discrepancy scalar.
        d_p: Phase discrepancy scalar.
    """
    # Convert to (C, H, W) for FFT
    rendered = rendered_image.permute(2, 0, 1).float()
    ground_truth = ground_truth_image.permute(2, 0, 1).float()
    
    H, W = rendered.shape[1], rendered.shape[2]
    
    # Compute 2D FFT (standard implementation of the DFT formula)
    F_rendered = torch.fft.fft2(rendered)
    F_gt = torch.fft.fft2(ground_truth)
    
    # Compute Amplitude and Phase
    amp_rendered = torch.abs(F_rendered)
    amp_gt = torch.abs(F_gt)
    phase_rendered = torch.angle(F_rendered)
    phase_gt = torch.angle(F_gt)
    
    # Compute Discrepancies (sum over H*W grid per channel, then average)
    # Source formula sums over x,y (grid points) for each channel
    amp_diff_sq = (amp_rendered - amp_gt) ** 2
    d_a = torch.sqrt(torch.mean(amp_diff_sq))
    
    phase_diff_sq = (phase_rendered - phase_gt) ** 2
    d_p = torch.sqrt(torch.mean(phase_diff_sq))
    
    return d_a, d_p
```

## Subtopics

### [Scale Regularization](9855-scale-regularization.md)
Scale regularization is a training-time constraint used in 3D Gaussian Splatting to prevent the formation of excessively large Gaussians, which can degrade rendering quality, cause aliasing artifacts, and destabilize optimization. It specifically addresses issues arising from unconstrained Gaussian scale growth by penalizing scales that exceed a predefined maximum or geometric resolution threshold. Unlike general isotropic regularization which merely encourages equal scaling in all directions, this method ties the scale limit directly to the geometric resolution of the underlying mesh or the maximum sampling frequency of the scene.

## Operating characteristics
- **Time Complexity:** Not given in the sources.
- **Memory Complexity:** Not given in the sources.
- **Performance:** Improves Gaussian densification in over-reconstructed regions by increasing gradients where L1 loss fails [S2].
- **Strengths:** Explicitly handles frequency domain errors; effective for scenes with high-frequency details; mitigates over-reconstruction [S2].
- **Limitations:** Computationally more expensive than spatial losses; requires careful tuning of frequency annealing filters to avoid artifacts [S2].
- **When to use:** When over-reconstruction is prevalent and standard densification fails to refine details; when high-frequency fidelity is critical [S2].
- **When not to use:** When computational resources are severely limited; when the scene is low-frequency and simple spatial losses suffice [S2].

## Background
Frequency Regularization was introduced as part of the FreGS method to improve 3D Gaussian Splatting optimization [S2]. It addresses the limitations of pixel-wise L1 loss, which cannot differentiate between over-reconstructed and well-reconstructed regions, leading to redundant Gaussians [S2]. The method leverages the fact that amplitude and phase in the Fourier domain capture different image information, allowing for more precise control over densification [S2]. It is cited in surveys as a key direction for improving 3D GS optimization alongside geometry-aware approaches [S1].

## Sources
[S1] A Survey on 3D Gaussian Splatting, https://doi.org/10.1145/3807511, fetched 2026-10-27
[S2] FreGS: 3D Gaussian Splatting with Progressive Frequency Regularization, https://doi.org/10.1109/cvpr52733.2024.02024, fetched 2026-10-26
[S3] Gaussian Splatting — All Variants Cheat Sheet, https://www.chengjianglong.com/ml/3D-Gaussian_Splatting_SOTA_Updated.html, fetched 2026-10-27 (unofficial)
[S4] 3D Gaussian Splatting Rasterization: A Survey, https://doi.org/10.20944/preprints202607.0776.v2, fetched 2026-10-26 (unofficial)
