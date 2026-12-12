# Frequency Regularization

Also called: Amplitude and Phase Discrepancy Regularization, Improved Optimization via Regularization

## Overview
Frequency Regularization (FR) is a training-time constraint for 3D Gaussian Splatting that minimizes the discrepancy between the frequency spectrum of rendered images and ground truth images in the Fourier domain [S2]. It solves the problem of over-reconstruction and inefficient Gaussian densification, where naive pixel-wise losses (like L1) fail to distinguish between well-reconstructed regions and those with redundant Gaussians, leading to blurred details or excessive Gaussian counts [S2]. Unlike sibling methods that operate in the spatial or geometric domains, FR explicitly disentangles frequency components to push Gaussians toward high-frequency regions, thereby improving structural integrity and convergence speed [S2][S3, unofficial].

## How it works
**Inputs:**
- Rendered image $\hat{I} \in \mathbb{R}^{H \times W \times C}$ from the current Gaussian representation [S2].
- Ground truth image $I \in \mathbb{R}^{H \times W \times C}$ [S2].
- Image dimensions $H$ (height) and $W$ (width) [S2].

**Outputs:**
- Scalar loss values $d_a$ (amplitude discrepancy) and $d_p$ (phase discrepancy), which are added to the total training loss [S2].

**Data Structures:**
- Complex frequency matrices $F$ and $\hat{F}$ of size $H \times W \times C$ [S2].
- Amplitude matrices $|F|$ and $|\hat{F}|$ of size $H \times W \times C$ [S2].
- Phase matrices $\angle F$ and $\angle \hat{F}$ of size $H \times W \times C$ [S2].

**Steps:**
1. **Fourier Transform:** Compute the 2D Discrete Fourier Transform (DFT) for each channel $c$ of the rendered image $\hat{I}$ and ground truth image $I$ to obtain complex frequency representations $\hat{F}$ and $F$ [S2].
   $$ \hat{F}(u, v, c) = \sum_{x=0}^{H-1} \sum_{y=0}^{W-1} \hat{I}(x, y, c) \cdot e^{-i2\pi(\frac{u}{H}x + \frac{v}{W}y)} $$
   $$ F(u, v, c) = \sum_{x=0}^{H-1} \sum_{y=0}^{W-1} I(x, y, c) \cdot e^{-i2\pi(\frac{u}{H}x + \frac{v}{W}y)} $$
   where $(x, y)$ are spatial coordinates, $(u, v)$ are frequency coordinates ($0 \le u < H, 0 \le v < W$), and $i$ is the imaginary unit [S2].

2. **Amplitude and Phase Extraction:** For each frequency component $(u, v, c)$, compute the amplitude and phase for both rendered and ground truth spectra [S2].
   $$ |\hat{F}(u, v, c)| = \sqrt{\text{Re}(\hat{F}(u, v, c))^2 + \text{Im}(\hat{F}(u, v, c))^2} $$
   $$ \angle \hat{F}(u, v, c) = \arctan\left(\frac{\text{Im}(\hat{F}(u, v, c))}{\text{Re}(\hat{F}(u, v, c))}\right) $$
   $$ |F(u, v, c)| = \sqrt{\text{Re}(F(u, v, c))^2 + \text{Im}(F(u, v, c))^2} $$
   $$ \angle F(u, v, c) = \arctan\left(\frac{\text{Im}(F(u, v, c))}{\text{Re}(F(u, v, c))}\right) $$
   where $\text{Re}(\cdot)$ and $\text{Im}(\cdot)$ denote the real and imaginary parts, respectively [S2].

3. **Discrepancy Calculation:** Compute the root-mean-square error between the amplitudes and phases across all pixels and channels [S2].
   $$ d_a = \sqrt{\frac{1}{HWC} \sum_{c=0}^{C-1} \sum_{u=0}^{H-1} \sum_{v=0}^{W-1} \left( |F(u, v, c)| - |\hat{F}(u, v, c)| \right)^2} $$
   $$ d_p = \sqrt{\frac{1}{HWC} \sum_{c=0}^{C-1} \sum_{u=0}^{H-1} \sum_{v=0}^{W-1} \left( \angle F(u, v, c) - \angle \hat{F}(u, v, c) \right)^2} $$
   Note: The source formulas [S2] contain a typographical error summing over spatial indices $(x,y)$ while evaluating frequency values $F(u,v)$; the summation is corrected here to frequency coordinates $(u,v)$ per the method's intent [S2].

4. **Loss Integration:** The total frequency regularization loss $L_{FR}$ is typically a weighted sum of $d_a$ and $d_p$, added to the primary photometric loss [G].
   $$ L_{FR} = \lambda_a d_a + \lambda_p d_p $$
   where $\lambda_a$ and $\lambda_p$ are hyperparameters [G].

**Parameters:**
- Optimizer: Adam [S2].
- Framework: PyTorch [S2].
- Rasterization: Custom CUDA kernels from 3D-GS [S2].
- Typical values for $\lambda_a, \lambda_p$: Not given in the sources.

**Edge Cases and Pitfalls:**
- **Phase Discontinuities:** The $\arctan$ function is discontinuous at $\pm \pi$, and small perturbations near these boundaries can cause gradient spikes, though the source does not specify explicit unwrapping [S2].
- **Zero Amplitude:** If $|\hat{F}(u, v, c)|$ or $|F(u, v, c)|$ is zero, the phase is undefined, requiring a numerical epsilon for stability [G].
- **Resolution:** The DFT is computed on the full image resolution, with upsampling used during training (e.g., after 500 iterations) to increase resolution [S2].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import torch

def frequency_regularization_loss(rendered_image: torch.Tensor, ground_truth: torch.Tensor) -> torch.Tensor:
    """
    Computes the amplitude and phase discrepancy loss between rendered and ground truth images.
    
    Args:
        rendered_image: Tensor of shape (H, W, C) or (B, H, W, C).
        ground_truth: Tensor of shape (H, W, C) or (B, H, W, C).
        
    Returns:
        Scalar loss tensor.
    """
    # Ensure inputs are float32
    rendered_image = rendered_image.float()
    ground_truth = ground_truth.float()
    
    # Compute 2D FFT over height and width dimensions [S2]
    F_rendered = torch.fft.fft2(rendered_image, dim=(-2, -1))
    F_gt = torch.fft.fft2(ground_truth, dim=(-2, -1))
    
    # Compute Amplitude and Phase [S2]
    amp_rendered = torch.abs(F_rendered)
    amp_gt = torch.abs(F_gt)
    phase_rendered = torch.angle(F_rendered)
    phase_gt = torch.angle(F_gt)
    
    # Compute Amplitude Discrepancy (RMS) [S2]
    diff_amp = amp_rendered - amp_gt
    d_a = torch.sqrt(torch.mean(diff_amp ** 2))
    
    # Compute Phase Discrepancy (RMS) [S2]
    diff_phase = phase_rendered - phase_gt
    d_p = torch.sqrt(torch.mean(diff_phase ** 2))
    
    # Return combined loss. Weights are not specified in sources [G].
    return d_a + d_p
```

## Subtopics

### DWTGS
DWTGS is a variant designed for sparse-view 3D Gaussian Splatting [S4, unofficial]. It replaces the standard Fourier transform with a Discrete Wavelet Transform (DWT) applied to the rendered image [S4, unofficial]. Instead of penalizing frequency spectrum discrepancies, it penalizes the loss in the wavelet domain to encourage sharper edges [S4, unofficial].

## Operating characteristics
- **Time Complexity:** The 2D DFT has a complexity of $O(HW \log(HW))$ per image using FFT [G].
- **Memory Complexity:** Requires storing the complex frequency matrices $F$ and $\hat{F}$, doubling the memory requirement for the image tensors during the backward pass [G].
- **Performance:** FR significantly increases pixel gradients in over-reconstruction regions, enabling more effective adaptive densification compared to L1 loss [S2].
- **Strengths:** Explicitly addresses over-reconstruction; improves Gaussian densification efficiency; disentangles frequency components to guide optimization [S2].
- **Limitations:** Computationally expensive due to FFT; requires an annealing technique to avoid biasing splatting towards undesirable artifacts [S2].
- **When to use:** When over-reconstruction is prevalent, or when high-frequency detail preservation is critical and computational resources allow for the overhead [G].
- **When not to use:** In resource-constrained environments or when training time is a primary bottleneck [G].

## Background
Frequency Regularization was introduced in the context of 3D Gaussian Splatting optimization improvements, specifically in the work "FreGS: 3D Gaussian Splatting with Progressive Frequency Regularization" [S2]. It addresses the limitations of naive pixel-wise L1 loss, which fails to differentiate between well-reconstructed and over-reconstructed regions, leading to redundant Gaussians and blur [S2]. The method builds on the observation that frequency domain constraints can better guide the densification process by aligning the spectral distribution of rendered images with ground truth [S2]. It is part of a broader family of regularization techniques including geometry constraints and smoothed supervision [S1].

## Sources
[S1] A Survey on 3D Gaussian Splatting, https://doi.org/10.1145/3807511, fetched 2026-10-27
[S2] FreGS: 3D Gaussian Splatting with Progressive Frequency Regularization, https://doi.org/10.1109/cvpr52733.2024.02024, fetched 2026-10-26
[S3] Gaussian Splatting — All Variants Cheat Sheet, https://www.chengjianglong.com/ml/3D-Gaussian_Splatting_SOTA_Updated.html, fetched 2026-10-27 (unofficial)
[S4] 3D Gaussian Splatting Rasterization: A Survey, https://doi.org/10.20944/preprints202607.0776.v2, fetched 2026-10-26 (unofficial)
