# Smoothed 2D Supervision

Also called: Adaptive Gaussian blur strategy, Progressive Gaussian Blurring

## Overview
Smoothed 2D Supervision is a regularization technique that enhances the robustness of joint optimization by smoothing the 2D supervision signal [S1][S2, unofficial]. It solves the problem of noisy gradients and unstable camera alignment caused by high-frequency details in raw training images [S2, unofficial]. Unlike [Frequency Regularization](6130-frequency-regularization.md) which operates on positional encodings or frequency bands, this method explicitly blurs the input images with scheduled Gaussian kernels to restrict the spectrum of the learned 3D scene and stabilize gradients [S2, unofficial][S3].

## How it works
**Inputs and Outputs:**
- Input: Raw 2D training images $I_{\text{raw}}$, current iteration $t$, kernel schedule parameters [S1][S4].
- Output: Smoothed supervision images $I_{\text{smooth}}$ used in the rendering loss calculation [S2, unofficial][S3].

**Data Structures:**
- Gaussian Kernel $K$: Defined by standard deviation $\sigma$ and kernel size $w \times w$ [S4].
- Schedule State: Current $\sigma_t$ and $w_t$ [S2, unofficial][S4].

**Method Steps:**
1. **Initialize Kernel:** Start with a square kernel of size $9 \times 9$ and standard deviation $\sigma = 2.4$ [S4].
2. **Schedule Reduction:** Gradually reduce the blur intensity every $k_b = 100$ iterations until iteration 19,500 [S4]. The kernel size and $\sigma$ are reduced to 0 at 10,000 iterations [S2, unofficial] or progressively reduced to construct adaptive supervision [S3]. Sources disagree on the exact schedule end and reduction function; implementers should follow the specific schedule of the target paper [S2, unofficial][S4].
3. **Apply Blur:** Convolve the raw training image $I_{\text{raw}}$ with the current Gaussian kernel $K_t$ to produce $I_{\text{smooth}} = I_{\text{raw}} * K_t$ [S4].
4. **Downsampling Adjustment:** If downsampling is activated, lower the kernel size by the scale of downsampling at the current stage, as the initial hyperparameters are based on original image resolutions [S4].
5. **Pre-Densification Reduction:** Lower the blurring kernel size before densifying Gaussians to introduce extra signal on the gradient of erroneous Gaussians as the noise level reduces [S4].
6. **Loss Calculation:** Compute the rendering loss (e.g., L1 or LPIPS) between the rendered image and $I_{\text{smooth}}$ instead of $I_{\text{raw}}$ [S3].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import math

def get_smoothed_image(raw_image, iteration, schedule_end=19500, sigma_init=2.4, kernel_init=9):
    # Compute current sigma based on iteration
    # Sources disagree on schedule: [S4] reduces until 19500, [S2, unofficial] reduces to 0 at 10000
    progress = min(1.0, iteration / schedule_end)
    sigma = sigma_init * (1.0 - progress)
    
    # Compute kernel size from sigma
    # Standard Gaussian kernel size is 2 * ceil(3 * sigma) + 1
    kernel_size = max(1, int(2 * 3 * sigma + 1))
    if kernel_size % 2 == 0:
        kernel_size += 1
        
    # If sigma is effectively 0, return raw image
    if sigma <= 1e-6:
        return raw_image
        
    # Create separable 1D Gaussian kernel
    ax = [(i - (kernel_size - 1) / 2.0) for i in range(kernel_size)]
    gauss_1d = [math.exp(-0.5 * (x / sigma) ** 2) for x in ax]
    norm = sum(gauss_1d)
    gauss_1d = [g / norm for g in gauss_1d]
    
    # Create 2D kernel via outer product
    kernel_2d = [[g1 * g2 for g2 in gauss_1d] for g1 in gauss_1d]
    
    # Apply 2D convolution
    smoothed_image = convolve_2d(raw_image, kernel_2d)
    return smoothed_image

def convolve_2d(image, kernel):
    # Standard 2D convolution with zero-padding
    h, w = len(image), len(image[0])
    kh, kw = len(kernel), len(kernel[0])
    pad_h, pad_w = kh // 2, kw // 2
    result = [[0.0] * w for _ in range(h)]
    for i in range(h):
        for j in range(w):
            acc = 0.0
            for ki in range(kh):
                for kj in range(kw):
                    ni, nj = i + ki - pad_h, j + kj - pad_w
                    if 0 <= ni < h and 0 <= nj < w:
                        acc += image[ni][nj] * kernel[ki][kj]
            result[i][j] = acc
    return result
```

**Parameters:**
- Initial $\sigma$: 2.4 [S4].
- Initial Kernel Size: $9 \times 9$ [S4].
- Reduction Interval: Every 100 iterations [S4].
- End Iteration: 19,500 [S4] or 10,000 [S2, unofficial].

**Edge Cases and Pitfalls:**
- **Zero Sigma:** When $\sigma$ reaches 0, the kernel size becomes 1, and the image is unblurred [S2, unofficial].
- **Downsampling:** If the image is downsampled, the effective blur in pixel coordinates changes. The kernel size must be scaled down by the downsampling factor to maintain the same physical blur extent [S4].
- **Densification Timing:** Reducing blur too early or too late can affect densification. The kernel should be reduced before densification to provide stronger gradients for erroneous Gaussians [S4].
- **Precision:** Floating-point precision during convolution may accumulate error; use standard single-precision or higher [G].

## Subtopics

### [Randomly Scaled Kernel Parameter](7875-randomly-scaled-kernel-parameter.md)
Mitigates weak and noisy gradient signals by randomly scaling the kernel size during joint optimization, allowing combinations of different-sized kernels to guide training. Sets itself apart by dynamically adapting to diverse scene structures instead of using a fixed kernel. Chosen when a fixed kernel is overly aggressive or gentle for certain contexts.

### [Multiscale Pre-convolved Representation](10911-multiscale-pre-convolved-representation.md)
Stabilizes neural illumination field decomposition by enforcing consistency with pre-computed, roughness-adapted background reflections. Sets itself apart by explicitly modeling rough refractive surfaces and convolved backgrounds, allowing realistic specular reflections beyond kernel scale. Chosen when diffuse object color is incorrectly absorbed into the estimated environment map.

### [Soft Rasterization](13687-soft-rasterization.md)
Mitigates rasterization discontinuities by blending facet contributions near primitive edges. Sets itself apart by yielding slightly distorted images to backpropagate useful gradients and prevent vanishing gradients at boundaries. Chosen when standard hard rasterization causes sparse or vanishing gradients.

### Platonic GAN (pGAN)
A learning-based method for 2D supervision per class of reconstructed objects, used to pre-train a network for per-frame supervision of rising smoke [S5]. It improves depth artifacts but lacks temporal constraints, leading to incoherent solutions if not combined with temporal self-supervision [S5].

## Operating characteristics
**Time and Memory Complexity:**
Not given in the sources.

**Measured Performance:**
- Achieves 19.72 PSNR on DTU 3-view, improving over Baseline (19.54) [S3].
- Improves SSIM and LPIPS metrics compared to baseline [S3].

**Scaling:**
- Reduces training iterations required (e.g., 50k vs 200k) by stabilizing optimization [S1].

**Strengths and Limitations:**
- **Strengths:** Stabilizes camera alignment, restricts the spectrum of the learned 3D scene, and improves robustness in joint optimization [S2, unofficial][S3].
- **Limitations:** Handcrafted schedule may not fully align frequency relationships compared to adaptive methods [S3].

**When to Use:**
- Use when joint optimization of camera poses and scene geometry is unstable [S1].

**When Not to Use:**
- When using adaptive frequency regularization methods that automatically align frequencies [S3].

## Background
**Origin:**
- Proposed in "Improving Robustness for Joint Optimization of Camera Pose and Decomposed Low-Rank Tensorial Radiance Fields" [S1][S2, unofficial] and "Few-shot NeRF by Adaptive Rendering Loss Regularization" [S3].
- Also discussed in "Trick-GS: A Balanced Bag of Tricks for Efficient Gaussian Splatting" [S4].

**History and Development:**
- Inspired by spectral analysis of optimization landscapes [S2, unofficial].
- Developed to address the weakness of gradients in high-frequency components during joint optimization [S2, unofficial].
- Evolved from simple Gaussian blurring to adaptive and randomly scaled kernel strategies [S1][S3].

**Usage:**
- Used in NeRF and Gaussian Splatting training pipelines for robust pose refinement [S1][S4].

## Sources
[S1] Improving Robustness for Joint Optimization of Camera Pose and Decomposed Low-Rank Tensorial Radiance Fields, https://doi.org/10.1609/aaai.v38i2.27859, fetched 2026-10-26
[S2] Improving Robustness for Joint Optimization of Camera Poses and Decomposed Low-Rank Tensorial Radiance Fields, https://doi.org/10.48550/arxiv.2402.13252, fetched 2026-10-26 (unofficial)
[S3] Few-shot NeRF by Adaptive Rendering Loss Regularization, https://core.ac.uk/download/708671746.pdf, fetched 2026-10-30
[S4] Trick-GS: A Balanced Bag of Tricks for Efficient Gaussian Splatting, https://doi.org/10.1109/icassp49660.2025.10889395, fetched 2026-10-30
[S5] Global Transport for Fluid Reconstruction with Learned Self-Supervision, https://doi.org/10.1109/cvpr46437.2021.00168, fetched 2026-10-30
