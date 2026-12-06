# Dynamic Sampling Step Adjustment

Also called: Adaptive Step Doubling, Adaptive step volume rendering, Empty Space Step Doubling, Ray-casting with variable step size, Volume rendering with configurable sampling distance

## Overview
Dynamic Sampling Step Adjustment is a volume rendering technique where the distance between sampled points along projection rays is explicitly controlled to balance image quality, resolution, and rendering performance [S1]. It sets itself apart from fixed-step ray marching by dynamically trading off rendering time for profile smoothness and Full Width at Half Maximum (FWHM) resolution [S1], and from purely opacity-driven methods by allowing explicit configuration of the sampling distance parameter to optimize clinical or visual fidelity [S1].

## How it works
**Inputs and Outputs:**
*   **Input:** Ray origin $\mathbf{o}$, normalized direction $\mathbf{d}$, scalar field (volume texture or SDF), sampling distance parameter $\Delta t_{base}$, maximum distance $t_{max}$, and termination thresholds [S1][G].
*   **Output:** Composed color and opacity for the pixel [G].

**Data Structures:**
*   **Ray State:** Current distance $t$, accumulated opacity $\alpha_{acc}$ [G].
*   **Sampling State:** Current step size $\Delta t$, mip-map offset $mipOffset$ (if using multi-resolution textures) [S2, unofficial].

**Parameters:**
*   **Sampling Distance ($\Delta t$):** The base step size for ray marching [S1]. Tested values include 0.010, 0.025, 0.050, 0.100, 0.170, 0.195, and 1.0 mm [S1]. A default of 1.0 mm is used for coarse visualization, while 0.025 mm is selected as optimal for high-resolution clinical data [S1].
*   **Interpolation:** The choice of interpolation (e.g., Hamming with BF(z)=2) interacts with sampling distance; changing voxel count (via $\Delta t$) has a greater impact on time than interpolation method [S1].

**Algorithm Steps:**
1.  **Initialize:** Set $t = 0$, $\alpha_{acc} = 0$, and $\Delta t = \Delta t_{base}$ [G]. Initialize $mipOffset = 0$ [G].
2.  **Loop:** While $t < t_{max}$ and $\alpha_{acc} < 1 - \epsilon$:
    a.  **Evaluate:** Sample the scalar field at $\mathbf{p} = \mathbf{o} + t\mathbf{d}$ using the current $mipOffset$ to obtain density $D$ [S2, unofficial].
    b.  **Check Empty Space:** If $D$ is empty (below threshold) for multiple consecutive samples: double the step size $\Delta t \leftarrow 2 \cdot \Delta t$ and increase $mipOffset \leftarrow mipOffset + 1$ [S2, unofficial].
    c.  **Check Non-Empty:** If $D$ is non-empty: step back one step $t \leftarrow t - \Delta t$, and restore step size $\Delta t \leftarrow \Delta t_{base}$ and $mipOffset \leftarrow 0$ to original values [S2, unofficial].
    d.  **Advance:** $t \leftarrow t + \Delta t$ [G].
    e.  **Composite:** Update $\alpha_{acc}$ using the sampled density and opacity transfer function [S1].
3.  **Terminate:** Return the accumulated color and opacity [G].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import math

def dynamic_sampling_step_adjustment(ray_origin, ray_direction, volume_texture, 
                                     max_dist, epsilon, base_step=1.0, 
                                     empty_threshold=0.0):
    """
    Implements dynamic sampling step adjustment with empty space doubling.
    volume_texture.sample(p, mip_offset) returns density value.
    """
    t = 0.0
    alpha_acc = 0.0
    step = base_step
    mip_offset = 0
    consecutive_empty = 0
    
    # Bounds to prevent infinite loops or excessive skipping [G]
    min_step = 1e-6
    max_step = 10.0
    # Threshold for consecutive empty samples to trigger doubling [G]
    consecutive_threshold = 2 
    
    while t < max_dist:
        # Evaluate scene
        p = ray_origin + ray_direction * t
        density = volume_texture.sample(p, mip_offset)
        
        # Check for empty space
        if density < empty_threshold:
            consecutive_empty += 1
            if consecutive_empty >= consecutive_threshold:
                step = min(step * 2, max_step)
                mip_offset += 1
        else:
            consecutive_empty = 0
            # Step back one step as per evidence
            t -= step
            step = base_step
            mip_offset = 0
            
        # Advance ray
        t += step
        
        # Composite sample using standard volume rendering equation [G]
        alpha = 1.0 - math.exp(-density * step)
        alpha_acc += alpha * (1.0 - alpha_acc)
        
        # Early termination check
        if alpha_acc >= 1.0 - epsilon:
            break
            
    return alpha_acc
```

**Edge Cases and Pitfalls:**
*   **Artifacts:** This optimization provides small performance gains and may cause artifacts in some cases, particularly if the step doubling skips over thin structures [S2, unofficial].
*   **Consecutive Empty Samples:** The definition of "multiple consecutive samples" is not strictly defined in the sources; an implementation must choose a threshold (e.g., 2 or 3) to trigger doubling to avoid jittering [G].
*   **Precision:** Rapid step size changes require careful boundary handling to avoid missing features, as the rollback logic must accurately revert the ray position [S2, unofficial].

## Subtopics

### [Gradient-driven Sampling](5281-gradient-driven-sampling.md)
Gradient-driven sampling is a dynamic step size adjustment technique in volume rendering that refines the sampling interval along a ray based on the magnitude of the scalar field gradient $|\nabla s|$. It solves the problem of balancing rendering efficiency with geometric accuracy by taking smaller steps in high-gradient regions (indicating sharp feature transitions or surfaces) and larger steps in low-gradient regions (smooth interiors). It sets itself apart from uniform sampling by adapting to local feature sharpness, and from purely opacity-driven methods by directly utilizing spatial derivatives of the scalar field to detect boundaries, achieving efficiency gains of 2-3x over uniform sampling without aliasing artifacts in boundary-heavy volumes.

### [Dynamic Texture Slice Resampling](6101-dynamic-texture-slice-resampling.md)
Dynamic Texture Slice Resampling is a texturing and sampling technique that adjusts sampling frequency to yield approximately constant image-space pattern density, compensating for highly anisotropic stretching of integral surface parameterization. It solves the problem of visual artifacts (gaps, obscured flow) caused by strong surface distortion where natural parameterization stretches the surface by factors of 1000 or greater. Unlike [Gradient-driven Sampling](5281-gradient-driven-sampling.md) which adapts step size based on data gradients, or [Dynamic Adaptive Sampling Ray-Casting](7687-dynamic-adaptive-sampling-ray-casting.md) which adapts to volume density, this method adapts texture frequency to maintain visual consistency of surface features (like stripes) regardless of geometric distortion. It is also applied in hardware-accelerated DVR to maintain constant step sizes according to viewing directions and avoid striping artifacts.

### [Dynamic Adaptive Sampling Ray-Casting](7687-dynamic-adaptive-sampling-ray-casting.md)
Dynamic Adaptive Sampling Ray-Casting (DAS) is a volume rendering method that accelerates 3D reconstruction by dynamically adjusting sampling intervals based on local voxel gradients and employing a specialized light-blocking composition operator. It addresses the slow rendering speed and low sampling efficiency of standard ray-casting in medical image processing by reducing redundant samples in homogeneous regions while maintaining high precision near isosurfaces [G]. Unlike sibling methods that may ignore voxel correlation or use fixed intervals, DAS explicitly links sampling density to the full increment of voxel value differences and gradient magnitude.

### Geometry Sampling Adjustment
Geometry Sampling Adjustment is a method to adjust the maximum number of geometry samples per streamline based on a geometry sampling factor [S3, unofficial]. It sets `m_maxGeometrySamples` to `m_maxSamples / m_geometrySampling + 1`, where `m_maxSamples` is the base maximum number of samples per streamline and `m_geometrySampling` is a factor used to reduce the number of geometry samples [S3, unofficial].

## Operating characteristics
*   **Performance:** Decreasing sampling distance (increasing voxel count) significantly increases rendering time but improves resolution (narrower profiles, lower FWHM) [S1]. For clinical data, rendering time dropped from 3.4 s (with 1.0 mm sampling) to 3.05 s (with 0.025 mm sampling and optimized interpolation) [S1].
*   **Quality:** Smaller sampling distances yield narrower profiles, confirming improved image resolution [S1]. Interpolation method choice has less impact on time than sampling distance/voxel count [S1].
*   **Limitations:** The empty-space doubling strategy may introduce artifacts and offers only modest performance gains [S2, unofficial].
*   **When to use:** Use when optimizing for specific resolution metrics (FWHM) in clinical or scientific visualization [S1].

## Background
Dynamic Sampling Step Adjustment originated in the context of optimizing volume rendering for medical imaging, specifically Digital Breast Tomosynthesis (DBT) [S1]. The technique was developed to address the computational cost of high-resolution volume rendering by allowing explicit control over the sampling distance, enabling a trade-off between rendering time and image quality metrics such as smoothness, Contrast-to-Noise Ratio (CNR), and FWHM [S1].

## Sources
[S1] Optimization of Breast Tomosynthesis Visualization through 3D Volume Rendering, https://doi.org/10.3390/jimaging6070064, fetched 2026-10-26
[S2] 体积云效果的实现，游戏世界的云合雾集, https://leihuo.163.com/institution/news/20230719/38423_1099592.html, fetched 2026-10-30 (unofficial)
[S3] NightElfik/Vector-field-visualization-using-cuda NightElfik/Vector-field-visualization-using-cuda on GitHub, https://github.com/NightElfik/Vector-field-visualization-using-cuda, fetched 2026-10-29 (unofficial)
