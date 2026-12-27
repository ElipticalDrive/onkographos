# Stochastic Laplacian Path Tracing

Also called: Frequency band masking, Spectral selectivity acceleration, Stochastic Laplacian Rendering, Stochastic-analytical estimators

## Overview
Stochastic Laplacian Path Tracing accelerates volume rendering by stochastically selecting which frequency bands (pyramid levels) of a Gabor asset to integrate for each path segment, trading increased variance or bias for substantially reduced traversal time [S1]. Unlike deterministic full integration which intersects all primitives, this method reduces the number of ray-primitive intersections per sample, making it particularly effective for high-frequency content where analytic rendering is expensive [S1]. It builds on [Stochastic Orientation-selective Path Tracing](22760-stochastic-orientation-selective-path-tracing.md) by adding spectral selection to angular selection [G].

## How it works
**Inputs and Outputs:**
*   **Input:** A Gabor Field asset decomposed into frequency bands (a low-pass Gaussian base and higher-frequency Gabor residuals); a ray segment defined by origin $\mathbf{o}$ and direction $\mathbf{d}$; a power law shape parameter $\alpha$ [S1].
*   **Output:** An unbiased (in tomographic contexts) or biased (in standard stochastic contexts) estimate of the volume integral contribution for the segment [S1].

**Data Structures:**
The asset is represented as a set of primitives partitioned into frequency bands [S1].
*   **Low-pass band:** Contains the Gaussian base component [S1].
*   **High-frequency bands:** Contain Gabor kernel residuals [S1].
*   **Selection Mask:** A boolean vector indicating which bands are active for the current sample [G].

**Parameters:**
*   $\alpha$: The shape parameter for the power law curve controlling the probability of selecting higher frequency bands. Typical value: $\alpha = 0.2$ [S1].

**Algorithm:**
1.  **Decomposition:** The volume asset is pre-computed into a hierarchy of frequency bands. The lowest level is a smooth Gaussian approximation; higher levels contain Gabor kernels capturing finer details [S1].
2.  **Stochastic Selection:** For each path segment, determine the subset of bands to intersect [S1].
    *   Always include the low-pass (Gaussian) band to ensure baseline stability [S1].
    *   Stochastically select one or more higher-frequency bands based on a power law distribution governed by $\alpha$ [S1].
3.  **Integration:** Perform ray-primitive intersection tests only against the selected subset of primitives. Accumulate the contribution from these primitives [S1].
4.  **Estimation:** Compute the final pixel value by averaging the contributions from all samples, accounting for the selection probabilities if an unbiased estimator is required, or accepting the bias if using the biased control-variate inspired technique [S1].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import random

def stochastic_laplacian_trace(ray_origin, ray_direction, asset_bands, alpha):
    """
    ray_origin: 3D vector
    ray_direction: 3D vector
    asset_bands: List of primitive sets, where bands[0] is low-pass Gaussian,
                 bands[1..n] are higher-frequency Gabor residuals.
    alpha: float, power law shape parameter (e.g., 0.2).
    """
    # Step 1: Always include the low-pass band (index 0)
    selected_indices = [0]
    
    # Step 2: Stochastically select higher frequency bands
    num_higher_bands = len(asset_bands) - 1
    if num_higher_bands > 0:
        # Calculate weights for power law distribution P(k) ~ k^(-alpha)
        weights = [k ** (-alpha) for k in range(1, num_higher_bands + 1)]
        total_weight = sum(weights)
        probs = [w / total_weight for w in weights]
        
        # Inverse transform sampling for discrete distribution
        r = random.random()
        cumulative = 0.0
        for i, p in enumerate(probs):
            cumulative += p
            if r <= cumulative:
                selected_indices.append(i + 1)
                break
            
    # Step 3: Intersect ray with selected primitives
    total_contribution = 0.0
    for idx in selected_indices:
        for primitive in asset_bands[idx]:
            contribution = integrate_primitive(primitive, ray_origin, ray_direction)
            total_contribution += contribution
            
    # Step 4: Return contribution
    # The control-variate technique shifts variance or bias to lower or higher frequencies as desired [S1].
    return total_contribution

def integrate_primitive(primitive, ray_origin, ray_direction):
    # Standard ray-marching or analytic kernel integration along the segment [G].
    # Computes the integral of the primitive's density/emission along the ray.
    return 0.0
```

**Edge Cases and Pitfalls:**
*   **Bias vs. Variance:** The method introduces bias if the selection probabilities are not correctly accounted for in the estimator. The amount of bias depends on the scene and the parameter $\alpha$ [S1].
*   **Parameter Selection:** A poor choice of $\alpha$ can lead to excessive bias at high frequencies or insufficient acceleration [S1].

## Subtopics

### Control Variate Power Law
A biased acceleration strategy for stochastic rendering that uses a power law curve shape parameter to control the trade-off between performance and variance/bias [S1]. The parameter $\alpha$ controls the curve shape of the power law; in the WDAS Cloud example, $\alpha = 0.2$ is used, which biases slightly at high frequencies [S1]. The amount of bias introduced depends largely on the scene and strategy selected, requiring careful selection of the power law parameter to manage the 'exactness or quality price' [S1].

## Operating characteristics
**Time and Memory Complexity:**
*   **Time:** Reduces per-sample cost by decreasing the number of ray-primitive intersections. The runtime scales with the number of selected bands. In the ablation study, removing scale regularization increased runtime from 24.1 ms to 37.7 ms, while removing importance sampling centers increased it to 38.0 ms, indicating that the full method (including stochastic acceleration) is significantly faster than variants without these optimizations [S1].
*   **Memory:** Storage costs assume 32-bit floating-point precision without compression. The decomposition into bands does not significantly increase memory overhead compared to storing the full asset, as the bands are derived from the same underlying representation [S1].

**Measured Performance:**
*   On an RTX 4090, the full Gabor Fields method renders at 24.1 ms with 48.86 dB PSNR [S1].
*   Removing Scale Regularization increases runtime to 37.7 ms with 48.78 dB PSNR [S1].
*   Removing Importance Sampling Centers increases runtime to 38.0 ms with 46.36 dB PSNR [S1].

**Strengths and Limitations:**
*   **Strengths:** Substantially faster traversal time; good compromise between rendering performance and variance when using control-variate inspired techniques [S1]. Supports seamless Level-of-Detail (LoD) rendering by masking out high-frequency kernels based on resolution [S1].
*   **Limitations:** Introduces bias or variance depending on the scenario; requires careful selection of the power law parameter $\alpha$ to manage the "exactness or quality price" [S1].

**When to Use:**
*   Use when rendering high-frequency volume data where analytic integration is too slow [S1].
*   Use when some bias is acceptable for significant performance gains [S1].
*   Use in tomographic rendering contexts where the method remains unbiased [S1].

**When Not to Use:**
*   Use when strict unbiasedness is required in non-tomographic contexts without proper estimator weighting [G].

## Background
**Origin:**
The method is presented in the paper "Gabor Fields: Orientation-Selective Level-of-Detail for Volume Rendering" by Fajardo et al. [S1]. It builds upon recent work on stochastic texture filtering and procedural noise using Monte Carlo sampling [S1].

**History and Development:**
The method was developed to address the performance bottlenecks of analytic rendering in Gaussian Primitive Volumes and Gabor Fields [S1]. It leverages the spectral properties of Gabor kernels to allow for stochastic sampling of frequency bands, similar to techniques used in stochastic texture filtering [S1].

**Applications:**
*   Volume rendering of complex scenes with high-frequency details (e.g., smoke, clouds, explosions) [S1].
*   Tomographic rendering where unbiasedness is critical [S1].
*   Level-of-Detail (LoD) rendering, where high-frequency bands can be masked out based on resolution [S1].

## Sources
[S1] Gabor Fields: Orientation-Selective Level-of-Detail for Volume Rendering, https://arxiv.org/abs/2602.05081, fetched 2026-10-27
