# Stochastic Gradient Estimation for Differentiable Rasterization

Also called: Per-Pixel Formulation, Per-Pixel Stochastic Gradient Estimation, Per-Pixel Stochastic Gradient Estimation for Differentiable Rasterization, SGE, Stochastic Gradient Estimation, Stochastic finite difference, transformed rasterizer

## Overview
This method transforms a non-differentiable rasterizer into a differentiable one by estimating gradients on a per-pixel basis rather than on the whole image, bounding the dimensionality of the optimization problem [S1]. It computes stochastic gradients for differentiable rasterization by summing per-pixel gradient estimates instead of a full-image error, reducing noise in high-dimensional parameter spaces [S1]. Unlike standard Stochastic Gradient Estimation which estimates gradients on the whole image (scaling poorly with dimensionality), this method estimates gradients on a per-pixel basis, bounding the dimensionality to the number of parameters contributing to a single pixel [S1]. Unlike backpropagation which requires a differentiable framework (Pytorch/Tensorflow), this method requires no external dependencies and works with existing non-differentiable rasterizers [S1].

## How it works
**Inputs:** Scene parameters $\boldsymbol{\theta}$ (e.g., vertex positions, texture values, Gaussian splat parameters), random sign vector $\boldsymbol{s}$, perturbation magnitude vector $\boldsymbol{\epsilon}$, number of averaging samples $N$ [S1].
**Outputs:** Gradient estimates $\frac{\partial f}{\partial \theta_i}$ for each parameter $\theta_i$ [S1].

**Data Structures:**
The rasterization pass $R$ is modified to output specific buffers depending on the geometry type:
1.  **Opaque Geometry:** RGB buffer and an ID buffer containing the index of the rasterized triangle for each pixel [S1].
2.  **Transparent Geometry:** RGB buffer and a deep ID buffer containing multiple triangle IDs per pixel, representing an ordered list of triangles seen by the pixel [S1].
3.  **Textures:** RGB buffer, ID buffer, and a UV buffer containing the UV coordinates used to fetch the texture in each pixel [S1].

**Steps:**
1.  **Loop for Averaging:** Repeat $N$ times with different random sign vectors $\mathbf{s}^{(n)}$:
    1.  **Perturb Parameters:** Generate a random sign vector $\boldsymbol{s}$ where each component $s_i \in \{-1, +1\}$ with probability $1/2$ [S1].
    2.  **Forward Pass (+):** Perturb the scene parameters $\boldsymbol{\theta}$ by adding $\boldsymbol{s} \odot \boldsymbol{\epsilon}$ to obtain $\boldsymbol{\theta}^+ = \boldsymbol{\theta} + \boldsymbol{s} \odot \boldsymbol{\epsilon}$ [S1]. Rasterize the scene using $\boldsymbol{\theta}^+$ to produce image $I^+$ and auxiliary buffers (ID/UV) [S1].
    3.  **Forward Pass (-):** Perturb the scene parameters $\boldsymbol{\theta}$ by subtracting $\boldsymbol{s} \odot \boldsymbol{\epsilon}$ to obtain $\boldsymbol{\theta}^- = \boldsymbol{\theta} - \boldsymbol{s} \odot \boldsymbol{\epsilon}$ [S1]. Rasterize the scene using $\boldsymbol{\theta}^-$ to produce image $I^-$ and auxiliary buffers (ID/UV) [S1].
    4.  **Compute Per-Pixel Gradients:** For each parameter $\theta_i$, identify the set of pixels $\mathcal{P}_i$ impacted by $\theta_i$ using the auxiliary buffers (e.g., ID buffer for triangles, UV buffer for textures) [S1]. Estimate the gradient for each parameter $\theta_i$ using the formula:
        $$ \frac{\partial f}{\partial \theta_i} = \sum_{(w,h) \in \mathcal{P}_i} \frac{f_{w,h}(\boldsymbol{\theta}^+) - f_{w,h}(\boldsymbol{\theta}^-)}{2 s_i \epsilon_i} $$
        where $f_{w,h}$ is the $l_2$ pixel error for pixel $(w,h)$, $\mathbf{s}$ is the random sign vector, $\boldsymbol{\epsilon}$ is the perturbation magnitude vector, and the sum is over pixels impacted by parameter $\theta_i$ [S1].
    5.  **Accumulate:** Add the estimated gradient to the accumulator for $\theta_i$ [S1].
2.  **Average:** Divide the accumulated gradient by $N$ to obtain the final stochastic gradient estimate for each parameter [S1].
3.  **Update Parameters:** Update parameters using the Adam optimizer in a compute shader launched over $d$ threads, using default $\beta_1=0.9, \beta_2=0.999$ and learning rate equal to perturbation amplitude $\epsilon_i$ [S1]. In the implementation, the division by the constants $2$, $\epsilon_i$, and $N$ in the denominators of Equation (9) is omitted [S1].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import random

def stochastic_gradient_estimation(scene_params, epsilon, N, target_image, rasterizer, param_to_pixels):
    """
    scene_params: list of parameter values
    epsilon: list of perturbation magnitudes per parameter
    N: number of averaging samples
    target_image: 2D array of target pixel colors
    rasterizer: function(theta) -> (image, id_buffer, uv_buffer)
    param_to_pixels: dict mapping parameter index i to list of (h, w) tuples impacted by theta_i
    """
    d = len(scene_params)
    H, W = len(target_image), len(target_image[0])
    grad_accum = [0.0] * d

    for n in range(N):
        # Generate random sign vector s
        s = [1.0 if random.random() > 0.5 else -1.0 for _ in range(d)]
        
        # Perturb parameters
        theta_plus = [scene_params[i] + s[i] * epsilon[i] for i in range(d)]
        theta_minus = [scene_params[i] - s[i] * epsilon[i] for i in range(d)]
        
        # Rasterize and compute per-pixel l2 errors
        img_plus, _, _ = rasterizer(theta_plus)
        img_minus, _, _ = rasterizer(theta_minus)
        
        # Precompute squared l2 errors per pixel
        err_plus = [[(img_plus[h][w] - target_image[h][w]) ** 2 for w in range(W)] for h in range(H)]
        err_minus = [[(img_minus[h][w] - target_image[h][w]) ** 2 for w in range(W)] for h in range(H)]
        
        # Accumulate gradients per parameter
        for i in range(d):
            sum_diff = 0.0
            for h, w in param_to_pixels[i]:
                sum_diff += err_plus[h][w] - err_minus[h][w]
            denom = 2.0 * s[i] * epsilon[i]
            if denom != 0.0:
                grad_accum[i] += sum_diff / denom
                
    # Average over N samples
    return [g / N for g in grad_accum]
```

**Parameters:**
*   $N$ (averaging samples): Number of stochastic gradient estimates averaged to reduce variance. Typical values in experiments are 8 or 32 [S1]. Another source mentions a typical value of 128 [S1].
*   $\epsilon_i$ (perturbation magnitude): The learning rate is set equal to $\epsilon_i$ in the Adam optimizer [S1].

**Edge Cases and Pitfalls:**
*   The estimator is stochastic and exhibits variance [S1]. The variance increases with the number of dimensions $d$ [S1]. This is traded for performance compared to finite differences [S1].
*   Full-image error formulation causes high noise in high-dimensional spaces, making optimization impractical for large scenes (e.g., 100K triangles) [S1].
*   Texture gradient estimation approximates the elliptical footprint by only updating the closest texel to the center, which is sufficient if resolution is high enough to avoid sub-pixel scale texels [S1].
*   For subdivision surfaces, the compute shader associates each tessellated triangle to its original triangle and loops over its neighbors in the control mesh using a subdivision data structure [S1].
*   For 3D Gaussian Splats, an additional resampling and splat subdivision compute shader is executed after each gradient descent step [S1].

## Subtopics

### Gradient Depth Limiting (Limited-BW)
Limits gradient computation to the $N$ nearest Gaussians per pixel. In experiments, $N=10$ was used [S2, unofficial]. Restricting gradient depth to a small constant (e.g., 10) severely degrades reconstruction quality, proving that full depth complexity is necessary for high-fidelity rendering [S2, unofficial]. On the Average-30K dataset, Full depth achieves PSNR 26.05, while Limited-BW (N=10) drops to 19.19 [S2, unofficial]. Limiting gradients to N=10 causes blurry boundaries and loss of detail (e.g., table edges and tree parts become indistinct), whereas unlimited depth complexity preserves sharp boundaries [S2, unofficial].

### Edge Gradient Extension for Opacity Masking
An extension of conventional edge gradients to handle intra-triangle visibility discontinuities introduced by stochastic opacity masking, which do not alter triangle IDs [S3]. It computes the rasterized edge-gradient expression for all horizontally and vertically adjacent pixel pairs in the stochastic intermediate image during color loss computation [S3]. Conventional edge gradients detect visibility boundaries by examining changes in triangle IDs between neighboring pixels, but this method generalizes edge gradients to implicit, opacity-induced boundaries that do not change triangle IDs [S3].

## Operating characteristics
**Time and Memory Complexity:**
The method executes faster within a rasterization engine but provides noisy gradients, making gradient descent less efficient compared to backpropagation-based methods like nvDiffRast [S1]. The total time per step includes Perturbation (P), Rasterization (R), Gradient computation (G), and Descent (D) [S1].

**Measured Performance:**
*   **Intel Arc 770:** Optimization of a control mesh of 2K triangles (50K triangles after subdivision) with 1024^2 PBR textures took 130 seconds [S1].
*   **NVIDIA 4090 (1K Triangles):** P=12μs, R=28μs, G=13μs, D=21μs, Sum=6.8ms (with N=128) [S1].
*   **NVIDIA 4090 (10K Triangles):** P=14μs, R=38μs, G=14μs, D=21μs, Sum=8.4ms (with N=128) [S1].
*   **NVIDIA 4090 (100K Triangles):** P=54μs, R=126μs, G=35μs, D=105μs, Sum=27ms (with N=128) [S1].
*   **Comparison with nvDiffRast (1024x1024, 1748 vertices, 1M+ params):** nvDiffRast takes 33ms/step with 8 samples; Ours takes 21ms/step with 8 samples [S1].
*   **Comparison with nvDiffRast (1024x1024, 1748 vertices, 791K params):** nvDiffRast takes 33ms/step with 8 samples; Ours takes 18ms/step with 32 samples [S1].

**Strengths and Limitations:**
*   **Strengths:** Simple to implement, no external dependencies (Pytorch/Tensorflow), works with existing non-differentiable rasterizers, scales to 1M+ parameters [S1]. Produces qualitatively similar results to nvDiffRast with the same amount of optimization time [S1].
*   **Limitations:** Noisy gradients require more iterations for convergence compared to deterministic backpropagation [S1]. Scope is limited to raster graphics with direct visibility only; it does not cover shadows or multiple-bounce illumination [S1].

**When to Use:**
Targeted at game developers and users with existing non-differentiable rasterization engines who cannot use existing differentiable rasterizers due to workflow or platform constraints [S1]. Used to optimize 3D assets including meshes, displacement mapping, Catmull-Clark subdivision surfaces, semi-transparent geometry, physically based materials, 3D volumetric data, and 3D Gaussian Splats [S1].

## Background
Origin: Thomas Deliot, Eric Heitz, and Laurent Belcour from Intel Corporation, France. Published in "Transforming a Non-Differentiable Rasterizer into a Differentiable One with Stochastic Gradient Estimation" (arXiv:2404.09758v2, 17 Apr 2024) [S1]. The method builds on the principle of Stochastic Gradient Estimation, which consists of randomly perturbing the 3D scene parameters such that their gradient can be stochastically estimated and descended [S1]. It addresses the scalability issues of full-image SGE by leveraging the bounded dimensionality of per-pixel contributions [S1].

## Sources
[S1] Transforming a Non-Differentiable Rasterizer into a Differentiable One with Stochastic Gradient Estimation, https://doi.org/10.1145/3651298, fetched 2026-10-26
[S2] GaussianSplatting論文のAblationについての解説・考察, https://qiita.com/kotauchisunsun/items/f1e89f28aa770b8d3b19, fetched 2026-10-29 (unofficial)
[S3] DiffSoup: Direct Differentiable Rasterization of Triangle Soup for Extreme Radiance Field Simplification, https://doi.org/10.48550/arXiv.2603.27151, fetched 2026-10-30
