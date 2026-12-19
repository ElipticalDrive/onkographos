# Strivec Fast Variant

Also called: Multi(0.6, 0.3) with TopK=2

## Overview
The Strivec Fast Variant is a computationally optimized configuration of the Sparse Tri-Vector Radiance Fields (Strivec) method [S1]. It addresses the trade-off between rendering quality and computational cost in low-rank tensor volume rendering by reducing the number of scales and Top-K candidates [S1]. It sets itself apart from the standard Strivec model by achieving inference speeds comparable to Vector-Matrix (VM) decomposition while maintaining competitive PSNR, effectively bridging the gap between the high quality of CP decomposition and the speed of VM [S1]. It builds on [Tensorial and Low-Rank Representations](11617-tensorial-and-low-rank-representations.md).

## How it works
The method builds on the Sparse Tri-Vector Radiance Fields representation [S1]. It modifies the hyperparameters of the base Strivec algorithm to reduce the number of tensor ranks and Top-K candidates per sample point along a ray, thereby reducing computation [S1].

**Inputs and Outputs:**
*   **Input:** Sparse set of tri-vectors (mode vectors) representing the radiance field, optimized via differentiable rendering [G].
*   **Output:** Rendered images (RGB) and gradients for optimization [G].

**Data Structures:**
*   **Tensor Factors:** The radiance field is represented by a set of global mode vectors [G]. The specific layout is defined by the Strivec base method [S1].
*   **Scales:** The method uses a multi-scale decomposition. The Fast Variant uses exactly 2 scales [S1].
*   **Top-K Candidates:** For each sample point along a ray, the method selects the top $K$ most relevant tensor components [G]. The Fast Variant uses $K=2$ [S1].

**Parameters:**
*   **Number of Scales:** 2 [S1].
*   **Scale Lengths:** 0.6 and 0.3 [S1].
*   **TopK:** 2 [S1].

**Steps:**
1.  **Initialization:** Initialize the tri-vector tensor factors. The base Strivec method initializes scales and ranks [S1].
2.  **Ray Sampling:** For each pixel, cast a ray through the volume and sample points along the ray [G].
3.  **Component Selection:** For each sample point, identify the relevant tensor components. Instead of evaluating all components or a larger Top-K set, select only the top 2 components based on their relevance (e.g., density contribution or spatial proximity) [S1].
4.  **Field Evaluation:** Compute the density and color at the sample point using the selected components and the corresponding scale factors (lengths 0.6 and 0.3) [S1].
5.  **Rendering:** Accumulate the color and opacity along the ray using volume rendering integration [G].
6.  **Optimization:** Update the tri-vector factors using gradient descent to minimize the difference between rendered and ground truth images [S1].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import math

def render_strivec_fast(ray_origin, ray_direction, scales, top_k=2, num_samples=128, near=0.2, far=6.0):
    """
    Renders a single ray using the Strivec Fast Variant.
    
    Args:
        ray_origin: List of 3 floats, origin of the ray.
        ray_direction: List of 3 floats, direction of the ray.
        scales: List of scale lengths, e.g., [0.6, 0.3].
        top_k: Integer, number of top components to select (default 2).
        num_samples: Integer, number of sample points along the ray [G].
        near: Float, near clipping plane [G].
        far: Float, far clipping plane [G].
        
    Returns:
        color: List of 3 floats, final pixel color.
        depth: Float, accumulated depth.
    """
    color = [0.0, 0.0, 0.0]
    T = 1.0
    depth_acc = 0.0
    delta = (far - near) / num_samples

    for i in range(num_samples):
        t = near + i * delta
        p = [ray_origin[j] + t * ray_direction[j] for j in range(3)]

        component_scores = []
        for scale in scales:
            # Interpolate tri-vectors for this scale at point p. Exact formula defined in base Strivec method [S1].
            score = interpolate_strivec(p, scale)
            component_scores.append((score, scale))

        component_scores.sort(key=lambda x: x[0], reverse=True)
        selected_scales = [s for _, s in component_scores[:top_k]]

        sigma = 0.0
        c = [0.0, 0.0, 0.0]
        for scale in selected_scales:
            # Interpolate tri-vectors for this scale at point p. Exact formula defined in base Strivec method [S1].
            sigma_s, c_s = interpolate_strivec(p, scale)
            sigma += sigma_s
            for j in range(3):
                c[j] += c_s[j] * sigma_s

        alpha = 1.0 - math.exp(-sigma * delta)
        weight = T * alpha
        for j in range(3):
            color[j] += weight * c[j]
        depth_acc += weight * t
        T *= (1.0 - alpha)

        if T < 1e-4:
            break

    return color, depth_acc

def interpolate_strivec(point, scale):
    """Interpolate tri-vectors for this scale at point. Exact formula defined in base Strivec method [S1]."""
    # Placeholder for base method interpolation
    return 0.0, [0.0, 0.0, 0.0]
```

**Edge Cases:**
*   **Precision:** Using fewer scales and Top-K candidates may lead to loss of fine detail if the scales (0.6, 0.3) are not sufficient to capture the scene's frequency content [S1].
*   **Boundaries:** Not given in the sources.

## Subtopics

### [Multi-scale Tri-Vector Radiance Fields](11868-multi-scale-tri-vector-radiance-fields.md)
Multi-scale Tri-Vector Radiance Fields is a low-rank volume representation that uses a multi-scale tensor decomposition to improve rendering smoothness and quality over single-scale models. It differs from its parent method by combining multiple tensor resolutions to capture coarse structures and fine details, outperforming single-scale counterparts with fewer parameters.

## Operating characteristics
*   **Time Complexity:** Reduced compared to standard Strivec due to fewer scales (2 vs 3) and fewer Top-K candidates (2 vs 4) [S1].
*   **Memory Complexity:** Reduced number of parameters compared to standard Strivec, but higher than TensoRF-VM [S1].
*   **Measured Performance:** On the NeRF Synthetic dataset [S1]:
    *   Train Time: 959s [S1].
    *   Inference Time: 1.67s/it [S1].
    *   Parameters: 6.20M [S1].
    *   PSNR: 33.09 [S1].
*   **Comparison:** It is faster than TensoRF-CP (1914s train, 2.01s/it inference) and close to TensoRF-VM (915s train, 1.60s/it inference) in speed, while maintaining competitive quality (PSNR 33.09 vs 33.14 for VM) [S1].
*   **Strengths:** Good balance between speed and quality. Compact model capacity [S1].
*   **Limitations:** May not capture very fine details as well as the full Strivec model with 3 scales and TopK=4 [S1].

## Background
The Strivec Fast Variant is a variant of the Strivec method (Sparse Tri-Vector Radiance Fields) [S1]. Strivec was introduced to improve quality, training time, and compactness of radiance field representations [S1]. The Fast Variant was proposed to address the computational cost of the full Strivec model by reducing the number of scales and Top-K candidates [S1]. It is evaluated on the NeRF Synthetic dataset [S1].

## Sources
[S1] Strivec: Sparse Tri-Vector Radiance Fields, https://doi.org/10.1109/iccv51070.2023.01611, fetched 2026-10-26
