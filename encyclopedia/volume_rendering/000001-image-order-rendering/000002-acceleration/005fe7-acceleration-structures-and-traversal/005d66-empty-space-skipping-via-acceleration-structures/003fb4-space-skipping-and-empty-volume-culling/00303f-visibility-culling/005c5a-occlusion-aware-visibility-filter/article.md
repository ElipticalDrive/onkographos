# Occlusion-Aware Visibility Filter

Also called: Weight-based Visibility Filter

## Overview
The Occlusion-Aware Visibility Filter replaces the standard view-frustum test in 3D Gaussian Splatting densification with a rendering-based signal that restricts influence to Gaussians that actually contribute to the final image [S1, unofficial]. Unlike sibling methods that use binary flags or pixel counts, this method uses the sum of blending weights to determine visibility, ensuring that densification statistics are not polluted by Gaussians occluded by front-facing geometry [S1, unofficial]. It serves as the foundation for the Average Contribution Criterion, providing a more accurate measure of a Gaussian's relevance than raw view counts [S1, unofficial].

## How it works
**Inputs and Outputs:**
*   **Input:** The set of 3D Gaussians $\{G_i\}$, camera view parameters, and the rendering output containing blending weights $w_{i,p}$ for each Gaussian $i$ and pixel $p$ [S1, unofficial].
*   **Output:** A visibility mask and accumulated statistics indicating which Gaussians are observed (actually rendered) versus occluded (frustum-visible but not rendered) [S1, unofficial].

**Data Structures:**
*   **Per-Gaussian Accumulators:** For each Gaussian $i$, maintain a scalar accumulator $C_i$ initialized to zero to store the total contribution (sum of blending weights) across the current view [S1, unofficial].
*   **Per-Gaussian Statistics:** Standard densification statistics (gradient magnitude, radius, count) are stored per Gaussian and only updated if the Gaussian passes the visibility filter [S1, unofficial].

**Numbered Steps:**
1.  **Render:** Perform the standard alpha-blending pass for the current view [G]. For each pixel $p$ and Gaussian $i$, compute the blending weight $w_{i,p} = \alpha_{i,p} T_{i,p}$, where $\alpha_{i,p}$ is the Gaussian's opacity and $T_{i,p}$ is the transmittance to that Gaussian [S1, unofficial].
2.  **Accumulate Contribution:** For each Gaussian $i$, sum its blending weights over all pixels $p$ in the image: $C_i = \sum_{p} w_{i,p}$ [S1, unofficial].
3.  **Determine Visibility:** Check if $C_i > 0$ [S1, unofficial]. If $C_i > 0$, the Gaussian is marked as visible (it contributed to the image) [S1, unofficial]. If $C_i = 0$, the Gaussian is marked as occluded (it was within the frustum but did not contribute, likely due to early termination of the ray march or occlusion by other Gaussians) [S1, unofficial].
4.  **Update Statistics:** If visible, accumulate the gradient $\frac{\partial L}{\partial \mu_i}$, update radius statistics, and increment the observation count for Gaussian $i$ [S1, unofficial]. If occluded, do not update any densification statistics for Gaussian $i$ for this view [S1, unofficial].
5.  **Densification Decision:** At the Adaptive Density Control (ADC) event, use the accumulated statistics from the visible Gaussians [S1, unofficial]. Replace the raw view-count normalizer with an average-contribution normalizer based on $C_i$ [S1, unofficial].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def occlusion_aware_visibility_filter(gaussians, camera, image_width, image_height):
    """
    Filters Gaussians based on actual rendering contribution rather than frustum inclusion.
    """
    # Initialize per-view accumulators
    for g in gaussians:
        g.C = 0.0
        g.grad_accum = [0.0, 0.0, 0.0]
        g.radius_accum = 0.0
        g.view_count = 0

    # Rasterization loop over all pixels
    for y in range(image_height):
        for x in range(image_width):
            p = (y, x)
            for g in gaussians:
                # Standard Gaussian rasterization step [G]
                alpha = g.compute_opacity_at_pixel(p, camera)
                transmittance = g.compute_transmittance_at_pixel(p, camera)
                
                # Blending weight formula from evidence
                w = alpha * transmittance
                
                # Accumulate total contribution
                g.C += w
                
                # Accumulate stats only if weight is non-zero
                if w > 0:
                    grad = g.compute_gradient_contribution_at_pixel(p)
                    g.grad_accum[0] += grad[0]
                    g.grad_accum[1] += grad[1]
                    g.grad_accum[2] += grad[2]
                    g.radius_accum += g.radius_metric_at_pixel(p)

    # Visibility check and stat update
    for g in gaussians:
        if g.C > 0:
            g.view_count += 1
            g.grad_accum_total = g.grad_accum
        else:
            # Discard stats for occluded Gaussians
            g.grad_accum = [0.0, 0.0, 0.0]
            g.radius_accum = 0.0
```

**Parameters:**
*   **Transmittance Threshold:** Rendering terminates early once transmittance $T_{i,p}$ falls below $10^{-4}$ [S1, unofficial].
*   **Contribution Threshold:** A Gaussian is considered visible if $C_i > 0$ [S1, unofficial].

**Edge Cases and Pitfalls:**
*   **Precision:** Very small contributions might be lost due to floating-point precision, but contributions below the transmittance threshold of $10^{-4}$ are effectively zero anyway [S1, unofficial].
*   **Degenerate Input:** If a Gaussian is completely outside the frustum, it is not rendered, so $C_i=0$, which correctly marks it as occluded [S1, unofficial].
*   **Performance:** Calculating the sum of blending weights requires iterating over all pixels or maintaining a running sum during rasterization, adding minimal overhead as the weights are already computed for compositing [S1, unofficial].

## Subtopics

### Average Contribution Criterion
A densification criterion that uses the total contribution $C_i$ as a normalizer instead of view count. It is chosen when precise gradient averaging is needed relative to actual image impact.

### Adaptive Density Control
The broader framework that uses the visibility filter's output to decide on splitting or cloning Gaussians.

## Operating characteristics
*   **Time Complexity:** $O(N \cdot P)$ where $N$ is the number of Gaussians and $P$ is the number of pixels, same as standard rendering [S1, unofficial]. The filter adds negligible overhead as it reuses existing blending weight calculations [S1, unofficial].
*   **Memory Complexity:** $O(N)$ for storing per-Gaussian contribution accumulators and statistics [S1, unofficial].
*   **Measured Performance:** On occlusion-heavy scenes (e.g., multi-room apartments), this method reduces the number of Gaussians by up to 63% while improving image quality metrics (up to 6% lower LPIPS) compared to occlusion-blind baselines [S1, unofficial].
*   **Strengths:** Prevents under-densification in occluded areas; reduces Gaussian count significantly; improves convergence on large-scale scenes [S1, unofficial].
*   **Limitations:** Requires access to blending weights during the visibility check; may be slightly more complex to implement than a simple frustum test [S1, unofficial].
*   **When to Use:** When rendering scenes with significant occlusion (e.g., indoor scenes, complex geometry) where standard frustum-based densification leads to excessive Gaussian proliferation or poor reconstruction in hidden areas [S1, unofficial].

## Background
The Occlusion-Aware Visibility Filter was introduced in the paper "Counting Contributions, Not Views: Occlusion-Aware Densification for 3D Gaussian Splatting" [S1, unofficial]. It addresses a limitation in standard 3D Gaussian Splatting where densification statistics are based on view-frustum inclusion, leading to under-densification in occluded regions [S1, unofficial]. The method is part of a framework that also includes the Average Contribution Criterion, designed to improve densification decisions by relating them more closely to the gradient signal [S1, unofficial]. It builds on earlier work like OC2DGS and PixelGS, which used binary flags or pixel counts, but distinguishes itself by using the sum of blending weights [S1, unofficial].

## Sources
[S1] Counting Contributions, Not Views: Occlusion-Aware Densification for 3D Gaussian Splatting, https://arxiv.org/abs/2610.27108, fetched 2026-10-26 (unofficial)
