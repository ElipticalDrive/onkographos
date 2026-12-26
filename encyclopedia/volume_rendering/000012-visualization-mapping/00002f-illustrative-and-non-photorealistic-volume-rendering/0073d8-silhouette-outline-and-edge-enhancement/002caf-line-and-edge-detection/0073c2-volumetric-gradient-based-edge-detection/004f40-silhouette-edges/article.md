# Silhouette Edges

Also called: Gradient-based silhouette detection, View-dependent edge rendering

## Overview
Silhouette edges are a volumetric gradient-based edge enhancement technique that renders features by detecting surface normals perpendicular to the view direction [S1, unofficial]. It solves feature ambiguity in point cloud volumes by outlining regions of interest with opaque black lines [S1, unofficial]. Unlike [LOG-based Silhouette Detection](6322-log-based-silhouette-detection.md) which relies on local operator responses, or [Contour Rendering](8471-contour-rendering.md) which extracts isosurfaces, this method operates directly on the gradient-view alignment during ray casting [S1, unofficial]. Unlike isosurface rendering, density values outside the emphasis range are still rendered without silhouette edges [S1, unofficial].

## How it works
**Inputs:**
*   Volume derived from point cloud data using kernel density estimation [S1, unofficial].
*   Gradient field [S1, unofficial].
*   Ray origin $\mathbf{o}$ and direction $\mathbf{d}$ (viewing ray) [G].
*   Emphasis range $[\rho_{\min}, \rho_{\max}]$ [S1, unofficial].
*   Silhouette threshold $\tau$ (dot product threshold) [S1, unofficial].
*   Alpha stop threshold $\alpha_{\text{stop}} = 0.96$ [S1, unofficial].

**Outputs:**
*   Final color buffer with silhouette edges rendered as fully opaque black [S1, unofficial].

**Data Structures:**
*   Standard volumetric ray casting buffer storing accumulated color $C$ and opacity $\alpha$ [G].

**Steps:**
1.  Initialize accumulated color $C = (0,0,0)$ and opacity $\alpha = 0$ [G].
2.  Cast ray from $\mathbf{o}$ in direction $\mathbf{d}$ through the volume [G].
3.  For each sample point $\mathbf{x}_i$ along the ray:
    a.  Calculate the dot product of the gradient vector and the viewing ray at each sample [S1, unofficial].
    b.  Check if the sample density $\rho_i$ falls within the emphasis range $[\rho_{\min}, \rho_{\max}]$ [S1, unofficial].
    c.  If the dot product is less than the predefined threshold and the sample is in the emphasis range, render the sample as fully opaque black [S1, unofficial].
    d.  Otherwise, perform standard front-to-back alpha blending using density-derived opacity $\alpha_i$ and color $C_i$:
        $$ \alpha_{\text{new}} = \alpha + (1 - \alpha) \alpha_i $$
        $$ C_{\text{new}} = C + (1 - \alpha) C_i \alpha_i $$
        $$ \alpha = \alpha_{\text{new}}, \quad C = C_{\text{new}} $$
    e.  If $\alpha \ge \alpha_{\text{stop}}$ (0.96), terminate ray casting for this pixel [S1, unofficial].
4.  Return $C$.

**Parameters:**
*   $\tau$: Predefined threshold for silhouette detection. Exact numerical value not given in the sources [S1, unofficial].
*   $\alpha_{\text{stop}}$: 0.96 [S1, unofficial].
*   $[\rho_{\min}, \rho_{\max}]$: User-defined range of emphasis [S1, unofficial].

**Edge Cases and Pitfalls:**
*   **Thick Edges:** Rendering all silhouette edges without density filtering results in very thick edge lines that obscure most of the volume because kernel density estimation produces no completely solid surfaces [S1, unofficial].
*   **Gradient Noise:** Kernel density estimation gradients can be noisy; smoothing may be required for stable $\tau$ application [G].

> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def render_silhouette_edges(density_field, gradient_field, ray_origin, ray_direction, rho_min, rho_max, threshold, alpha_stop=0.96, step=0.5, max_t=100.0):
    accumulated_color = (0.0, 0.0, 0.0)
    accumulated_alpha = 0.0
    t = 0.0
    # Step size and volume exit bounds not given in sources [G]
    while t < max_t:
        sample_pos = ray_origin + ray_direction * t
        rho = density_field(sample_pos)
        grad = gradient_field(sample_pos)
        dot_prod = dot(grad, ray_direction)
        if rho_min <= rho <= rho_max and dot_prod < threshold:
            sample_color = (0.0, 0.0, 0.0)
            sample_alpha = 1.0
        else:
            # Standard density-to-color and opacity mapping not specified in sources [G]
            sample_color = (rho, rho, rho)
            sample_alpha = rho
        new_alpha = accumulated_alpha + (1.0 - accumulated_alpha) * sample_alpha
        accumulated_color = accumulated_color + (1.0 - accumulated_alpha) * sample_color * sample_alpha
        accumulated_alpha = new_alpha
        if accumulated_alpha >= alpha_stop:
            break
        t += step
    return accumulated_color

def dot(a, b):
    return sum(x * y for x, y in zip(a, b))
```

## Subtopics

### Environment Map Silhouette Darkening
A hybrid method by Gooch et al. that illustrates silhouette edges by darkening vertices below a low dot product threshold, with width varying by curvature [S2]. It uses an environment map to illustrate silhouette edges [S2]. This approach combines object-space geometry access with image-space stylization [S2].

## Operating characteristics
*   **Time Complexity:** Linear with respect to the number of samples per ray, similar to standard volume rendering [G]. The additional dot product and threshold check are constant time per sample [G].
*   **Memory Complexity:** No additional memory overhead beyond standard volume rendering buffers [G].
*   **Strengths:** Effectively emphasizes features within point cloud volumes by outlining regions of similar density [S1, unofficial]. Unlike isosurface rendering, density values outside the emphasis range are still rendered without silhouette edges, preserving context [S1, unofficial].
*   **Limitations:** Without density filtering, edges become too thick and obscure the volume [S1, unofficial]. Relies on accurate gradient estimation from the point cloud [S1, unofficial].
*   **When to use:** When emphasizing specific density ranges in point cloud volumes is required, and context preservation is important [S1, unofficial].
*   **When not to use:** Not given in the sources.

## Background
Proposed for illustrative rendering of point cloud volumes, this method enhances feature visibility by detecting gradient-view alignment during ray casting [S1, unofficial]. It addresses the lack of solid surfaces in kernel density estimated volumes by using density-based filtering to control silhouette visibility [S1, unofficial].

## Sources
[S1] Illustrative Rendering of Particle Systems, https://doi.org/10.2312/pe.vmv.vmv13.177-185, fetched 2026-10-26 (unofficial)
[S2] State of the Art Non-Photorealistic Rendering (NPR) Techniques, https://doi.org/10.2312/localchapterevents/tpcg/tpcg06/089-098, fetched 2026-10-26
