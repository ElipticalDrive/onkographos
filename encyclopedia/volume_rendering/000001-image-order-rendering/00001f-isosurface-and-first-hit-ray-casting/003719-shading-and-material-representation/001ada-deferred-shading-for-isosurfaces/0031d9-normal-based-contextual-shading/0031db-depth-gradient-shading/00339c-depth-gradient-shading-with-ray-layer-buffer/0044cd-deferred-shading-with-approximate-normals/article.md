# Deferred Shading with Approximate Normals

Also called: Accumulated Gradient Shading, Deferred Shading with Layer Separation Heuristic

## Overview
This method calculates view-dependent lighting in layered volume rendering by storing a normal vector per fragment and performing shading in a deferred step before compositing, rather than multiplying shading coefficients with fragment color before warping [S1]. It solves the problem of noisy shading in regions with low volume gradient magnitudes by approximating the surface orientation for a ray segment using a weighted accumulation of gradients, specifically designed to handle noise in CT or MRT datasets [S1]. It differs from its parent [Depth-Gradient Shading with Ray-Layer Buffer](7010-depth-gradient-shading-with-ray-layer-buffer.md) by explicitly computing volume gradients during ray traversal and using opacity-weighted accumulation to select a single normal per segment, whereas the parent relies on depth coherency analysis [S1].

## How it works
**Inputs and Outputs:**
*   **Input:** Volume dataset, transfer function, camera parameters, and ray-layer buffer configuration [G].
*   **Output:** Final composited image with view-dependent lighting [S1].

**Data Structures:**
*   **Ray-Layer Buffer:** Stores per-fragment data for each layer, including a 3D normal vector for the accumulated gradient, accumulated color, and accumulated opacity [S1, G].

**Numbered Steps:**

1.  **Ray Traversal and Gradient Computation:** During ray traversal, compute the volume gradient at each sampling step [S1].
2.  **Normal Selection Strategy:** Select one representative normal for the entire ray segment using one of four strategies: (1) longest gradient, (2) gradient at opacity maximum, (3) accumulate gradients weighted by visual impact, or (4) modified accumulation raising the remaining opacity to the third power [S1].
3.  **Accumulation Formula:** For the recommended strategy (Method 4), the accumulated gradient $G_{acc}$ for a segment is computed as:
    $$ G_{acc} = \sum_{i} \left( \text{remaining\_opacity}_i^3 \cdot \alpha_i \cdot \frac{\nabla V_i}{\|\nabla V_i\|} \right) $$
    Where $\alpha_i$ is the opacity contribution of sample $i$, $\text{remaining\_opacity}_i$ is $1 - \sum_{j < i} \alpha_j$, and $\nabla V_i$ is the volume gradient at sample $i$ [S1]. The cubic power of remaining opacity ensures the gradient impact falls off quickly along the segment, weighting closer samples more strongly [S1].
4.  **Normalization:** Normalize the accumulated gradient to obtain the fragment normal:
    $$ N_{frag} = \frac{G_{acc}}{\|G_{acc}\|} $$
    If $\|G_{acc}\|$ is near zero, assign a default normal [G].
5.  **Deferred Shading:** After the layering pass, perform a deferred shading step using the stored normals before compositing the final image [S1].
6.  **Compositing:** Composite the shaded colors into the final image [S1].

**Pseudocode:**

> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def compute_accumulated_gradient(samples):
    accumulated_grad = vec3(0.0, 0.0, 0.0)
    current_accumulated_opacity = 0.0
    for sample in samples:
        grad = sample['gradient']
        alpha = sample['alpha']
        grad_norm = length(grad)
        if grad_norm < 1e-6:
            continue
        normalized_grad = grad / grad_norm
        remaining_opacity = 1.0 - current_accumulated_opacity
        weight = alpha * (remaining_opacity ** 3)
        accumulated_grad += weight * normalized_grad
        current_accumulated_opacity += alpha
    return accumulated_grad

def deferred_shading_with_approximate_normals(rays):
    for ray in rays:
        for segment in ray.segments:
            acc_grad = compute_accumulated_gradient(segment.samples)
            norm_len = length(acc_grad)
            if norm_len > 1e-6:
                segment.normal = acc_grad / norm_len
            else:
                segment.normal = vec3(0.0, 0.0, 1.0)
```

**Parameters:**
*   **Opacity Power:** The exponent for remaining opacity is 3 [S1].
*   **Gradient Smoothing:** Not given in the sources.

**Edge Cases and Pitfalls:**
*   **Noisy Data:** CT or MRT datasets often have noisy measured data leading to noisy gradients, and choosing the wrong gradient causes strong visual differences compared to per-sample shaded raycasting [S1].
*   **Degenerate Gradients:** If the accumulated gradient magnitude is near zero, normalization fails and a default normal is used [G].
*   **Layering Heuristic Sensitivity:** An overly sensitive layering heuristic wastes layers on features close to the camera while underrepresenting distant features, affecting normal accuracy [S1].

## Subtopics

### [Deferred Point Lighting via Depth/Normal Reconstruction](22428-deferred-point-lighting-via-depth-normal-reconstruction.md)
A lighting technique that reconstructs world-space position and normal from screen-space depth and normal textures (G-buffers) to calculate per-pixel point lighting attenuation and diffuse shading. It differs from its parent [Deferred Shading with Approximate Normals](11342-deferred-shading-with-approximate-normals.md) by explicitly performing the geometric reconstruction of the world-space position from depth to compute accurate distance-based attenuation for point lights, rather than relying solely on pre-computed shading coefficients.

## Operating characteristics
*   **Time Complexity:** Not given in the sources.
*   **Memory Complexity:** Not given in the sources.
*   **Measured Performance:** Evaluation on MANIX and VIX datasets showed that 'accumulated w. opacity^3' (method 4) outperforms 'longest gradient' (method 1), 'gradient at opacity max' (method 2), and 'accumulated gradient' (method 3) in terms of average absolute pixel error across rotation angles [S1].
*   **Strengths:** Handles noisy data better than selecting a single gradient sample and provides view-dependent lighting in a layered rendering context [S1].
*   **Limitations:** Provides an approximate normal that may not match per-sample shaded raycasting exactly, and is sensitive to the layering heuristic [S1].
*   **When to Use:** When view-dependent lighting is desired in layered volume rendering, especially for noisy CT/MRT data [S1].
*   **When Not to Use:** When exact per-sample shading is required or memory is extremely constrained [G].

## Background
Originated in the paper "Multi-Frame Rate Volume Rendering" by S. Hauswiesner, D. Kalkofen, and D. Schmalstieg, published in the Eurographics Symposium on Visualization (EGPGV) 2010 [S1]. The method was developed to address the limitations of multiplying shading coefficients with fragment color before warping, which does not correctly handle view-dependent lighting in layered rendering [S1].

## Sources
[S1] Multi-Frame Rate Volume Rendering, https://doi.org/10.2312/egpgv.egpgv10.019-026, fetched 2026-10-29
