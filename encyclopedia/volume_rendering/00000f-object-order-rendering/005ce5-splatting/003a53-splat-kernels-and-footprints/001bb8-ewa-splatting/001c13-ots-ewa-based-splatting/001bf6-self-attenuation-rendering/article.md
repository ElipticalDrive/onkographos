# Self-Attenuation Rendering

Also called: EWA-Based Splatting with Self-Attenuation, Exact Self-Attenuation, OTS+SAtn, Self-Attenuation in 3DGS, Self-Attenuation Volumetric Splatting

## Overview
Self-Attenuation Rendering is a splatting technique that accurately accounts for the exponential extinction of a Gaussian's own light along the viewing ray, rather than ignoring it or using a first-order Taylor approximation [S1]. It solves the problem of visual inaccuracies and training instability caused by the standard approximation $1-g(\mathbf{p})$ for attenuation, which fails when the extinction coefficient $g(\mathbf{p})$ exceeds 1 [S1]. Unlike [3D Gaussian Splatting (3DGS) Approximation](1397-3d-gaussian-splatting-3dgs-approximation.md), which relies on this linear approximation, Self-Attenuation Rendering uses the exact exponential form $1-e^{-f(\mathbf{p})}$, remaining valid for any non-negative extinction without requiring clamping [S1].

## How it works
### Inputs and Outputs
**Inputs:**
*   A set of $N$ Gaussians, each with color $c_i(\mathcal{R})$ and an extinction parameter [S1].
*   A background color $c_b$ [S1].
*   A pixel coordinate $\mathbf{p}$ [S1].
*   The 2D Gaussian extinction function $f_i(\mathbf{p})$ for each Gaussian $i$ at pixel $\mathbf{p}$, computed from the 3D Gaussian parameters and the viewing ray [S1].

**Outputs:**
*   The final pixel intensity $I(\mathbf{p})$ [S1].

### Data Structures
The method relies on the extinction coefficient $f_i(\mathbf{p})$ [S1].
*   **Gaussian List:** A list of Gaussians sorted by depth (view-space $z$) for the current pixel or tile [S1].
*   **Extinction Coefficient:** $f_i(\mathbf{p}) \in [0, \infty)$, computed from the 2D Gaussian projection [S1].

### Formulas
For a single Gaussian $i$ intersecting a viewing ray, the intensity is derived by integrating the 3D Gaussian extinction along the ray, resulting in a closed-form solution using the 2D Gaussian extinction $f_i(\mathbf{p})$ [S1]:

$$
I(\mathbf{p}) = c_i(\mathcal{R}) \left( 1 - e^{-f_i(\mathbf{p})} \right)
$$

For multiple non-overlapping Gaussians sorted by depth (index $i=0$ to $N-1$), the intensity is:

$$
I(\mathbf{p}) = \sum_{i=0}^{N-1} c_i(\mathcal{R}) \left(1 - e^{-f_i(\mathbf{p})}\right) \prod_{j=0}^{i-1} \left(e^{-f_j(\mathbf{p})}\right) + c_b \prod_{i=0}^{N-1} \left(e^{-f_i(\mathbf{p})}\right)
$$

Where:
*   $I(\mathbf{p})$ is the pixel intensity [S1].
*   $c_i(\mathcal{R})$ is the color of Gaussian $i$ [S1].
*   $f_i(\mathbf{p})$ is the 2D Gaussian extinction of Gaussian $i$ at pixel $\mathbf{p}$ [S1].
*   $c_b$ is the background color [S1].
*   The term $\prod_{j=0}^{i-1} (e^{-f_j(\mathbf{p})})$ represents the accumulated transmittance from all preceding (closer) Gaussians [S1].
*   The term $\prod_{i=0}^{N-1} (e^{-f_i(\mathbf{p})})$ represents the total transmittance through all Gaussians, applied to the background color [S1].

### Parameters
*   **Activation Function:** Because the self-attenuation model does not use the Taylor approximation for the attenuation factor, a ray integral of 1 would not result in an opacity value of 1 [S1]. Therefore, the sigmoid activation cannot be used, as Gaussians could not become fully opaque from all directions [S1]. Instead, the **softplus activation** with $\beta = 2$ is used to ensure proper opacity behavior [S1].
*   **Extinction Calculation:** $f_i(\mathbf{p})$ is computed based on the 2D Gaussian projection [S1].

### Pseudocode
The following pseudocode implements the forward pass for Self-Attenuation Rendering. It assumes Gaussians are sorted by depth (front-to-back) [S1].

> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import math
from typing import List, Tuple

def render_self_attenuation(gaussians: List[Tuple[float, float, float, float]], background_color: Tuple[float, float, float]) -> Tuple[float, float, float]:
    """
    Renders a pixel using Self-Attenuation Rendering.
    
    Args:
        gaussians: List of tuples (r, g, b, extinction), sorted by depth (front-to-back).
        background_color: Tuple (r, g, b)
        
    Returns:
        Tuple (r, g, b): Final pixel color
    """
    if not gaussians:
        return background_color
        
    accumulated_transmittance = 1.0
    final_color = [0.0, 0.0, 0.0]
    
    for r, g, b, extinction in gaussians:
        # Compute self-attenuation factor for this Gaussian: 1 - exp(-f_i(p))
        opacity = 1.0 - math.exp(-extinction)
        
        # Add contribution: color * opacity * accumulated_transmittance
        final_color[0] += r * opacity * accumulated_transmittance
        final_color[1] += g * opacity * accumulated_transmittance
        final_color[2] += b * opacity * accumulated_transmittance
        
        # Update accumulated transmittance: multiply by exp(-f_i(p))
        accumulated_transmittance *= math.exp(-extinction)
        
    # Add background color multiplied by total transmittance
    final_color[0] += background_color[0] * accumulated_transmittance
    final_color[1] += background_color[1] * accumulated_transmittance
    final_color[2] += background_color[2] * accumulated_transmittance
        
    return tuple(final_color)
```

### Backward Pass (Gradient Computation)
Standard 3DGS uses a back-to-front traversal for gradient computation, storing the index of the last Gaussian and remaining opacity [S1]. However, this approach causes artifacts when self-attenuation is used because the linear falloff of the Taylor approximation is replaced with a true exponential falloff [S1]. To fix this, the gradient must be computed using a **front-to-back traversal** in the backward pass [S1]. This is valid because volumetric rendering (and thus gradients) can be performed in either direction [S1].

### Edge Cases and Pitfalls
*   **Clamping:** The self-attenuation model removes the need for clamping $f_i(\mathbf{p})$ [S1]. Any $f_i(\mathbf{p}) \in [0, \infty)$ yields coefficients $\in [0,1)$, making it compatible with OTS [S1].
*   **Taylor Approximation Failure:** Using the first-order Taylor approximation $1-g(\mathbf{p})$ for attenuation fails if $g(\mathbf{p})$ exceeds 1, which occurs in OTS with unrestricted $\theta$ [S1]. Clamping $g(\mathbf{p})$ to $[0,1)$ causes sharp non-Gaussian falloffs and eliminates gradients essential for training [S1].
*   **Depth Sorting:** The method assumes non-overlapping Gaussians or proper depth sorting [S1].

## Subtopics

### Self-Attenuation Backward Pass
Computes gradients for self-attenuation based splatting [S1]. Standard 3DGS uses front-to-back forward blending and back-to-front backward gradient computation, storing the index of the last Gaussian and remaining opacity [S1]. To fix artifacts caused by the exponential falloff, compute the gradient in the backward pass using a front-to-back strategy, leveraging the fact that volumetric rendering (and thus gradients) can be performed in either direction [S1].

### Tensor Splatting with Self-Occlusion Attenuation
A variant for tensor fields where polygons (tensor splats) are composited front-to-back using opacity blending [S2]. The self-occlusion attenuation model is defined as $\alpha_o(\mathbf{T}_i) = e^{-2K\sqrt{T'_{zz}}}$, where $\mathbf{T}' = \mathbf{M}^T \mathbf{T}_i \mathbf{M}$ is the pose-transformed tensor, $T'_{zz}$ is the $zz$ coefficient of $\mathbf{T}'$, and $K = -\log(0.25)$ sets the 'half-life' [S2]. This provides depth-related attenuation to emphasize the size of the tensor in the depth direction [S2].

## Operating characteristics
*   **Accuracy:** Provides visually accurate self-attenuation, avoiding the artifacts of the Taylor approximation [S1].
*   **Complexity:** The forward pass complexity is linear in the number of Gaussians per pixel, similar to standard splatting, but involves exponential calculations which are more expensive than linear approximations [S1].
*   **Training Stability:** Eliminates the need for clamping and provides stable gradients, leading to better training results compared to methods using the Taylor approximation [S1].
*   **Performance:** The backward pass requires a front-to-back traversal, which may require significant code changes compared to the standard back-to-front approach [S1].
*   **Hardware:** The tensor splatting variant achieved 3Hz frame rate on a 2.6GHz Pentium 4 with a nVidia GeForce, rendering 5 central slices of a 94x128x32 DWI volume, totaling 1.8M texture pixels using 8x8 texture polygons [S2].

## Background
Self-Attenuation Rendering was introduced in the context of EWA-Based Splatting (OTS) to address the limitations of standard 3D Gaussian Splatting's attenuation model [S1]. It was developed to provide a principled way to handle exponential extinction in splatting, ensuring that Gaussians can become fully opaque and that gradients remain stable during training [S1]. The tensor splatting variant was introduced earlier for visualizing tensor fields, using a similar exponential decay model for self-occlusion [S2].

## Sources
[S1] Does 3D Gaussian Splatting Need Accurate Volumetric Rendering?, https://doi.org/10.1111/cgf.70032, fetched 2026-10-26
[S2] Tensor Splats: Visualising Tensor Fields by Texture Mapped Volume Rendering, https://doi.org/10.1007/978-3-540-39903-2_37, fetched 2026-10-26
