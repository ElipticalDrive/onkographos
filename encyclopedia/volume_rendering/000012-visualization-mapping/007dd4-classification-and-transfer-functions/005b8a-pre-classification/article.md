# Pre-classification

Also called: Post-classification, Transfer Function Application, Pre-Classification vs Post-Classification, Pre-classified Rendering

## Overview
Pre-classification is a volume rendering strategy where the transfer function is applied to the discrete scalar values at the grid points (voxels) to produce optical properties (color and opacity) before these values are interpolated during ray casting [S2, S4, unofficial][S5, S7]. It solves the problem of defining how data values map to visual appearance by decoupling the classification step from the sampling step [S4, unofficial][S5]. Unlike post-classification, which interpolates raw data first and then classifies, pre-classification interpolates the resulting colors and opacities [S7]. This approach allows for pre-processing of the volume data, such as segmentation or diffuse lighting calculations, but is prone to blurring and inaccuracies when the transfer function is non-linear or when the image resolution exceeds the volume resolution [S1, unofficial][S2, unofficial][S4, unofficial][S5].

## How it works
**Inputs and Outputs:**
*   **Input:** A volume dataset $V$ defined on a mesh or grid where scalar values $s_i$ are defined at vertices $\mathbf{v}_i$ [S7]. A transfer function $T$ that maps data values to colors and opacities [S6, unofficial][S7].
*   **Output:** A rendered image where each pixel color is computed by integrating interpolated optical properties along view rays [S7].

**Data Structures:**
1.  **Volume Grid:** A mesh or grid with scalar values $s_i$ at vertices $\mathbf{v}_i$ [S7].
2.  **Pre-classified Volume:** A derived structure storing RGBA tuples $(R_i, G_i, B_i, \alpha_i)$ for each vertex/voxel [S2, unofficial][S7].
    *   $R_i, G_i, B_i$: Color components, typically floating-point $[0, 1]$ or unsigned char $[0, 255]$ [S6, unofficial].
    *   $\alpha_i$: Opacity component [S5].

**Steps:**
1.  **Pre-computation (Classification):** For every vertex/voxel $i$ in the volume grid with scalar value $s_i$, compute the optical properties using the transfer function $T$:
    $$
    (R_i, G_i, B_i, \alpha_i) = T(s_i)
    $$
    This computes the color and opacity at each grid point before any sampling occurs [S2, unofficial][S7].
2.  **Ray Casting (Interpolation):** For each pixel, cast a ray through the volume [G]. At each sample point $\mathbf{x}$ along the ray:
    *   Interpolate the RGBA values from the surrounding vertices of the pre-classified volume [S2, unofficial][S7].
    *   Let $\tilde{C}(\mathbf{x}) = (\tilde{R}, \tilde{G}, \tilde{B})$ be the interpolated color and $\tilde{\alpha}(\mathbf{x})$ be the interpolated opacity [G].
3.  **Accumulation:** Composite the interpolated samples along the ray using front-to-back alpha blending:
    $$
    C_{out} = C_{in} + \tilde{\alpha}(\mathbf{x}) (1 - \alpha_{in}) \tilde{C}(\mathbf{x}), \quad \alpha_{out} = \alpha_{in} + \tilde{\alpha}(\mathbf{x}) (1 - \alpha_{in})
    $$
    where $C_{in}$ and $\alpha_{in}$ are the accumulated color and opacity from previous samples [G].

**Pitfalls and Edge Cases:**
*   **Non-linearity Error:** Pre-classification is an approximation [S2, unofficial]. It yields the correct result only if the transfer function $T$ is constant or linear [S2, unofficial][S7]. For non-linear transfer functions, interpolation of the pre-classified values does not commute with the application of $T$, leading to inaccuracies [S2, unofficial][S7].
*   **Blurring:** Because high-frequency details in the transfer function are lost during the initial voxel-wise classification, pre-classified rendering typically produces blurry images, especially when magnified or when the image resolution is higher than the volume resolution [S4, unofficial][S5].
*   **Color Bleeding/Inaccuracy:** Independently interpolating the RGBA components can cause artifacts, such as color bleeding across object boundaries [S2, unofficial]. To mitigate this, "associated colors" (opacity-weighted colors) should be used [S2, unofficial]. Specifically, the emission color should be multiplied by the absorption factor prior to interpolation [S2, unofficial].
    *   Let $E_i$ be the emitted color and $\mu_i$ be the extinction coefficient (related to opacity) [G]. The associated color $C'_i$ is computed as $C'_i = E_i \cdot (1 - e^{-\mu_i \Delta s})$ [G].
*   **Transfer Function Aliasing:** If a ray passes between two voxels with densities $d_1$ and $d_2$ that map to zero color in the transfer function, but the intermediate density $d_{12}$ maps to a strong color, pre-classification will interpolate a zero color, missing the feature [S4, unofficial]. Post-classification would interpolate $d_{12}$ and correctly retrieve the strong color [S4, unofficial].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import math

def evaluate_tf(scalar: float) -> tuple:
    """User-defined transfer function mapping a scalar to RGBA."""
    return (scalar, scalar, scalar, scalar)

def preclassify_volume(volume: list, tf_func) -> list:
    """Applies the transfer function to every voxel in the volume."""
    D, H, W = len(volume), len(volume[0]), len(volume[0][0])
    pre_classified = [[[None for _ in range(W)] for _ in range(H)] for _ in range(D)]
    for i in range(D):
        for j in range(H):
            for k in range(W):
                r, g, b, alpha = tf_func(volume[i][j][k])
                pre_classified[i][j][k] = (r, g, b, alpha)
    return pre_classified

def trilinear_interpolate(vol: list, x: float, y: float, z: float) -> tuple:
    """Standard trilinear interpolation on a 3D grid."""
    D, H, W = len(vol), len(vol[0]), len(vol[0][0])
    ix, iy, iz = math.floor(x), math.floor(y), math.floor(z)
    fx, fy, fz = x - ix, y - iy, z - iz
    
    # Clamp indices to valid range
    ix = max(0, min(ix, D - 1))
    iy = max(0, min(iy, H - 1))
    iz = max(0, min(iz, W - 1))
    
    def lerp(a, b, t): return a + t * (b - a)
    
    def get_val(i, j, k):
        i = max(0, min(i, D - 1))
        j = max(0, min(j, H - 1))
        k = max(0, min(k, W - 1))
        return vol[i][j][k]
        
    c000 = get_val(ix, iy, iz)
    c100 = get_val(ix+1, iy, iz)
    c010 = get_val(ix, iy+1, iz)
    c001 = get_val(ix, iy, iz+1)
    c110 = get_val(ix+1, iy+1, iz)
    c101 = get_val(ix+1, iy, iz+1)
    c011 = get_val(ix, iy+1, iz+1)
    c111 = get_val(ix+1, iy+1, iz+1)
    
    r = lerp(lerp(lerp(c000[0], c100[0], fx), lerp(c010[0], c110[0], fx), fy),
             lerp(lerp(c001[0], c101[0], fx), lerp(c011[0], c111[0], fx), fy), fz)
    g = lerp(lerp(lerp(c000[1], c100[1], fx), lerp(c010[1], c110[1], fx), fy),
             lerp(lerp(c001[1], c101[1], fx), lerp(c011[1], c111[1], fx), fy), fz)
    b = lerp(lerp(lerp(c000[2], c100[2], fx), lerp(c010[2], c110[2], fx), fy),
             lerp(lerp(c001[2], c101[2], fx), lerp(c011[2], c111[2], fx), fy), fz)
    a = lerp(lerp(lerp(c000[3], c100[3], fx), lerp(c010[3], c110[3], fx), fy),
             lerp(lerp(c001[3], c101[3], fx), lerp(c011[3], c111[3], fx), fy), fz)
    return (r, g, b, a)

def cast_ray(pre_classified_vol: list, ray_origin: tuple, ray_direction: tuple, 
             voxel_size: float, max_depth: int) -> tuple:
    """Interpolates pre-classified RGBA values along the ray and composites them."""
    # Normalize direction to ensure t represents distance
    dx, dy, dz = ray_direction
    length = math.sqrt(dx*dx + dy*dy + dz*dz)
    if length > 0:
        dx, dy, dz = dx/length, dy/length, dz/length
        
    accumulated_color = [0.0, 0.0, 0.0]
    accumulated_alpha = 0.0
    
    for step in range(max_depth):
        t = step * voxel_size
        x, y, z = ray_origin[0] + dx * t, ray_origin[1] + dy * t, ray_origin[2] + dz * t
        
        r, g, b, alpha = trilinear_interpolate(pre_classified_vol, x, y, z)
        
        weight = alpha * (1.0 - accumulated_alpha)
        accumulated_color[0] += weight * r
        accumulated_color[1] += weight * g
        accumulated_color[2] += weight * b
        accumulated_alpha += weight
        
        if accumulated_alpha >= 1.0:
            break
            
    return tuple(accumulated_color)
```

## Subtopics

### Pre-integrated Classification
An advanced technique that integrates the transfer function over the interval between samples, assuming linear variation of the scalar field [S5, S7]. See [Post-classification](14286-post-classification.md) (contextual sibling).

### Deep Learning Injection
In deep learning-based volume rendering, pre-classification can refer to injecting the opacity volume (result of applying a TF to the intensity volume) directly into the CNN's input layer, combining volume and TF information spatially [S3]. This requires re-running the network if the TF changes [S3]. See [Neural Transfer Functions](8015-neural-transfer-functions.md).

## Operating characteristics
*   **Time Complexity:** Classification is $O(N)$ where $N$ is the number of voxels, performed once as a pre-processing step [G]. Ray casting interpolation is $O(M)$ where $M$ is the number of samples per ray [G].
*   **Memory Complexity:** Requires storing an additional 3D volume of RGBA values alongside the scalar volume [S2, unofficial][S7].
*   **Performance:** Changing the transfer function requires recomputing the entire pre-classified volume or re-executing the full network [S3].
*   **Strengths:**
    *   Allows pre-processing of optical properties (e.g., diffuse lighting, segmentation) [S1, unofficial][S7].
*   **Limitations:**
    *   Produces blurry images, especially at high resolutions or with magnification [S4, unofficial][S5].
    *   Inaccurate for non-linear transfer functions [S2, unofficial][S7].
    *   Prone to transfer function aliasing artifacts [S4, unofficial].
    *   Requires careful handling of color interpolation (associated colors) to avoid boundary artifacts [S2, unofficial].
*   **When to use:** When the transfer function is linear or constant, when pre-processing (like lighting) is desired, or when computational resources for dynamic classification during ray casting are limited [S1, unofficial][S2, unofficial][S7].
*   **When not to use:** When high fidelity is required, when the transfer function is highly non-linear, or when the image resolution significantly exceeds the volume resolution [S2, S4, unofficial][S7].

## Background
Pre-classification and post-classification were distinguished early in volume rendering literature as fundamental strategies for applying transfer functions [S2, S4, unofficial][S7]. The term "pre-classification" highlights the separation of the classification step from the sampling step [S7]. Wittenbrink et al. (1998) and Gasparakis (1999) identified the artifacts caused by independent RGBA interpolation and proposed associated colors to mitigate them [S2, unofficial]. Engel et al. (2001) further analyzed the inaccuracies due to non-linear transfer functions, leading to the development of pre-integrated volume rendering [S2, unofficial][S5, S7]. In deep learning architectures, pre-classification refers to injecting the opacity volume directly into the CNN's input layer, combining volume and TF information spatially [S3]. This requires re-running the network if the TF changes [S3].

## Sources
[S1] Volume Ray Casting Techniques, https://www.scribd.com/document/102700078/03-raycasting, fetched 2026-10-25 (unofficial)
[S2] Visualisation de données volumiques massives : application aux données sismiques, https://hal.univ-lorraine.fr/tel-01752737v1, fetched 2026-10-26 (unofficial)
[S3] Deep Volumetric Ambient Occlusion, https://arxiv.org/abs/2008.08345v2, fetched 2026-10-26
[S4] Overview of Volume Rendering - Stony Brook Computer Science, https://www3.cs.stonybrook.edu/~mueller/papers/volvisOverview.pdf, fetched 2026-10-27 (unofficial)
[S5] Volume Visualization: A Technical Overview with a Focus on ..., https://pmc.ncbi.nlm.nih.gov/articles/PMC3138940/, fetched 2026-10-27
[S6] PDF Direct Volume Rendering - KTH, https://www.kth.se/social/files/565e35dff27654457fb84363/08_VolumeRendering.pdf, fetched 2026-10-27 (unofficial)
[S7] High-Quality Pre-Integrated Volume Rendering Using ..., https://www3.cs.stonybrook.edu/~mueller/teaching/cse616/engel.pdf, fetched 2026-10-28
