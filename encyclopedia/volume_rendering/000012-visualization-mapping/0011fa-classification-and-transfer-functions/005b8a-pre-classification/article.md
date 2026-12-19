# Pre-classification

Also called: Post-classification, Transfer Function Application, Pre-Classification vs Post-Classification, Pre-classified Rendering

## Overview
Pre-classification is a volume rendering strategy where the transfer function is applied to the discrete scalar values at the grid points (voxels) to produce optical properties (color and opacity) *before* these values are interpolated during ray casting [S2, S4, unofficial][S5, S7]. It solves the problem of defining how data values map to visual appearance by decoupling the classification step from the sampling step [S4, unofficial][S5]. Unlike post-classification, which interpolates raw data first and then classifies, pre-classification interpolates the resulting colors and opacities [S7]. This approach is distinct because it allows for pre-processing of the volume data (e.g., for segmentation or lighting calculations) but is prone to blurring and inaccuracies when the transfer function is non-linear or when the image resolution exceeds the volume resolution [S2, S4, unofficial][S5].

## How it works
**Inputs and Outputs:**
*   **Input:** A volume dataset $V$ where each voxel $i$ at position $\mathbf{x}_i$ has a scalar value $s_i$ (density/intensity) [S7]. A transfer function $T$ that maps scalar values to optical properties [S6, unofficial].
*   **Output:** A rendered image where each pixel color is computed by integrating interpolated optical properties along view rays [S7].

**Data Structures:**
1.  **Volume Grid:** A 3D array of scalar values $s_i$.
2.  **Pre-classified Volume:** A derived 3D array of RGBA tuples $(R_i, G_i, B_i, \alpha_i)$ computed for each voxel $i$ [S2, unofficial][S7].
    *   $R_i, G_i, B_i$: Color components, typically floating-point $[0, 1]$ or unsigned char $[0, 255]$ [S6, unofficial].
    *   $\alpha_i$: Opacity component in $[0, 1]$ [S5].

**Steps:**
1.  **Pre-computation (Classification):** For every voxel $i$ in the volume grid with scalar value $s_i$, compute the optical properties using the transfer function $T$:
    $$
    (R_i, G_i, B_i, \alpha_i) = T(s_i)
    $$
    This creates a pre-classified volume where each voxel stores its final color and opacity [S2, S4, unofficial][S5, S7].

2.  **Ray Casting (Interpolation):** For each pixel, cast a ray through the volume. At each sample point $\mathbf{x}$ along the ray:
    *   Interpolate the RGBA values from the surrounding voxels of the *pre-classified volume* [S2, unofficial][S7].
    *   Let $\tilde{C}(\mathbf{x}) = (\tilde{R}, \tilde{G}, \tilde{B})$ be the interpolated color and $\tilde{\alpha}(\mathbf{x})$ be the interpolated opacity [S7].

3.  **Accumulation:** Composite the interpolated samples along the ray using standard volume rendering integration (e.g., front-to-back alpha blending) [S7].

**Pitfalls and Edge Cases:**
*   **Non-linearity Error:** Pre-classification is an approximation. It yields the "correct" result (equivalent to post-classification) only if the transfer function $T$ is constant or linear [S2, unofficial][S7]. For non-linear transfer functions, interpolation of the pre-classified values does not commute with the application of $T$, leading to inaccuracies [S2, unofficial][S7].
*   **Blurring:** Because high-frequency details in the transfer function are lost during the initial voxel-wise classification, pre-classified rendering typically produces blurry images, especially when magnified or when the image resolution is higher than the volume resolution [S4, unofficial][S5].
*   **Color Bleeding/Inaccuracy:** Independently interpolating the RGBA components can cause artifacts, such as color bleeding across object boundaries [S2, unofficial]. To mitigate this, "associated colors" (opacity-weighted colors) should be used. Specifically, the emission color should be multiplied by the absorption factor prior to interpolation [S2, unofficial].
    *   Let $E_i$ be the emitted color and $\mu_i$ be the extinction coefficient (related to opacity). The associated color $C'_i$ is:
        $$
        C'_i = E_i \cdot (1 - e^{-\mu_i \Delta s})
        $$
        (Note: Exact formula depends on the specific integration scheme, but the principle is to weight color by opacity before interpolation [S2, unofficial]).
*   **Transfer Function Aliasing:** If a ray passes between two voxels with densities $d_1$ and $d_2$ that map to zero color in the transfer function, but the intermediate density $d_{12}$ maps to a strong color, pre-classification will interpolate a zero color, missing the feature [S4, unofficial]. Post-classification would interpolate $d_{12}$ and correctly retrieve the strong color [S4, unofficial].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
# Pre-classification Step
def preclassify_volume(volume: Volume, transfer_function: TF) -> PreClassifiedVolume:
    """
    Applies the transfer function to every voxel in the volume.
    volume: 3D array of scalar values s[i][j][k]
    transfer_function: Function T(s) -> (R, G, B, alpha)
    Returns: 3D array of RGBA tuples
    """
    pre_classified = empty_3d_array_of_rgba()
    for i, j, k in volume.indices():
        s = volume.get_scalar(i, j, k)
        r, g, b, alpha = transfer_function.apply(s)
        # Optional: Convert to associated colors to reduce boundary artifacts
        # emission = (r, g, b)
        # absorption = 1.0 - alpha # Simplified mapping
        # associated_color = emission * absorption 
        # pre_classified.set_rgba(i, j, k, associated_color, alpha)
        pre_classified.set_rgba(i, j, k, r, g, b, alpha)
    return pre_classified

# Ray Casting Step
def cast_ray_ray(pre_classified_vol: PreClassifiedVolume, ray: Ray) -> Color:
    """
    Interpolates pre-classified RGBA values along the ray.
    """
    accumulated_color = (0.0, 0.0, 0.0)
    accumulated_alpha = 0.0
    
    # Sample along the ray
    for t in ray.sample_points():
        # Interpolate RGBA from the pre-classified volume
        r, g, b, alpha = pre_classified_vol.interpolate_rgba(t.x, t.y, t.z)
        
        # Standard front-to-back compositing
        # Note: Using pre-interpolated alpha directly
        weight = alpha * (1.0 - accumulated_alpha)
        accumulated_color += weight * (r, g, b)
        accumulated_alpha += weight
        
        if accumulated_alpha >= 1.0:
            break
            
    return accumulated_color
```

## Subtopics

### Pre-integrated Classification
An advanced technique that integrates the transfer function over the interval between samples, assuming linear variation of the scalar field. It approximates post-classification quality while retaining some performance benefits of pre-classification [S5, S7]. See [Post-classification](14286-post-classification.md) (contextual sibling).

### Deep Learning Injection
In deep learning-based volume rendering, pre-classification can refer to injecting the opacity volume (result of applying a TF to the intensity volume) directly into the CNN's input layer, combining volume and TF information spatially. This requires re-running the network if the TF changes [S3]. See [Neural Transfer Functions](8015-neural-transfer-functions.md).

## Operating characteristics
*   **Time Complexity:** Classification is $O(N)$ where $N$ is the number of voxels, performed once as a pre-processing step. Ray casting interpolation is $O(M)$ where $M$ is the number of samples per ray. Total time is dominated by ray casting, but the pre-processing step adds an upfront cost [S1, S4, unofficial].
*   **Memory Complexity:** Requires storing an additional 3D volume of RGBA values, increasing memory usage by a factor of 4 (or more, depending on precision) compared to storing only scalar densities [S2, S4, unofficial].
*   **Performance:** Generally faster for static transfer functions because the classification is done once. However, changing the transfer function requires re-computing the entire pre-classified volume [S3].
*   **Strengths:**
    *   Allows pre-processing of optical properties (e.g., diffuse lighting, segmentation) [S1, unofficial].
    *   Simpler implementation of the ray casting loop (only interpolation and compositing) [S1, unofficial].
    *   Can be used as a basic segmentation technique [S7].
*   **Limitations:**
    *   Produces blurry images, especially at high resolutions or with magnification [S4, unofficial][S5].
    *   Inaccurate for non-linear transfer functions [S2, unofficial][S7].
    *   Prone to transfer function aliasing artifacts [S4, unofficial].
    *   Requires careful handling of color interpolation (associated colors) to avoid boundary artifacts [S2, unofficial].
*   **When to use:** When the transfer function is linear or constant, when pre-processing (like lighting) is desired, or when computational resources for dynamic classification during ray casting are limited.
*   **When not to use:** When high fidelity is required, when the transfer function is highly non-linear, or when the image resolution significantly exceeds the volume resolution [S2, S4, unofficial][S7].

## Background
Pre-classification and post-classification were distinguished early in volume rendering literature as fundamental strategies for applying transfer functions [S2, S4, unofficial][S7]. The term "pre-classification" highlights the separation of the classification step from the sampling step. Wittenbrink et al. (1998) and Gasparakis (1999) identified the artifacts caused by independent RGBA interpolation and proposed associated colors to mitigate them [S2, unofficial]. Engel et al. (2001) further analyzed the inaccuracies due to non-linear transfer functions, leading to the development of pre-integrated volume rendering [S2, unofficial][S5, S7]. The approach is widely used in early volume rendering systems and remains relevant in contexts where pre-processing is beneficial or in deep learning architectures where TF information is injected into the network [S3][S4, unofficial].

## Sources
[S1] Volume Ray Casting Techniques, https://www.scribd.com/document/102700078/03-raycasting, fetched 2026-10-25 (unofficial)
[S2] Visualisation de données volumiques massives : application aux données sismiques, https://hal.univ-lorraine.fr/tel-01752737v1, fetched 2026-10-26 (unofficial)
[S3] Deep Volumetric Ambient Occlusion, https://arxiv.org/abs/2008.08345v2, fetched 2026-10-26
[S4] Overview of Volume Rendering - Stony Brook Computer Science, https://www3.cs.stonybrook.edu/~mueller/papers/volvisOverview.pdf, fetched 2026-10-27 (unofficial)
[S5] Volume Visualization: A Technical Overview with a Focus on ..., https://pmc.ncbi.nlm.nih.gov/articles/PMC3138940/, fetched 2026-10-27
[S6] PDF Direct Volume Rendering - KTH, https://www.kth.se/social/files/565e35dff27654457fb84363/08_VolumeRendering.pdf, fetched 2026-10-27 (unofficial)
[S7] High-Quality Pre-Integrated Volume Rendering Using ..., https://www3.cs.stonybrook.edu/~mueller/teaching/cse616/engel.pdf, fetched 2026-10-28
