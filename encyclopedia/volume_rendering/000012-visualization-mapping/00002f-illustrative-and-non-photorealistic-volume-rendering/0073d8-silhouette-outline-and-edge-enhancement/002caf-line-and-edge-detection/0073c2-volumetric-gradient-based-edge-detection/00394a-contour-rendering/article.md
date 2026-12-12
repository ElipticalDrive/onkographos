# Contour Rendering

Also called: Contour Lines Rendering, Gradient-based Contouring, Non-Photorealistic Volume Rendering for Contours, Object Contour Visualization

## Overview
Contour Rendering is a non-photorealistic volume visualization technique that renders object boundaries based on gradient magnitude and viewing angle, rather than scalar data values [S1][S2, unofficial]. It solves the problem of visual clutter in Direct Volume Rendering (DVR) by suppressing continuous regions and highlighting only significant structural edges, thereby avoiding the need for complex transfer function tuning [S1]. Unlike [LOG-based Silhouette Detection](6322-log-based-silhouette-detection.md) which relies on Laplacian of Gaussian for edge detection, Contour Rendering uses a view-dependent weighting function applied to gradient magnitudes to produce sparse, line-like representations of surfaces [S1][S2, unofficial].

## How it works
**Inputs:** Volumetric scalar field $V$, viewing direction $V$, gradient threshold $t_g$, exponent $n$, and windowing function parameters [S1][S2, unofficial].
**Outputs:** 2D image with contour lines [S1][S2, unofficial].

**Data Structures:**
*   **Gradient Field:** A 3D vector field $\nabla V$ computed from the input volume [S1][S2, unofficial].
*   **Windowing Function $g(|\nabla|)$:** A scalar function mapping gradient magnitude to "surfaceness" [S1].
*   **View-Dependent Weight $s(P, V)$:** A scalar weight for each sample point [S1].

**Steps:**

1.  **Gradient Estimation:** Compute the gradient $\nabla(P)$ for each voxel $P$ in the volume [S1][S2, unofficial]. Use 4D linear regression for high-quality reconstruction [S1][S2, unofficial].
2.  **Thresholding:** For each ray sample at position $P$, calculate the gradient magnitude $|g| = |\nabla(P)|$ [S2, unofficial]. If $|g| < t_g$, discard the sample [S2, unofficial].
3.  **Windowing:** Calculate the surfaceness value $g(|\nabla(P)|)$ for valid samples [S1]. This function defines the range of interest for gradient magnitudes [S1].
4.  **View-Dependent Weighting:** Calculate the weight $s(P, V)$ using the formula:
    $$ s(P, V) = (1 - |\nabla(P) \cdot V|)^n $$
    where $V$ is the normalized viewing direction vector and $n$ is an exponent controlling contour sharpness [S1].
5.  **Intensity Calculation:** Compute the view-dependent intensity $I(P, V)$ for each sample:
    $$ I(P, V) = g(|\nabla(P)|) \cdot s(P, V) $$
    [S1]
6.  **Compositing:** Choose one of the following compositing strategies:
    *   **MIP (Maximum Intensity Projection):** Assign the highest $I(P, V)$ along the ray to the pixel [S1]. This creates a sparse volume representation [S1].
    *   **Alpha Blending:** Use $g(|\nabla(P)|)$ as color/opacity modulated by $I(P, V)$ [S1]. This emphasizes low-curvature surfaces [S1].
    *   **LMIP (Local Maximum Intensity Projection):** Project the first local maximum intensity along the ray that exceeds a threshold [S1]. This prevents stronger contours from hiding weaker, closer ones [S1].
    *   **Depth Cueing:** Weight sample intensities by distance from the viewpoint to improve spatial impression [S1].
7.  **Optional Level Lines:** Select specific slices (e.g., every 20th slice) [S1]. Assign $g(|\nabla|)$ values as intensities to these slices [S1]. Render them using MIP in a different color channel to distinguish from object contours [S1].

**Pseudocode:**

> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import math

def contour_rendering(volume, view_direction, threshold_tg, exponent_n, windowing_func):
    """
    Renders contours from volumetric data using gradient-based non-photorealistic rendering.
    
    Args:
        volume: 3D array of scalar values.
        view_direction: Normalized 3D vector (V).
        threshold_tg: Gradient magnitude threshold.
        exponent_n: Sharpness exponent.
        windowing_func: Function g(|grad|) returning surfaceness.
        
    Returns:
        2D image array.
    """
    # Step 1: Gradient Estimation
    # Use 4D linear regression for high-quality gradient reconstruction [S1][S2, unofficial]
    gradients = compute_gradient_4d_linear_regression(volume)
    
    height, width, depth = volume.shape
    image = [[0.0 for _ in range(width)] for _ in range(height)]
    
    for y in range(height):
        for x in range(width):
            # Ray origin at pixel center, direction along Z (or camera space)
            ray_origin = (float(x), float(y), 0.0)
            ray_direction = view_direction
            
            max_intensity = -math.inf
            local_max_intensity = -math.inf
            local_max_found = False
            prev_intensity = -math.inf
            
            # Traverse ray through volume
            for z in range(depth):
                sample_pos = (float(x), float(y), float(z))
                grad_vec = gradients[sample_pos]
                grad_mag = math.sqrt(sum(c*c for c in grad_vec))
                
                # Step 2: Thresholding
                if grad_mag < threshold_tg:
                    continue
                
                # Step 3: Windowing
                surfaceness = windowing_func(grad_mag)
                
                # Step 4: View-Dependent Weighting
                dot_product = sum(g*d for g, d in zip(grad_vec, ray_direction))
                weight = (1 - abs(dot_product)) ** exponent_n
                
                # Step 5: Intensity Calculation
                intensity = surfaceness * weight
                
                # Step 6: Compositing (MIP variant)
                if intensity > max_intensity:
                    max_intensity = intensity
                
                # LMIP Logic: Project first local maximum above threshold
                if intensity > prev_intensity and intensity > local_max_intensity:
                    local_max_intensity = intensity
                    local_max_found = True
                prev_intensity = intensity
            
            # Apply Depth Cueing if needed (not shown in detail)
            # image[y][x] = max_intensity * depth_weight
            
            # Default to MIP result
            image[y][x] = max_intensity
            
    return image

def compute_gradient_4d_linear_regression(volume):
    """
    Computes gradients using 4D linear regression for high quality [S1][S2, unofficial].
    This replaces simple central differences.
    """
    # The sources do not give the specific regression algorithm or window size.
    # A standard implementation would fit a plane to a local 3D+1D neighborhood.
    height, width, depth = volume.shape
    return [[[(0.0, 0.0, 0.0) for _ in range(depth)] for _ in range(width)] for _ in range(height)]
```

**Parameters:**
*   $t_g$: Gradient magnitude threshold. Samples below this are discarded [S2, unofficial].
*   $n$: Exponent controlling the sharpness of the contour in the view-dependent function [S1].
*   Windowing Function $g(|\nabla|)$: Determines the range of interest for gradient magnitudes [S1].

**Edge Cases and Pitfalls:**
*   **Depth Ambiguity:** Simple MIP does not provide depth information [S1]. Mitigate with depth cueing (weighting by distance) [S1].
*   **Occlusion:** Stronger contours can hide weaker, closer contours [S1]. Use Local Maximum Intensity Projection (LMIP) instead of standard MIP [S1].
*   **Gradient Quality:** Poor gradient estimation leads to poor results [S1][S2, unofficial]. 4D linear regression is preferred over central differences [S1][S2, unofficial].

## Operating characteristics
*   **Time Complexity:** Linear with respect to the number of voxels traversed by rays [S1]. However, the sparsity of the volume (due to thresholding and view-dependent weighting) significantly reduces the number of contributing voxels, allowing for interactive frame rates without specialized hardware [S1].
*   **Memory Complexity:** Requires storage for the volume and the gradient field [S1].
*   **Strengths:** No need for transfer function tuning; highlights multiple object contours simultaneously without visual overload; view-dependent nature enhances perceptual clarity [S1][S2, unofficial].
*   **Limitations:** Simple MIP lacks depth cues; high-frequency regions may require alpha-blending variants which can obscure fine details [S1].
*   **When to use:** When the goal is to visualize structural boundaries of multiple objects in a volume without the clutter of DVR [S1].
*   **When not to use:** When precise depth perception is critical and LMIP/depth cueing is not employed, or when data values (not gradients) are the primary information carrier [S1].

## Background
Contour Rendering was introduced as a non-photorealistic rendering (NPR) technique for volumetric data [S1]. It was developed to address the limitations of Direct Volume Rendering (DVR) and iso-surface extraction, which often require complex parameter tuning and can suffer from visual clutter [S1]. The method relies on gradient magnitude and viewing angle to identify surfaces, making it independent of specific data values [S1][S2, unofficial]. It is part of the broader family of illustrative and non-photorealistic volume rendering techniques [S2, unofficial].

## Sources
[S1] Fast Visualization of Object Contours by Non-Photorealistic Volume Rendering, https://doi.org/10.1111/1467-8659.00538, fetched 2026-11-01
[S2] Implementation of Importance-Driven Volume Rendering, https://www.cg.tuwien.ac.at/research/publications/2005/Thurner-2005-IVR/Thurner-2005-IVR-paper.pdf, fetched 2026-10-29 (unofficial)
