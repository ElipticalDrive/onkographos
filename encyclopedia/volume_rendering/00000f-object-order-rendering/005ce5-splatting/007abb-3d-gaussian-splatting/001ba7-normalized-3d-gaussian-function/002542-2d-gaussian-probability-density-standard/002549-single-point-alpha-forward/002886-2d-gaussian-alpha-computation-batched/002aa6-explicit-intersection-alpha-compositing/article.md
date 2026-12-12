# Explicit Intersection Alpha Compositing

Also called: Alpha Compositing Rendering, accumulate

## Overview
Explicit Intersection Alpha Compositing is the final rendering step in the 2D Gaussian Splatting pipeline, responsible for compositing pre-computed alpha values of 2D Gaussians onto the image plane to produce the final color and alpha maps [S1, unofficial]. It solves the problem of efficiently aggregating contributions from multiple Gaussians intersecting the same pixel across multiple cameras by processing explicit intersection pairs $(gaussian\_id, pixel\_id, image\_id)$, allowing for arbitrary intersection patterns and relying on automatic differentiation for the backward pass [S1, unofficial]. It builds on [2D Gaussian Alpha Computation (Batched)](4273-2d-gaussian-alpha-computation-batched.md) by handling the ray accumulation logic directly in the framework's tensor operations [S1, unofficial].

## How it works
**Inputs:**
*   `image_ids`: Array of shape $[M]$ containing the image index for each intersection [S1, unofficial].
*   `pixel_ids_x`, `pixel_ids_y`: Arrays of shape $[M]$ containing the pixel coordinates for each intersection [S1, unofficial].
*   `gaussian_ids`: Array of shape $[M]$ containing the Gaussian index for each intersection [S1, unofficial].
*   `means2d_selected`: Array of shape $[M, 2]$ containing the 2D mean positions of the Gaussians [S1, unofficial].
*   `conics_selected`: Array of shape $[M, 3]$ containing the conic parameters (inverse covariance matrix elements) for the Gaussians [S1, unofficial].
*   `opacities_selected`: Array of shape $[M]$ containing the opacity values [S1, unofficial].
*   `colors_selected`: Array of shape $[M, C]$ containing the RGB colors (where $C$ is typically 3) [S1, unofficial].
*   `image_height`, `image_width`: Integers defining the output image dimensions [S1, unofficial].
*   `MAX_ALPHA`: Float scalar, the maximum clamping value for per-intersection alpha [S1, unofficial].

**Outputs:**
*   `renders`: Array of shape $[H, W, C]$ containing the final composited RGB colors [S1, unofficial].
*   `alphas_out`: Array of shape $[H, W, 1]$ containing the final composited alpha values [S1, unofficial].

**Data Structures:**
*   `pixel_coords`: Array of shape $[M, 2]$, storing pixel coordinates as floats [S1, unofficial].
*   `deltas`: Array of shape $[M, 2]$, storing the distance vector from the Gaussian mean to the pixel center [S1, unofficial].
*   `sigmas`: Array of shape $[M]$, storing the Gaussian exponent values [S1, unofficial].
*   `alphas_per_isect`: Array of shape $[M]$, storing the clamped alpha for each intersection [S1, unofficial].
*   `ray_indices`: Array of shape $[M]$, mapping each intersection to a unique pixel index in the flattened image [S1, unofficial].
*   `weights`: Array of shape $[M]$, storing the front-to-back compositing weights [S1, unofficial].
*   `_transmittances`: Array of shape $[M]$, storing the transmittance values (unused in final output but computed by the accumulation function) [S1, unofficial].

**Steps:**

1.  **Compute Pixel Coordinates:** Convert integer pixel IDs to floating-point coordinates. The coordinate system origin is at the top-left corner, with pixel centers at $+0.5$ offsets [S1, unofficial].
    $$ \text{pixel\_coords} = [\text{pixel\_ids\_x}, \text{pixel\_ids\_y}] + 0.5 $$
    Shape: $[M, 2]$.

2.  **Compute Distance Vectors:** Calculate the delta vector from each Gaussian's 2D mean to the corresponding pixel center [S1, unofficial].
    $$ \text{deltas} = \text{pixel\_coords} - \text{means2d\_selected} $$
    Shape: $[M, 2]$.

3.  **Compute Gaussian Exponents (Sigmas):** Calculate the exponent for the 2D Gaussian function using the conic parameters and the delta vectors. The conic matrix $C$ is represented by three values $[c_{00}, c_{01}, c_{11}]$ corresponding to the upper triangle of the symmetric $2 \times 2$ matrix [S1, unofficial]. The source code omits the factor of 2 on the cross term, implying the input conics already account for it or follow a specific implementation definition [S1, unofficial].
    $$ \sigma = 0.5 \left( c_{00} \cdot \delta_x^2 + c_{11} \cdot \delta_y^2 \right) + c_{01} \cdot \delta_x \cdot \delta_y $$
    Shape: $[M]$.

4.  **Compute Per-Intersection Alpha:** Calculate the alpha value for each intersection by combining the Gaussian's opacity with the exponential decay, clamped to `MAX_ALPHA` [S1, unofficial].
    $$ \alpha_i = \min(\text{opacity}_i \cdot e^{-\sigma_i}, \text{MAX\_ALPHA}) $$
    Shape: $[M]$.

5.  **Compute Ray Indices:** Map each intersection to a unique linear index in the flattened image space to group intersections by pixel [S1, unofficial].
    $$ \text{ray\_index} = \text{image\_id} \cdot (H \cdot W) + \text{pixel\_id\_x} $$
    Shape: $[M]$.

6.  **Compute Compositing Weights:** Perform front-to-back alpha compositing to determine the weight of each Gaussian contribution. This step sorts Gaussians along the ray (implicitly handled by the accumulation function or pre-sorted input) and computes the transmittance [S2, unofficial]. The function `render_weight_from_alpha` returns `weights` and `_transmittances` [S1, unofficial].
    $$ w_i = \alpha_i \prod_{j=1}^{i-1} (1 - \alpha_j) $$
    Shape: $[M]$.

7.  **Accumulate Colors:** Compute the final color for each pixel by summing the weighted colors [S2, unofficial].
    $$ C(x) = \sum_{i=1}^{N} c_i w_i $$
    Shape: $[H, W, C]$.

8.  **Accumulate Alpha:** Compute the final alpha for each pixel by summing the weights (since alpha represents the accumulated opacity) [S2, unofficial].
    $$ A(x) = \sum_{i=1}^{N} w_i $$
    Shape: $[H, W, 1]$.

9.  **Reshape Outputs:** Reshape the accumulated arrays to the final image dimensions [S1, unofficial].

**Pseudocode:**

> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import numpy as np

def render_weight_from_alpha(alphas, ray_indices, num_rays):
    """Compute front-to-back compositing weights and transmittances."""
    sorted_idx = np.argsort(ray_indices)
    alphas_s = alphas[sorted_idx]
    rays_s = ray_indices[sorted_idx]

    weights = np.zeros_like(alphas)
    transmittances = np.zeros_like(alphas)
    ray_trans = np.ones(num_rays)

    prev_ray = -1
    for i in range(len(alphas)):
        r = rays_s[i]
        if r != prev_ray:
            ray_trans[r] = 1.0
            prev_ray = r
        alpha = alphas_s[i]
        transmittances[sorted_idx[i]] = ray_trans[r]
        weights[sorted_idx[i]] = alpha * ray_trans[r]
        ray_trans[r] *= (1.0 - alpha)
    return weights, transmittances

def accumulate_along_rays(weights, values, ray_indices, num_rays):
    """Scatter-add values weighted by weights along ray indices."""
    if values is None:
        out = np.zeros(num_rays)
        np.add.at(out, ray_indices, weights)
        return out
    else:
        out = np.zeros((num_rays, values.shape[1]))
        np.add.at(out, ray_indices, weights[:, None] * values)
        return out

def explicit_intersection_alpha_compositing(
    image_ids, pixel_ids_x, pixel_ids_y, gaussian_ids,
    means2d_selected, conics_selected,
    opacities_selected, colors_selected,
    image_height, image_width, MAX_ALPHA=0.99
):
    # Step 1: Compute pixel coordinates (center offset)
    pixel_coords = np.stack([pixel_ids_x, pixel_ids_y], axis=-1).astype(np.float32) + 0.5  # [M, 2]

    # Step 2: Compute distance vectors
    deltas = pixel_coords - means2d_selected  # [M, 2]

    # Step 3: Compute Gaussian exponents (sigmas)
    c00 = conics_selected[:, 0]
    c01 = conics_selected[:, 1]
    c11 = conics_selected[:, 2]
    dx = deltas[:, 0]
    dy = deltas[:, 1]
    sigmas = 0.5 * (c00 * dx**2 + c11 * dy**2) + c01 * dx * dy  # [M]

    # Step 4: Compute per-intersection alpha
    alphas_per_isect = np.minimum(opacities_selected * np.exp(-sigmas), MAX_ALPHA)  # [M]

    # Step 5: Compute ray indices
    ray_indices = image_ids * (image_height * image_width) + pixel_ids_x  # [M]

    # Step 6: Compute compositing weights
    weights, _transmittances = render_weight_from_alpha(alphas_per_isect, ray_indices, image_height * image_width)  # [M]

    # Step 7: Accumulate colors
    renders_flat = accumulate_along_rays(weights, colors_selected, ray_indices, image_height * image_width)  # [H*W, C]

    # Step 8: Accumulate alpha
    alphas_flat = accumulate_along_rays(weights, None, ray_indices, image_height * image_width)  # [H*W]

    # Step 9: Reshape outputs
    renders = renders_flat.reshape(image_height, image_width, colors_selected.shape[1])
    alphas_out = alphas_flat.reshape(image_height, image_width, 1)

    return renders, alphas_out
```

**Edge Cases and Pitfalls:**
*   **Precision:** The exponential decay $e^{-\sigma}$ can underflow to zero for large $\sigma$, effectively ignoring distant Gaussians [S1, unofficial]. This is expected behavior but should be noted for debugging [S1, unofficial].
*   **Sorting:** The correctness of front-to-back compositing relies on the Gaussians being sorted by depth (or distance along the viewing ray) before weight computation [S2, unofficial]. The `render_weight_from_alpha` function is assumed to handle this or requires pre-sorted input [S1, unofficial]. If not sorted, the result will be incorrect [S2, unofficial].
*   **Conic Definition:** The formula for $\sigma$ depends on the specific definition of the conic parameters [S1, unofficial]. The source code uses a specific arrangement that may differ from the standard inverse covariance matrix representation by a factor of 2 in the off-diagonal term [S1, unofficial]. Implementers must verify the conic format matches the source code's expectation [S1, unofficial].
*   **MAX_ALPHA:** Clamping alpha prevents numerical instability in the product term $\prod (1-\alpha_j)$ when many overlapping Gaussians have high opacity [S1, unofficial]. The value `0.99` is typical [S1, unofficial].

## Subtopics

### [Gamma-Space Alpha Blending](7704-gamma-space-alpha-blending.md)
Gamma-Space Alpha Blending performs Gaussian alpha compositing directly in the Gamma color space to match assets trained in Gamma space, avoiding quality loss from post-blend color conversion. It requires the rendering project to be configured in Gamma color space, as converting colors to linear space before blending produces incorrect results and lowers rendering quality.

### [Capacity Response Modeling](14401-capacity-response-modeling.md)
Capacity Response Modeling is a pruning method that computes individual importance scores and pairwise interaction terms for quadratic selection by measuring RGB changes when Gaussian opacity varies. It determines which $K_b$ members to retain in each block by accounting for joint rendering effects via the response matrix $R_b$.

### [2D Gaussian Accumulation (Batched)](20506-2d-gaussian-accumulation-batched.md)
2D Gaussian Accumulation (Batched) is the final rendering step in the 2D Gaussian Splatting pipeline, responsible for compositing the pre-computed alpha values of 2D Gaussians onto the image plane to produce the final color, alpha, and normal maps. It solves the problem of efficiently aggregating contributions from multiple Gaussians intersecting the same pixel across multiple cameras. Unlike its sibling [Gamma-Space Alpha Blending](7704-gamma-space-alpha-blending.md), which operates in perceptual color spaces, this method performs standard linear alpha compositing in the RGB space. It builds on [Explicit Intersection Alpha Compositing](4814-explicit-intersection-alpha-compositing.md) by utilizing the `nerfacc` library to handle the ray accumulation logic, allowing for arbitrary intersection patterns while relying on automatic differentiation for the backward pass.

## Operating characteristics
*   **Time Complexity:** Not given in the sources.
*   **Memory Complexity:** The method requires storing intermediate arrays of size $M$ for `sigmas`, `alphas_per_isect`, `weights`, etc. [S1, unofficial]. The output size is $O(H \cdot W \cdot C)$ [S1, unofficial].
*   **Performance:** Performance is highly dependent on the efficiency of the accumulation functions, which are typically implemented via libraries like `nerfacc` [S1, unofficial].
*   **Strengths:** Supports arbitrary intersection patterns and relies on automatic differentiation for the backward pass [S1, unofficial].
*   **Limitations:** Requires explicit intersection computation beforehand. Sorting is critical for correctness [S2, unofficial].
*   **When to use:** When rendering 2D Gaussians with explicit intersection pairs and needing differentiable rendering [S1, unofficial].
*   **When not to use:** When gamma-space blending is required (use [Gamma-Space Alpha Blending](7704-gamma-space-alpha-blending.md)) [S1, unofficial].

## Background
Explicit Intersection Alpha Compositing is a core component of the 2D Gaussian Splatting rendering pipeline, as described in the AtomGS paper [S2, unofficial] and implemented in the `gsplat-mlx` library [S1, unofficial]. It extends the standard volume rendering equation to handle 2D Gaussian primitives projected onto the image plane [S2, unofficial]. The method relies on the front-to-back compositing formula derived from classical volume rendering [S2, unofficial].

## Sources
[S1] RobotFlow-Labs/gsplat-mlx, https://github.com/RobotFlow-Labs/gsplat-mlx, fetched 2026-10-27 (unofficial)
[S2] AtomGS: Atomizing Gaussian Splatting for High-Fidelity Radiance Field, https://core.ac.uk/works/391753628, fetched 2026-10-30 (unofficial)
