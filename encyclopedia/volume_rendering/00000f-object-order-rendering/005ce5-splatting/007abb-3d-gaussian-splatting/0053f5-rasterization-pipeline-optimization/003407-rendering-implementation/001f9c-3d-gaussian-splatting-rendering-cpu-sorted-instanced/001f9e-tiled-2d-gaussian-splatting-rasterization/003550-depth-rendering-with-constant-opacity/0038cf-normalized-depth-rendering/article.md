# Normalized Depth Rendering

Also called: Depth Normalized by Opacity, Normalized Depth Map, Normalized Rendered Depth Estimation

## Overview
Normalized Depth Rendering computes a depth map corrected for transparency artifacts in Gaussian splatting renders by dividing the accumulated depth buffer by the accumulated opacity buffer [S1, unofficial].

## How it works
**Inputs and Outputs:**
*   **Input:** The accumulated depth buffer (`render_depth`) and the accumulated alpha/opacity buffer (`render_acc`) from the rasterization pass [S1, unofficial].
*   **Output:** A normalized depth map ($D_{norm}$) and optionally a disparity map ($D_{disp}$) [S1, unofficial].

**Data Structures:**
*   `render_depth`: A 2D float array of size $W \times H$, storing the weighted sum of depths for each pixel [S1, unofficial].
*   `render_acc`: A 2D float array of size $W \times H$, storing the accumulated opacity (alpha) for each pixel [S1, unofficial].

**Steps:**
1.  **Accumulation:** During rasterization, accumulate the depth contribution weighted by transmittance and opacity into `render_depth`, and accumulate opacity into `render_acc` [G].
2.  **Normalization:** For each pixel $(u, v)$, if `render_acc[u, v]` is greater than a small epsilon, compute the normalized depth: $D_{norm}[u, v] = \text{render\_depth}[u, v] / \text{render\_acc}[u, v]$ [S1, unofficial]. If `render_acc[u, v]` is zero or below epsilon, set $D_{norm}[u, v]$ to a default value (e.g., $z_{far}$ or NaN) [G].
3.  **Disparity Conversion (Optional):** Convert the normalized depth to a displayable disparity value in the range $[0, 1)$ using the camera's near and far planes ($z_{near}, z_{far}$): $D_{disp}[u, v] = 1 - (D_{norm}[u, v] - z_{near}) / (z_{far} - z_{near})$ [S1, unofficial].

**Formulas:**
The fundamental normalization step is:
$$ D_{norm} = \frac{D_{acc}}{\alpha_{acc}} $$

An alternative formulation for the accumulated depth term itself, used in some joint learning contexts, defines the rendered depth $\hat{\mathbf{D}}(\mathbf{r})$ as a volume rendering integral approximation:
$$ \hat{\mathbf{D}}(\mathbf{r}) = \sum_{i=1}^N T_i (1 - \exp(-\sigma_i \delta_i)) d_i $$
Where:
*   $\hat{\mathbf{D}}(\mathbf{r})$ is the normalized render depth for ray $\mathbf{r}$ [S2].
*   $T_i$ is the accumulated transmittance up to sample $i$ [S2].
*   $\sigma_i$ is the volume density at sample $i$ [S2].
*   $\delta_i$ is the distance between sample points $i$ and $i+1$ [S2].
*   $d_i$ is the depth of the $i$-th sample point [S2].

**Parameters:**
*   $z_{near}, z_{far}$: Camera clipping plane distances [S1, unofficial].
*   Epsilon: A small constant (e.g., $1e-6$) to prevent division by zero [G].

**Edge Cases and Pitfalls:**
*   **Zero Opacity:** Pixels with no accumulated opacity (background) will cause division by zero and require masking or a fallback depth [G].
*   **Precision:** Floating-point precision in the accumulation buffers can affect the accuracy of the division, especially for distant objects with small depth differences [G].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def normalized_depth_rendering(render_depth, render_acc, z_near, z_far, epsilon=1e-6):
    """
    Compute normalized depth map from accumulated depth and opacity buffers.
    
    Args:
        render_depth: 2D list of accumulated depth values.
        render_acc: 2D list of accumulated opacity values.
        z_near: Near clipping plane distance.
        z_far: Far clipping plane distance.
        epsilon: Small value to avoid division by zero.
        
    Returns:
        normalized_depth: 2D list of normalized depth values.
        disparity: 2D list of disparity values in [0, 1).
    """
    # Accumulation step: rasterize Gaussians into render_depth and render_acc buffers [G]
    H = len(render_depth)
    W = len(render_depth[0])
    normalized_depth = [[z_far] * W for _ in range(H)]
    disparity = [[0.0] * W for _ in range(H)]
    depth_range = z_far - z_near
    for y in range(H):
        for x in range(W):
            if render_acc[y][x] > epsilon:
                normalized_depth[y][x] = render_depth[y][x] / render_acc[y][x]
                if depth_range != 0:
                    disparity[y][x] = 1.0 - (normalized_depth[y][x] - z_near) / depth_range
                else:
                    disparity[y][x] = 0.0
    return normalized_depth, disparity
```

## Subtopics

### Logistic Depth Normalization
A CUDA-based post-processing step used in underwater visualization pipelines to map raw 3DGS depth outputs to the $[0, 1.0)$ range [S3]. It applies a shifted and scaled logistic transformation to ensure compatibility with specific visualization constraints [S3]. The formula is $z_{norm} = \frac{2}{1 + e^{-0.1 \cdot z_{raw}}} - 1$, where $z_{raw}$ is the initial depth output from 3DGS manipulation [S3]. This method is chosen when the downstream pipeline requires bounded depth values for underwater scene representation [S3].

## Operating characteristics
Not given in the sources.

## Background
The method is implemented in the `gftorf` repository for Gaussian splatting Time-of-Flight data processing [S1, unofficial]. An alternative depth formulation appears in incremental joint learning of depth and pose [S2]. The logistic variant is developed for underwater 3D reconstruction using Gaussian splatting [S3].

## Sources
[S1] brownvc/gftorf, https://github.com/brownvc/gftorf, fetched 2026-10-27 (unofficial)
[S2] Incremental Joint Learning of Depth, Pose, and Implicit Scene Representation on Monocular Camera in Large-Scale Scenes, https://doi.org/10.1109/tase.2025.3617654, fetched 2026-10-29
[S3] Gaussian splashing enables direct volumetric rendering underwater, https://doi.org/10.1038/s41598-026-56917-4, fetched 2026-10-27
