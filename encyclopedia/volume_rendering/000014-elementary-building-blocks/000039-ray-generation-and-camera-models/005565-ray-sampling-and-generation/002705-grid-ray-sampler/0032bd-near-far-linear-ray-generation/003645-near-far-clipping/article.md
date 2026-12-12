# Near-Far Clipping

Also called: Fixed Near/Far Collider, Fixed Near/Far Plane Collider, NearFar Collider

## Overview
Near-Far Clipping is a module that sets fixed constant near and far clipping distances for all rays in a bundle, ensuring samples remain within a specified valid viewing volume [S1, S3, unofficial]. It differs from adaptive or dataset-specific bound calculations by using global constants rather than scene-dependent geometry [S1, S2, unofficial]. This method is primarily used to prevent sampling artifacts and cull noise (floaters) near the camera origin [S3, unofficial][S4].

## How it works
**Inputs:**
*   `ray_bundle`: A data structure containing ray origins, near distances, and far distances.
*   `self.near_plane`: The fixed distance to the near plane.
*   `self.far_plane`: The fixed distance to the far plane.
*   `self.reset_near_plane`: A boolean flag (default `True`) controlling near plane behavior during inference [S3, unofficial].

**Outputs:**
*   Updated `ray_bundle` with `nears` and `fars` tensors set to the fixed values.

**Data Structures:**
*   `ray_bundle.origins`: Tensor of shape `[..., 3]` (or similar, depending on implementation).
*   `ray_bundle.nears`: Tensor of shape `[..., 1]` storing the near clipping distance for each ray.
*   `ray_bundle.fars`: Tensor of shape `[..., 1]` storing the far clipping distance for each ray.

**Parameters:**
*   `near_plane`: The minimum distance from the camera origin for valid ray samples [S2, unofficial].
*   `far_plane`: The maximum distance from the camera origin for valid ray samples [S2, unofficial].
*   `reset_near_plane`: If `True`, resets the near plane to `0.0` during inference to prevent clipping artifacts when the camera moves closer to the object than the configured `near_plane` distance [S1, S3, unofficial].

**Steps:**
1.  Create a tensor `ones` of ones with shape matching `ray_bundle.origins[..., 0:1]` (or the batch dimension shape) [S1, S3, unofficial].
2.  Determine the effective `near_plane`:
    *   If `self.training` is `True` OR `self.reset_near_plane` is `False`, use `self.near_plane` [S1, S3, unofficial].
    *   Otherwise (inference with `reset_near_plane=True`), use `0.0` [S1, S3, unofficial].
3.  Set `ray_bundle.nears` to `ones * effective_near_plane` [S1, S3, unofficial].
4.  Set `ray_bundle.fars` to `ones * self.far_plane` [S1, S3, unofficial].
5.  Return the updated `ray_bundle` [S3, unofficial].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def set_nears_and_fars(ray_bundle, near_plane, far_plane, reset_near_plane, training):
    """
    Sets fixed near and far clipping distances for all rays in the bundle.
    
    Args:
        ray_bundle: Object containing origins, nears, and fars tensors.
        near_plane: Fixed near distance.
        far_plane: Fixed far distance.
        reset_near_plane: Boolean flag to reset near plane to 0 during inference.
        training: Boolean flag indicating if currently in training mode.
        
    Returns:
        Updated ray_bundle.
    """
    # 1. Create a tensor of ones matching the batch dimension/shape of origins
    # Assuming origins shape is [..., 3], we take the first dimension slice to get shape [..., 1]
    ones = torch.ones_like(ray_bundle.origins[..., 0:1])
    
    # 2. Determine effective near plane
    if training or not reset_near_plane:
        effective_near = near_plane
    else:
        effective_near = 0.0
        
    # 3. Set nears
    ray_bundle.nears = ones * effective_near
    
    # 4. Set fars
    ray_bundle.fars = ones * far_plane
    
    # 5. Return updated bundle
    return ray_bundle
```

**Edge Cases and Pitfalls:**
*   **Clipping Artifacts:** Using a non-zero `near_plane` during inference can cause clipping artifacts if the camera moves closer to the object than the `near_plane` distance [S3, unofficial]. This is mitigated by `reset_near_plane=True` [S1, S3, unofficial].
*   **Precision:** Not given in the sources.
*   **Boundaries:** The method applies uniform clipping across all rays, regardless of scene geometry [S1, unofficial].

## Subtopics

### Near Clipping Plane Floater Masking
A technique to reduce the visual impact of floaters (noisy Gaussians near the camera) by using near clipping planes [S4]. For ray tracers, tracing starts further along the initial ray; for splatting, Gaussians with centroids closer than $d_{\text{near}}$ are culled [S4]. It is chosen when dense initialization leads to floaters [S4]. The parameter $d_{\text{near}}$ varies by scene: bicycle 2.00, bonsai 3.00, counter 1.00, drjohnson 2.00, flowers 1.00, garden 2.00, kitchen 2.00, playroom 5.00, room 1.00, stump 2.50, train 0.65, treehill 3.25, truck 1.45 [S4]. A pitfall is that metrics (PSNR, SSIM, LPIPS) are measured without clipping planes to ensure fair comparison, as clipping planes offer negligible improvements to quality metrics [S4]. For example, PSNR improvement for TreeHill at $d_{\text{near}}=1.0$ is negligible (26.91 → 26.93), and for Garden at $d_{\text{near}}=2.0$ is negligible (21.89 → 21.94) [S4].

## Operating characteristics
**Time and Memory Complexity:**
*   Time: $O(N)$ where $N$ is the number of rays, due to tensor operations [S1, S3, unofficial].
*   Memory: $O(N)$ for storing the `nears` and `fars` tensors [S1, S3, unofficial].

**Measured Performance:**
*   Not given in the sources.

**Scaling:**
*   Not given in the sources.

**Strengths and Limitations:**
*   Strengths: Simple to implement, computationally cheap, effective for culling floaters in specific scenes [S3, unofficial][S4].
*   Limitations: Global constants may not fit all scenes well, leading to potential clipping artifacts if the camera moves too close (mitigated by `reset_near_plane`) [S3, unofficial]. Metrics are not improved by clipping [S4].

**When to use it and when not:**
*   Use when fixed clipping bounds are sufficient and floaters need culling [S3, unofficial][S4].
*   Do not use when scene-dependent bounds are required for accuracy [S1, S2, unofficial].

## Background
Originated in the context of neural radiance fields and 3D Gaussian Splatting implementations, specifically within the nerfstudio and Gaussian-Splatting-Toolkit projects [S1, S3, unofficial]. It is used to manage ray sampling bounds and reduce visual artifacts from noise near the camera [S3, unofficial][S4].

## Sources
[S1] nerfstudio-project/nerfstudio, https://github.com/nerfstudio-project/nerfstudio, fetched 2026-10-26 (unofficial)
[S2] barbararoessle/ganerf, https://github.com/barbararoessle/ganerf, fetched 2026-10-27 (unofficial)
[S3] Gaussian-Splatting-Toolkit/Gaussian-Splatting-Toolkit, https://github.com/Gaussian-Splatting-Toolkit/Gaussian-Splatting-Toolkit, fetched 2026-10-27 (unofficial)
[S4] GRay: Ray Tracing 3D Gaussians Near the Speed of Splats, https://doi.org/10.1145/3804496, fetched 2026-10-29
