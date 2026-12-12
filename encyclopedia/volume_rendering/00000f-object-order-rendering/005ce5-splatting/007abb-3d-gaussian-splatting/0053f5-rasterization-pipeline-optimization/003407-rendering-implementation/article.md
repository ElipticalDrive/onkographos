# Rendering Implementation

## Overview
Rendering Implementation defines the complete software and hardware pipeline required to visualize trained 3D Gaussian Splatting (3DGS) scenes [G]. It solves the problem of efficiently projecting millions of 3D Gaussian distributions into 2D screen-space quads and compositing them into a final image with correct alpha blending [G]. It sets itself apart from its parent [Rasterization Pipeline Optimization](15109-rasterization-pipeline-optimization.md) by explicitly defining the CPU-side sorting and instanced quad-drawing mechanism, and from its sibling [Tiled 2D Gaussian Splatting Rasterization](2061-tiled-2d-gaussian-splatting-rasterization.md) by moving the sorting and blending entirely to the CPU rather than using GPU tile-based accumulation [3D Gaussian Splatting Rendering (CPU-Sorted, Instanced)](2058-3d-gaussian-splatting-rendering-cpu-sorted-instanced.md).
## Shared principles
The shared principles for this family are detailed in the parent article [Rasterization Pipeline Optimization](15109-rasterization-pipeline-optimization.md) [G].
## Subtopics

### [3D Gaussian Splatting Rendering (CPU-Sorted, Instanced)](2058-3d-gaussian-splatting-rendering-cpu-sorted-instanced.md)
A display-only rendering technique for trained 3D Gaussian Splatting (3DGS) scenes that projects 3D Gaussian distributions into 2D screen-space quads, sorts them by camera-space depth on the CPU, and renders them using hardware-instanced drawing with standard alpha blending [3D Gaussian Splatting Rendering (CPU-Sorted, Instanced)](2058-3d-gaussian-splatting-rendering-cpu-sorted-instanced.md). It solves the problem of visualizing large-scale, photorealistic 3D scenes reconstructed via Gaussian Splatting on client-side hardware (Android, iOS, Web, ROS) without requiring neural network inference or server-side ray tracing [3D Gaussian Splatting Rendering (CPU-Sorted, Instanced)](2058-3d-gaussian-splatting-rendering-cpu-sorted-instanced.md). It sets itself apart from its parent [Rendering Implementation](7155-rendering-implementation.md) by explicitly defining the CPU-side sorting and instanced quad-drawing mechanism, and from its sibling [Tiled 2D Gaussian Splatting Rasterization](2061-tiled-2d-gaussian-splatting-rasterization.md) by moving the sorting and blending entirely to the CPU rather than using GPU tile-based accumulation [3D Gaussian Splatting Rendering (CPU-Sorted, Instanced)](2058-3d-gaussian-splatting-rendering-cpu-sorted-instanced.md).

**Algorithm Steps:**
1. **Parameter Activation:** Normalize rotation $q_{\text{norm}} = q / \|q\|$, compute effective scale $s_{\text{eff}} = \exp(s)$, and effective opacity $\alpha_{\text{eff}} = \sigma(\alpha)$ [G].
2. **Covariance Construction:** Build rotation matrix $\mathbf{R}$ from $q_{\text{norm}}$, scale matrix $\mathbf{S} = \text{diag}(s_{\text{eff}})$, and compute $\boldsymbol{\Sigma}_{3D} = \mathbf{R} \mathbf{S} \mathbf{S}^T \mathbf{R}^T$ [G].
3. **Projection:** Transform centroid to camera space $\mu_c = V \mu$, compute Jacobian $\mathbf{J}$ of the perspective projection, and project to 2D $\boldsymbol{\Sigma}_{2D} = \mathbf{J} \boldsymbol{\Sigma}_{3D} \mathbf{J}^T$ [G].
4. **CPU Sorting:** Extract camera-space Z $z_i = \mu_{c,i}.z$, create sort entries, and sort by increasing $z_i$ (far-to-near).
5. **Data Upload:** Reorder data by sorted indices, upload to GPU textures with NEAREST filtering and CLAMP_TO_EDGE wrapping, and split into batches if $N > 65535$.
6. **Rendering Setup:** Disable depth test, enable alpha blending with `glBlendFunc(GL_SRC_ALPHA, GL_ONE_MINUS_SRC_ALPHA)`.
7. **Instanced Drawing:** Bind quad geometry and sorted index VBO, then issue `glDrawArraysInstanced(GL_TRIANGLE_STRIP, 0, 4, N_batch)`.

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def render_3dgs(gaussians, view_matrix, proj_matrix, viewport):
    # 1. Activation & Covariance
    q_norm = normalize(gaussians.rotation)
    s_eff = exp(gaussians.scale)
    alpha_eff = sigmoid(gaussians.opacity)
    R = quat_to_mat(q_norm)
    S = diag(s_eff)
    cov_3d = R @ S @ S.T @ R.T

    # 2. Projection
    mu_c = view_matrix @ gaussians.centroid
    J = compute_jacobian(view_matrix, proj_matrix, mu_c)
    cov_2d = J @ cov_3d @ J.T

    # 3. CPU Sorting
    z_cam = mu_c[:, 2]
    sort_indices = argsort(z_cam) # Far-to-near
    sorted_gaussians = gaussians[sort_indices]

    # 4. Upload & Batch
    upload_to_gpu(sorted_gaussians, texture_buffers)
    batches = split_into_batches(sorted_gaussians, max_instances=65535)

    # 5. Render Loop
    disable_depth_test()
    enable_blend(GL_SRC_ALPHA, GL_ONE_MINUS_SRC_ALPHA)
    for batch in batches:
        bind_vbo(batch.indices)
        draw_instanced(GL_TRIANGLE_STRIP, count=4, instance_count=len(batch))
```

## Background
The implementation of 3D Gaussian Splatting rendering emerged from the need to visualize large-scale, photorealistic 3D scenes reconstructed via Gaussian Splatting on client-side hardware (Android, iOS, Web, ROS) without requiring neural network inference or server-side ray tracing [G]. The core algorithm relies on projecting 3D Gaussian distributions into 2D screen-space quads, sorting them by camera-space depth, and rendering them using hardware-instanced drawing with standard alpha blending [3D Gaussian Splatting Rendering (CPU-Sorted, Instanced)](2058-3d-gaussian-splatting-rendering-cpu-sorted-instanced.md).
## Sources
