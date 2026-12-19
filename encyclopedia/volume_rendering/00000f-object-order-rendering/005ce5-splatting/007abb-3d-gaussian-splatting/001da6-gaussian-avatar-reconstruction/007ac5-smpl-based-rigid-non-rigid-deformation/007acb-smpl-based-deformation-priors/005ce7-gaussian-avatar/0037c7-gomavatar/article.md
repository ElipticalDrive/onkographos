# GoMAvatar


## Overview
GoMAvatar is a monocular video avatar reconstruction method that embeds 3D Gaussians onto a canonical human body mesh driven by the SMPL-X rig [S2, unofficial]. It solves the problem of reconstructing dynamic human avatars by coupling Gaussian parameters with mesh geometry, enabling realistic novel animation in real time [S1]. Unlike methods that rely on per-Gaussian deformation MLPs, GoMAvatar determines Gaussian positions via barycentric coordinates and normal displacements on the canonical mesh [S1].

## How it works
**Inputs:** Monocular video sequence; SMPL-X mesh parameters fitted to video frames [S2, unofficial].
**Outputs:** A set of 3D Gaussians representing the dynamic human avatar [S1].
**Data Structures:** Gaussians store barycentric coordinates within a mesh triangle and a displacement magnitude along the interpolated vertex normal [S1].
**Steps:**
1. Embed Gaussians onto a canonical human body mesh [S1].
2. Determine the position of each Gaussian using its barycentric coordinates and a displacement along the normal direction [S1].
**Formulas:**
The canonical position $\mathbf{p}_{\text{canon}}$ is computed as:
$$\mathbf{p}_{\text{canon}} = u\mathbf{v}_1 + v\mathbf{v}_2 + w\mathbf{v}_3 + \delta \mathbf{n}$$
where $(u, v, w)$ are the barycentric coordinates, $\mathbf{v}_1, \mathbf{v}_2, \mathbf{v}_3$ are the triangle vertices, $\mathbf{n}$ is the interpolated normal at the barycentric point, and $\delta$ is the learned normal displacement [S1].
**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def compute_canonical_position(triangle_vertices, barycentric_coords, normal, displacement):
    v1, v2, v3 = triangle_vertices
    u, v, w = barycentric_coords
    return u * v1 + v * v2 + w * v3 + displacement * normal

def render_and_optimize(gaussians, smplx_transform_matrix, camera_matrix, video_frame):
    # Step 1 & 2: Compute canonical positions from barycentric coords and normal displacement [S1]
    p_canon = [compute_canonical_position(g.tri_verts, g.bary, g.normal, g.disp) for g in gaussians]
    # Step 3: Deform to target pose using SMPL-X transformation [G]
    p_target = [smplx_transform_matrix @ p for p in p_canon]
    # Step 4: Project to 2D and splat onto image plane using standard 3DGS rasterization [G]
    projected = camera_matrix @ p_target
    rendered = standard_3dgs_rasterize(projected, gaussians.rotation, gaussians.scale, gaussians.opacity, gaussians.color)
    # Step 5: Compute loss and optimize parameters using standard gradient descent [G]
    loss = 0.8 * l1_loss(rendered, video_frame) + 0.2 * (1 - ssim_loss(rendered, video_frame))
    update_parameters(gaussians, loss)
```
**Parameters:**
*   Learning rate and densification thresholds follow standard 3D Gaussian Splatting configurations [G].
**Edge Cases:**
*   **Unbalanced Aggregation:** Densification and splitting operations can cause unbalanced aggregation of Gaussians, requiring surface-guided re-initialization strategies to ensure Gaussians fit the input video well [S1].

## Operating characteristics
*   **Time Complexity:** Real-time novel animation is supported [S1].
*   **Memory Complexity:** Proportional to the number of Gaussians embedded on the mesh [G].
*   **Strengths:** Monocular video input; leverages SMPL-X priors for realistic human structure [S2, unofficial].
*   **Limitations:** Potential issues with Gaussian aggregation if densification is not managed [S1].
*   **When to use:** When reconstructing dynamic human avatars from monocular video with a need for real-time animation and realistic body structure [S2, unofficial].

## Background
GoMAvatar is listed among methods using the SMPL-X rig, specifically noted for being a monocular video method coupled with a mesh [S2, unofficial]. It addresses the limitations of earlier SMPL-driven methods by embedding Gaussians directly onto the canonical mesh using barycentric coordinates and normal displacements, providing a structured approach to dynamic human modeling [S1].

## Subtopics

### Gaussian Avatar
Uses SMPL as a prior with pose features predicting Gaussian parameters via a feed-forward network [1479-gaussian-avatar.md]. Sets it apart by using a feed-forward network instead of mesh embedding [G]. Choose when pose features are sufficient and mesh coupling is not required [G]. [1479-gaussian-avatar.md]

### HUGS
The first SMPL-driven body Gaussian Splatting method [S2, unofficial]. Sets it apart by using the SMPL rig instead of SMPL-X [S2, unofficial]. Choose for early SMPL-based body reconstruction [G]. [S2, unofficial]

### 3DGS-Avatar
Uses SMPL-X with per-Gaussian deformation MLPs [S2, unofficial]. Sets it apart by learning deformation per Gaussian rather than using barycentric/normal displacement [G]. Choose when MLP-based deformation is preferred over mesh embedding [G]. [S2, unofficial]

### AnimatableGaussians
Uses SMPL-X with explicit pose-conditioned offsets [S2, unofficial]. Sets it apart by applying explicit offsets rather than mesh-coupled deformation [G]. Choose when explicit pose conditioning is needed [G]. [S2, unofficial]

### SplattingAvatar
Embeds Gaussians in mesh tangent space [S2, unofficial]. Sets it apart by using a local tangent coordinate system instead of canonical barycentric coordinates [G]. Choose when tangent-space embedding is preferred [G]. [S2, unofficial]

## Sources
[S1] Recent advances in 3D Gaussian splatting, https://doi.org/10.1007/s41095-024-0436-y, fetched 2026-10-26
[S2] Gaussian Splatting — All Variants Cheat Sheet, https://www.chengjianglong.com/ml/3D-Gaussian_Splatting_SOTA_Updated.html, fetched 2026-10-27 (unofficial)
