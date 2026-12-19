# Gaussian Avatars

Also called: FLAME Gaussian Splatting, PSAvatar, PSAvatar / Relightable Avatar, Relightable Avatar

## Overview
Gaussian Avatars reconstructs and animates photorealistic head avatars by binding 3D Gaussians to the explicit topology of a parametric face model (FLAME) [S1][S3, unofficial]. Unlike sibling methods that predict Gaussian parameters via pose/expression-conditioned MLPs (e.g., [GaussianShader](1470-gaussianshader.md) or [Gaussian Avatar Reconstruction](1575-gaussian-avatar-reconstruction.md)), Gaussian Avatars associates each FLAME triangle with a Gaussian and constrains it to remain within that triangle, optimizing ellipsoid parameters directly on the mesh surface [S1][S3, unofficial].

## How it works
**Inputs:** Multi-view video of a subject; FLAME head model fitted to the subject (e.g., via MICA or DECA) [S2, S4, unofficial].
**Outputs:** A set of 3D Gaussians, each associated with a FLAME triangle, capable of rendering novel views and expressions [S1].

**Data Structures:**
1.  **FLAME Mesh:** A parametric head model with $N$ triangles [S1].
2.  **Gaussian Set:** $N$ Gaussians, one per triangle [S1]. Each Gaussian $g_i$ is defined by:
    *   Position $\mathbf{p}_i$: Constrained to lie within triangle $t_i$ [G].
    *   Rotation $\mathbf{R}_i$: Orientation of the ellipsoid [G].
    *   Scale $\mathbf{s}_i$: Dimensions of the ellipsoid [G].
    *   Opacity $\alpha_i$: Visibility [G].
    *   Color $\mathbf{c}_i$: Diffuse/albedo color [G].

**Steps:**
1.  **Initialization:** Fit a FLAME head model to the input video frames [S4, unofficial].
2.  **Binding:** Associate each triangle $t_i$ of the mesh with a Gaussian $g_i$ [S1]. Bind the Gaussians onto the explicit mesh [S4, unofficial].
3.  **Optimization:** Optimize the parameters of the Gaussian ellipsoids ($\mathbf{p}_i, \mathbf{R}_i, \mathbf{s}_i, \alpha_i, \mathbf{c}_i$) using standard 3D Gaussian Splatting rendering loss against input views [S4, unofficial].
4.  **Constraining:** During optimization, enforce that each Gaussian remains within the bounds of its corresponding triangle [S1][S3, unofficial].
5.  **Deformation:** For novel expressions or poses, the FLAME model deforms the mesh vertices. The associated Gaussians deform accordingly while maintaining their constraint to the triangle [S1].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import numpy as np
import math

class Gaussian:
    def __init__(self, p, R, s, alpha, c):
        self.p = np.array(p, dtype=np.float32)
        self.R = np.array(R, dtype=np.float32)
        self.s = np.array(s, dtype=np.float32)
        self.alpha = alpha
        self.c = np.array(c, dtype=np.float32)

def compute_triangle_normal(v0, v1, v2):
    n = np.cross(v1 - v0, v2 - v0)
    return n / np.linalg.norm(n)

def build_rotation_from_normal(n):
    v = np.array([0.0, 0.0, 1.0])
    if abs(np.dot(n, v)) > 0.999:
        v = np.array([1.0, 0.0, 0.0])
    w = np.cross(n, v)
    s = np.linalg.norm(w)
    if s < 1e-8:
        return np.eye(3)
    w /= s
    K = np.array([[0, -w[2], w[1]], [w[2], 0, -w[0]], [-w[1], w[0], 0]])
    return np.eye(3) + K + np.dot(K, K) * (1.0 / (1.0 + np.dot(n, n)))

def project_to_triangle(p, v0, v1, v2):
    e1 = v1 - v0
    e2 = v2 - v0
    d = p - v0
    q1 = np.dot(e1, e1)
    q2 = np.dot(e1, e2)
    q3 = np.dot(e2, e2)
    denom = q1 * q3 - q2 * q2
    u = (q3 * np.dot(d, e1) - q2 * np.dot(d, e2)) / denom
    v = (q1 * np.dot(d, e2) - q2 * np.dot(d, e1)) / denom
    u = max(0.0, min(1.0, u))
    v = max(0.0, min(1.0, v))
    if u + v > 1.0:
        u = max(0.0, 1.0 - v)
    return v0 + u * e1 + v * e2

def train(video_frames, flame_mesh):
    gaussians = []
    for tri in flame_mesh.triangles:
        v0, v1, v2 = tri.vertices
        centroid = (v0 + v1 + v2) / 3.0
        normal = compute_triangle_normal(v0, v1, v2)
        R = build_rotation_from_normal(normal)
        area = 0.5 * np.linalg.norm(np.cross(v1 - v0, v2 - v0))
        scale = np.array([math.sqrt(area), math.sqrt(area), 1.0])
        color = tri.mean_color()
        gaussians.append(Gaussian(centroid, R, scale, 1.0, color))

    for iteration in range(10000):
        cam = sample_camera_pose(video_frames, iteration)
        img = render(gaussians, cam)  # Standard 3DGS rasterization and alpha blending
        gt = video_frames[cam.frame_id]
        loss = compute_loss(img, gt)  # MSE + LPIPS
        # Standard 3DGS gradient update and adaptive densification
        gaussians = optimize_gaussians(gaussians, loss)
        # Constrain positions to triangle bounds
        for g, tri in zip(gaussians, flame_mesh.triangles):
            g.p = project_to_triangle(g.p, *tri.vertices)
    return gaussians

def deform_gaussians(gaussians, new_flame_mesh):
    for g, tri in zip(gaussians, new_flame_mesh.triangles):
        v0, v1, v2 = tri.vertices
        g.p = project_to_triangle(g.p, v0, v1, v2)
        g.R = build_rotation_from_normal(compute_triangle_normal(v0, v1, v2))
    return gaussians
```

**Parameters:**
*   Learning rate: Standard 3DGS values [G].
*   FLAME model: Head/bust version [S1].

**Edge Cases:**
*   **Glasses/Hair:** The method can capture complicated volumetric objects (e.g., glasses) if they are part of the mesh topology or binding [S4, unofficial].
*   **Precision:** Constrained optimization may lead to suboptimal ellipsoid shapes if the triangle is highly distorted [G].

## Subtopics

### [Head Avatar Modeling](11813-head-avatar-modeling.md)
Combines FLAME with deformable 3D Gaussians for head avatars, solving disentanglement of rigid poses and non-rigid movements. Chosen when precise topological control is needed.

## Operating characteristics
*   **Time Complexity:** Training time is comparable to standard 3DGS but constrained by mesh topology updates [G].
*   **Memory Complexity:** $O(N)$ where $N$ is the number of triangles in the FLAME mesh [S1].
*   **Performance:** Real-time rendering speeds achievable (e.g., 300 FPS with optimizations) [S4, unofficial].
*   **Strengths:** Topological consistency, riggability, high-fidelity facial geometry [S1][S4, unofficial].
*   **Limitations:** Limited to head/bust; requires FLAME fitting [S1].
*   **When to use:** Head avatars requiring expression control and relighting [S2, unofficial].
*   **When not to use:** Full-body avatars or non-parametric objects [S1].

## Background
Gaussian Avatars was introduced by Wu et al. [S4, unofficial] as an extension of 3D Gaussian Splatting to head avatars. It leverages the FLAME parametric face model to provide geometric priors [S4, unofficial]. The method addresses challenges in dynamic Gaussian optimization and relighting [S1].

## Sources
[S1] From Volume Rendering to 3D Gaussian Splatting: Theory and Applications, https://doi.org/10.1109/sibgrapi67909.2025.11223276, fetched 2026-10-26
[S2] Gaussian Splatting — All Variants Cheat Sheet, https://www.chengjianglong.com/ml/3D-Gaussian_Splatting_SOTA_Updated.html, fetched 2026-10-27 (unofficial)
[S3] From Volume Rendering to 3D Gaussian Splatting, https://www.visgraf.impa.br/Data/RefBib/PS_PDF/tutorial-sib2025/tutorial-sib2025.pdf, fetched 2026-10-28 (unofficial)
[S4] PDF Recent advances in 3D Gaussian splatting - Springer, https://link.springer.com/content/pdf/10.1007/s41095-024-0436-y.pdf, fetched 2026-10-29 (unofficial)
