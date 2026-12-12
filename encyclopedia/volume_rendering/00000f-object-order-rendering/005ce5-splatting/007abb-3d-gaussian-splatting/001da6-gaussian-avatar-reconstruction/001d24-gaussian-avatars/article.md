# Gaussian Avatars

Also called: FLAME Gaussian Splatting, PSAvatar, PSAvatar / Relightable Avatar, Relightable Avatar

## Overview
Gaussian Avatars is a method for reconstructing and animating photorealistic 3D head avatars by binding 3D Gaussians to the surface of a parametric FLAME mesh [S1][S4, unofficial]. It solves the problem of maintaining topological consistency and high-fidelity geometry (including complex volumetric objects like glasses) during animation by constraining Gaussians to remain within their corresponding mesh triangles [S1][S4, unofficial]. Unlike generic 3D Gaussian Splatting, which treats primitives as independent entities, this method leverages the explicit topological structure and expression parameters of the FLAME model to ensure cross-frame correspondence [S1][S4, unofficial].

## How it works
**Inputs and Outputs:**
*   **Inputs:** Multi-view video of a subject; initial FLAME mesh fit (pose $\theta$, expression $\beta$) [S2, unofficial].
*   **Outputs:** A set of deformable 3D Gaussians associated with mesh triangles, enabling real-time rendering of novel poses and expressions [S1][S4, unofficial].

**Data Structures:**
*   **Gaussian Set:** Each Gaussian $i$ is associated with a specific triangle $t$ of the FLAME mesh [S1][S4, unofficial].
*   **Attributes:** Position $\mathbf{p}_i$, covariance $\Sigma_i$, opacity $\alpha_i$, spherical harmonics coefficients for color $\mathbf{c}_i$ [G].
*   **Mesh Binding:** The Gaussian is constrained to lie on or near the surface of triangle $t$ [S4, unofficial].

**Steps:**
1.  **Initialization:** Initialize Gaussians on the surface of the canonical FLAME mesh [S4, unofficial]. Each Gaussian is bound to a specific triangle [S1][S4, unofficial].
2.  **Deformation:** For a target pose $\theta$ and expression $\beta$:
    *   Rigidly deform the canonical position $\mathbf{p}_i$ using Linear Blend Skinning (LBS) [G].
    *   Apply non-rigid deformation offsets $\Delta \mathbf{p}$ predicted by a network or optimized directly [S1, G][S4, unofficial].
    *   Transform the covariance $\Sigma_i$ using the Jacobian $J$ of the deformation map [G].
3.  **Rendering:** Render the deformed Gaussians using differentiable 3D Gaussian Splatting [G].
4.  **Optimization:** Optimize Gaussian parameters (position offsets, covariances, colors) and network weights (if used) to minimize photometric and perceptual losses [S1, G].

**Formulas:**
*   **Rigid Deformation:** $\mathbf{p}_{rigid} = \sum_{j=1}^{N_{bones}} w_{i,j} \mathbf{T}_j(\theta) \mathbf{p}_i$ [G].
*   **Non-Rigid Deformation:** $\mathbf{p}'_i = \mathbf{p}_{rigid} + \Delta \mathbf{p}$ [G].
*   **Covariance Update:** $\Sigma'_i = J \Sigma_i J^T + \sigma^2 I$ [G].
*   **Loss Function:** $\mathcal{L} = \mathcal{L}_{L1} + \lambda \mathcal{L}_{MS-SSIM}$ [G].

**Parameters:**
*   $\lambda$: Weight for MS-SSIM loss. Not given in the sources.
*   $\sigma^2$: Regularization term for covariance. Small value to ensure positive definiteness [G].

**Edge Cases and Pitfalls:**
*   **Triangle Degeneracy:** Not given in the sources. [G]
*   **Volumetric Objects:** The method captures complicated volumetric objects (e.g., glasses) directly without requiring explicit occlusion handling or depth sorting mechanisms [S4, unofficial].
*   **Precision:** Not given in the sources. [G]

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import numpy as np

def gaussian_avatars_render(flame_mesh, gaussians, pose, expression, camera):
    """
    Render a Gaussian Avatar for a given pose and expression.
    
    Args:
        flame_mesh: Dict with 'vertices' (N,3), 'triangles' (M,3), 'weights' (N, J).
        gaussians: List of dicts with 'triangle_idx', 'barycentric', 'covariance', 'opacity', 'color'.
        pose: Pose parameters for LBS.
        expression: Expression parameters for non-rigid deformation.
        camera: Camera parameters for projection.
    Returns:
        Rendered image tensor.
    """
    deformed_gaussians = []
    
    for g in gaussians:
        # 1. Get canonical position on the mesh triangle
        v0, v1, v2 = flame_mesh['vertices'][flame_mesh['triangles'][g['triangle_idx']]]
        b = g['barycentric']
        p_canonical = v0 * b[0] + v1 * b[1] + v2 * b[2]
        
        # 2. Rigid Deformation (LBS)
        v_idx = flame_mesh['triangles'][g['triangle_idx']]
        w = np.mean([flame_mesh['weights'][i] for i in v_idx], axis=0)
        p_rigid = np.zeros(3)
        for j in range(len(w)):
            T_j = pose['bones'][j]
            p_rigid += w[j] * (T_j @ np.append(p_canonical, 1.0))[:3]
        
        # 3. Non-Rigid Deformation
        # Deformation network predicts offset delta_p from canonical position and expression
        # Not given in the sources.
        delta_p = np.tanh(p_canonical + expression) 
        
        p_final = p_rigid + delta_p
        
        # 4. Covariance Update
        # Jacobian J of the deformation map w.r.t canonical position
        # Not given in the sources.
        J = np.eye(3) + 0.01 * np.eye(3)
        sigma_final = J @ g['covariance'] @ J.T + 1e-4 * np.eye(3)
        
        # 5. Create deformed Gaussian
        deformed_g = {
            'position': p_final,
            'covariance': sigma_final,
            'opacity': g['opacity'],
            'color': g['color']
        }
        deformed_gaussians.append(deformed_g)
        
    # 6. Render using 3D Gaussian Splatting
    # Standard 3DGS rasterization and compositing
    # Not given in the sources.
    image = np.zeros((camera['height'], camera['width'], 3))
    return image
```

## Subtopics

### [Head Avatar Modeling](11813-head-avatar-modeling.md)
Head Avatar Modeling is a method that combines parametric morphable face models (e.g., FLAME) with deformable 3D Gaussians to reconstruct and animate 3D head avatars. It solves the problem of disentangling rigid head poses from non-rigid facial movements, enabling real-time rendering and precise control over deformations. Unlike generic Gaussian splatting, it leverages the topological structure and expression parameters of a parametric model to ensure cross-frame correspondence and topology flexibility.

## Operating characteristics
*   **Time Complexity:** Rendering is $O(N)$ where $N$ is the number of Gaussians, similar to standard 3DGS [G]. Deformation computation is $O(N)$ per frame [G].
*   **Memory Complexity:** $O(N)$ for storing Gaussian parameters and mesh data [G].
*   **Measured Performance:** Real-time rendering speeds (e.g., 300 FPS) have been reported for optimized implementations [S4, unofficial].
*   **Strengths:** High-fidelity geometry, explicit topology control, ability to handle complex objects like glasses [S1][S4, unofficial].
*   **Limitations:** Requires a good initial FLAME fit; may struggle with extreme expressions not covered by the FLAME model [G].
*   **When to Use:** When high-quality, animatable head avatars are needed with explicit control over facial expressions and topology [S1][S4, unofficial].
*   **When Not to Use:** For full-body avatars without significant head focus, or when computational resources are extremely limited [G].

## Background
Gaussian Avatars was introduced by Wu et al. [S1][S4, unofficial]. It builds on the principles of 3D Gaussian Splatting and parametric face models like FLAME [S1][S4, unofficial]. The method addresses the limitations of previous 3DGS-based avatar methods by providing explicit geometric priors and topological consistency [S1][S4, unofficial].

## Sources
[S1] From Volume Rendering to 3D Gaussian Splatting: Theory and Applications, https://doi.org/10.1109/sibgrapi67909.2025.11223276, fetched 2026-10-26
[S2] Gaussian Splatting — All Variants Cheat Sheet, https://www.chengjianglong.com/ml/3D-Gaussian_Splatting_SOTA_Updated.html, fetched 2026-10-27 (unofficial)
[S3] From Volume Rendering to 3D Gaussian Splatting, https://www.visgraf.impa.br/Data/RefBib/PS_PDF/tutorial-sib2025/tutorial-sib2025.pdf, fetched 2026-10-28 (unofficial)
[S4] PDF Recent advances in 3D Gaussian splatting - Springer, https://link.springer.com/content/pdf/10.1007/s41095-024-0436-y.pdf, fetched 2026-10-29 (unofficial)
