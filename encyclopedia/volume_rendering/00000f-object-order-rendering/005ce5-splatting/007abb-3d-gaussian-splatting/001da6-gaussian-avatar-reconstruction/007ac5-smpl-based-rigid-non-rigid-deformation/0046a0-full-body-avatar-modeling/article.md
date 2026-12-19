# Full-body Avatar Modeling

Also called: Hybrid Deformation Strategy for 3D Gaussians

## Overview
Full-body Avatar Modeling anchors 3D Gaussians in a canonical space and deforms them via parametric body models (e.g., SMPL) or cage-based rigging to model dynamic human motions [S1]. It solves the problem of animating static Gaussian representations by transforming points from a canonical space to an observation (posed) space [G]. Unlike methods that rely on pose blend shapes or template vertex deformation, this approach employs a hybrid deformation strategy: linear blend skinning handles rigid skeletal transformations, while pose-conditioned deformation fields account for secondary non-rigid effects [S1].

## How it works
**Inputs:**
*   Canonical 3D Gaussians $\mathcal{G}_{can}$, each defined by position $\mathbf{p}_i$, covariance $\Sigma_i$, opacity $\alpha_i$, and spherical harmonic coefficients $\mathbf{c}_i$ [G].
*   Parametric body model parameters: pose $\theta$ [S1].
*   Skinning weights $w_{i,j}$ for each Gaussian $i$ and bone $j$ [G].

**Outputs:**
*   Deformed Gaussian attributes ready for differentiable rasterization [S1].

**Data Structures:**
*   **Gaussian Attributes:** Stored in flat arrays or structures of arrays (SoA) for cache efficiency [G]. Each Gaussian $i$ stores:
    *   $\mathbf{p}_i \in \mathbb{R}^3$: Canonical position [G].
    *   $\Sigma_i \in \mathbb{R}^{3 \times 3}$: Covariance matrix (often stored as 6 unique elements or quaternion/rotation + scale) [G].
    *   $\alpha_i \in \mathbb{R}$: Opacity [G].
    *   $\mathbf{c}_i$: SH coefficients [G].
*   **Skinning Weights:** $W \in \mathbb{R}^{N \times N_{bones}}$, where $N$ is the number of Gaussians [G].

**Steps:**
1.  **Rigid Deformation (LBS):** For each Gaussian $i$, compute the rigidly deformed position $\mathbf{p}_{rigid}$ using Linear Blend Skinning [S1]:
    $$ \mathbf{p}_{rigid} = \sum_{j=1}^{N_{bones}} w_{i,j} \mathbf{T}_j(\theta) \mathbf{p}_i $$
    where $\mathbf{T}_j(\theta)$ is the transformation matrix of bone $j$ in pose $\theta$ [G].
2.  **Non-Rigid Deformation:** Apply a pose-conditioned deformation field to capture non-rigid effects (e.g., muscle jiggles, clothing deformation) [S1]. This is implemented as a residual offset $\Delta \mathbf{p}$ predicted by a network conditioned on pose $\theta$ and canonical position $\mathbf{p}_i$:
    $$ \Delta \mathbf{p} = f_{deform}(\mathbf{p}_i, \theta) $$
    The final deformed position is:
    $$ \mathbf{p}'_i = \mathbf{p}_{rigid} + \Delta \mathbf{p} $$
    [S1].
3.  **Covariance Update:** Transform the covariance matrix $\Sigma_i$ using the Jacobian $J$ of the deformation map with respect to the canonical position [G]:
    $$ \Sigma'_i = J \Sigma_i J^T + \sigma^2 I $$
    where $J = \frac{\partial \mathbf{p}'_i}{\partial \mathbf{p}_i}$ includes contributions from both LBS and the non-rigid deformation network [G]. $\sigma^2 I$ is a small regularization term to ensure positive definiteness [G].
4.  **Differentiable Rendering:** Render the deformed Gaussians $\mathcal{G}'$ using differentiable 3D Gaussian Splatting [S1]. Gradients are backpropagated from the rendered image to the Gaussian parameters and network weights [G].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import numpy as np

def full_body_avatar_modeling(canonical_gaussians, smpl_model, pose, skinning_weights, deform_network):
    # canonical_gaussians: list of dicts with 'p', 'sigma', 'alpha', 'c'
    # smpl_model: object with method get_bone_transforms(pose) -> list of 4x4 matrices
    # pose: array of pose parameters theta
    # skinning_weights: 2D array W[N, N_bones]
    # deform_network: callable f(p, theta) -> 3D vector

    N = len(canonical_gaussians)
    bone_transforms = smpl_model.get_bone_transforms(pose)
    N_bones = len(bone_transforms)
    deformed_gaussians = []

    for i in range(N):
        g = canonical_gaussians[i]
        p_can = np.array(g['p'])
        sigma_can = np.array(g['sigma'])

        # 1. Rigid Deformation (LBS)
        p_rigid = np.zeros(3)
        for j in range(N_bones):
            w_ij = skinning_weights[i, j]
            T_j = bone_transforms[j]
            p_rigid += w_ij * (T_j @ p_can)

        # 2. Non-Rigid Deformation
        delta_p = deform_network(p_can, pose)
        p_deformed = p_rigid + delta_p

        # 3. Covariance Update
        # Jacobian J of deformation map w.r.t canonical position [G]
        # Computed via automatic differentiation or analytical derivation
        J = np.zeros((3, 3))
        eps = 1e-5
        for k in range(3):
            p_plus = p_can.copy()
            p_plus[k] += eps
            p_rigid_plus = np.zeros(3)
            for j in range(N_bones):
                p_rigid_plus += skinning_weights[i, j] * (bone_transforms[j] @ p_plus)
            delta_plus = deform_network(p_plus, pose)
            J[:, k] = (p_rigid_plus + delta_plus - p_deformed) / eps
        sigma_deformed = J @ sigma_can @ J.T
        sigma_deformed += 1e-6 * np.eye(3)

        deformed_gaussians.append({
            'p': p_deformed,
            'sigma': sigma_deformed,
            'alpha': g['alpha'],
            'c': g['c']
        })

    # 4. Differentiable Rendering: project deformed Gaussians to 2D, sort by depth,
    #   splat to screen using alpha compositing, and backpropagate gradients [S1, G]
    return deformed_gaussians
```

## Subtopics

### [Linear Blend Skinning for Gaussian Splatting](16258-linear-blend-skinning-for-gaussian-splatting.md)
Applies LBS to canonical 3D Gaussians using precomputed rigid joint transformations and learnable per-Gaussian skinning weights. It avoids pose blend shapes and template vertex deformation, relying instead on an MLP for pose-dependent deformations if necessary.

## Operating characteristics
*   **Time Complexity:** Rendering is $O(N)$ where $N$ is the number of Gaussians, similar to standard 3DGS [G]. Deformation computation is $O(N \cdot N_{bones})$ for LBS plus $O(N)$ for the deformation network [G].
*   **Memory Complexity:** Requires storing skinning weights $W \in \mathbb{R}^{N \times N_{bones}}$ and the deformation network parameters [G].
*   **Strengths:** Enables fast training and rendering of dynamic avatars; handles complex non-rigid deformations via hybrid strategy [S1].
*   **Limitations:** Quality depends on the accuracy of skinning weights and the deformation field; may struggle with extreme poses if not properly regularized [G].

## Background
Full-body avatar modeling with 3D Gaussians has emerged as a powerful tool for avatar reconstruction, primarily advancing along two directions: full-body modeling and head-centric modeling [S1]. For full-body avatars, current methods typically anchor 3D Gaussians in a canonical space and deform them via parametric body models or cage-based rigging to model dynamic motions [S1]. These approaches adopt a hybrid deformation strategy: linear blend skinning handles rigid skeletal transformations such as joint rotations, while pose-conditioned deformation fields account for secondary non-rigid effects like muscle jiggles [S1].

## Sources
[S1] A Survey on 3D Gaussian Splatting, https://doi.org/10.1145/3807511, fetched 2026-10-27
