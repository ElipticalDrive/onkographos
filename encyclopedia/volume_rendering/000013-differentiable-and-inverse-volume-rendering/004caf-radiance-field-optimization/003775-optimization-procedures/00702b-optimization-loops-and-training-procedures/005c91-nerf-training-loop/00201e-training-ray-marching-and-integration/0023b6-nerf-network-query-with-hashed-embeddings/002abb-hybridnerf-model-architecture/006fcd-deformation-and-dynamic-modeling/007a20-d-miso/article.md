# D-MiSo
Also called: Motion-aware optimization with sparse control trajectories
## Overview
D-MiSo is a motion-aware optimization method using sparse control trajectories for dynamic scene reconstruction [S1, unofficial]. It decouples scene deformation into a general transformation handled by CoreGaussians and local modifications handled by Sub-Gaussians, controlled via Triangle Soup [S2, unofficial]. It distinguishes itself from sibling methods like [Dynamic NeRF](21867-dynamic-nerf.md) by utilizing a hierarchical Gaussian structure rather than implicit neural deformation fields or dense flow fields [G].
## How it works
### Inputs and Outputs
Inputs and outputs follow the parent framework [Deformation and Dynamic Modeling](21915-deformation-and-dynamic-modeling.md) [G]. Specific input and output formats are Not given in the sources [G].

### Data Structures
The method divides the 3D Gaussian representation into two types: CoreGaussians, which act as control points for the general transformation, and Sub-Gaussians, which contribute more to rendering and local modification [S2, unofficial]. Each Sub-Gaussian is attached to a specific CoreGaussian [S2, unofficial].

### Steps
1. Divide the 3D Gaussians into CoreGaussians and Sub-Gaussians [S2, unofficial].
2. Use two separate MLPs to predict deformations: one for the general deformation of CoreGaussians, and another for the local deformation of Sub-Gaussians attached to their respective CoreGaussians [S2, unofficial].
3. Apply predicted deformations to update Gaussian positions and attributes for rendering at time $t$ [G].
4. Optimize parameters using photometric loss [G].

### Pseudocode
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def predict_general_deformation(core_gaussians, time_t):
    # Two separate MLPs are used; architecture details not specified [S2, unofficial]
    # Input: CoreGaussian attributes and normalized time
    # Output: General deformation offsets for each CoreGaussian
    return core_deformations

def predict_local_deformation(sub_gaussians, time_t, attached_core_gaussians):
    # Input: SubGaussian attributes, normalized time, and attached CoreGaussian state
    # Output: Local deformation offsets for each Sub-Gaussian
    return sub_deformations

def apply_deformation(gaussians, deformations):
    # Update Gaussian positions using predicted offsets
    return [g.position + d for g, d in zip(gaussians, deformations)]

def d_miso_render(core_gaussians, sub_gaussians, camera_pose, time_t):
    # 1. Predict general deformation for CoreGaussians
    core_deformations = predict_general_deformation(core_gaussians, time_t)
    deformed_cores = apply_deformation(core_gaussians, core_deformations)

    # 2. Predict local deformation for Sub-Gaussians
    sub_deformations = predict_local_deformation(sub_gaussians, time_t, deformed_cores)
    deformed_subs = apply_deformation(sub_gaussians, sub_deformations)

    # 3. Render using standard 3D Gaussian Splatting rasterization [G]
    return standard_3dgs_rasterize(deformed_cores, deformed_subs, camera_pose)
```

### Parameters
*   **MLP Architecture:** Not given in the sources [G].
*   **Time Normalization:** Not given in the sources [G].

### Edge Cases and Pitfalls
*   **Attachment:** The exact attachment mechanism between Sub-Gaussians and CoreGaussians is Not given in the sources [G].
*   **Sparse Control:** The required density and distribution of CoreGaussians are Not given in the sources [G].
*   **Temporal Consistency:** Auxiliary losses for temporal consistency are Not specified in the sources [G].

## Subtopics

### Triangle Soup
D-MiSo leverages Triangle Soup to control CoreGaussians, which act as control points for the general transformation of the scene [S2, unofficial].

### CoreGaussians vs. Sub-Gaussians
CoreGaussians encompass Sub-Gaussians and control the general transformation, while Sub-Gaussians contribute more significantly to rendering and local modification [S2, unofficial].

## Operating characteristics
*   **Time Complexity:** Not given in the sources [G].
*   **Memory Complexity:** Not given in the sources [G].
*   **Strengths:** Decouples global and local motion via hierarchical Gaussian structure [S2, unofficial].
*   **Limitations:** Relies on sparse control trajectories; detailed performance metrics are Not given in the sources [G].
*   **When to use:** Dynamic scene reconstruction requiring separate handling of global and local motion [S2, unofficial].
*   **When not to use:** Not given in the sources [G].

## Background
D-MiSo is a motion-aware optimization method using sparse control trajectories [S1, unofficial]. It utilizes Triangle Soup to control CoreGaussians and Sub-Gaussians for dynamic scene reconstruction [S2, unofficial].

## Sources
[S1] Gaussian Splatting — All Variants Cheat Sheet, https://www.chengjianglong.com/ml/3D-Gaussian_Splatting_SOTA_Updated.html, fetched 2026-10-27 (unofficial)
[S2] Dynamic Scene Reconstruction: Recent Advance in Real-time Rendering and Streaming, https://doi.org/10.48550/arXiv.2503.08166, fetched 2026-10-29 (unofficial)
