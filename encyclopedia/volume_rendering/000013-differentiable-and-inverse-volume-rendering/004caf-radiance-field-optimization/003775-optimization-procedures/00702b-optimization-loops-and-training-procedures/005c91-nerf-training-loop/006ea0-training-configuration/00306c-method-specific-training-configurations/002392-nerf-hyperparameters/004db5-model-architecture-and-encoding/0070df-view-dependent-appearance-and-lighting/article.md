# View-Dependent Appearance and Lighting

Also called: View-dependent color, View-dependent radiance, View-dependent shading

## Overview
This method covers architectural modifications to the NeRF color prediction branch to handle view-dependent effects, often by removing the view direction to prevent spurious correlations [S1, unofficial]. It addresses the limitation of view-independent NeRFs that bake shading and shadows into observed color, resulting in non-relightable assets [S1, 16200, 18647, unofficial]. It sets itself apart from standard NeRFs by explicitly decomposing radiance into view-independent material properties and view-dependent illumination components, whereas siblings like [UrbanIR](16200-urbanir.md) or [SAMURAI](18647-samurai.md) apply this decomposition to specific domains with distinct optimization strategies [S1, 16200, 18647, unofficial].

## Shared principles
The canonical architecture extends the dual-branch MLP by modifying the color prediction branch to account for viewing direction $\mathbf{d}$ [S1, 18457, unofficial]. While the original NeRF predicts color $\mathbf{c}$ directly from position $\mathbf{x}$ and direction $\mathbf{d}$ [S1, 18457, unofficial], view-dependent appearance methods typically modify this branch to prevent spurious correlations and dataset bias [S1, unofficial]. Common mechanisms include:
1. **View Direction Removal:** Removing $\mathbf{d}$ from the color prediction branch entirely to improve synthesis consistency when training data is limited [S1, unofficial].
2. **Radiance Decomposition:** Predicting view-independent material properties (e.g., albedo, BRDF parameters) from the position feature vector $\mathbf{f}$, and view-dependent illumination or reflection from $\mathbf{f}$ combined with $\gamma(\mathbf{d})$ [16200, 18647].
3. **Late Viewing Direction Conditioning:** Fusing $\gamma(\mathbf{d})$ only in the final layer of the color MLP to prevent the network from bypassing scene geometry to learn a direct mapping from $\mathbf{d}$ to color, which causes erroneous camera poses and geometry estimation [S2].

All methods build on the hierarchical positional encoding and dual-branch MLP structure defined in [Model Architecture and Encoding](13550-model-architecture-and-encoding.md).

> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import torch
import torch.nn as nn

def predict_color(feature_vector, view_direction_encoding, use_late_conditioning=False, decompose=False):
    """
    Predicts view-dependent color based on shared principles.
    feature_vector: latent features from position encoding.
    view_direction_encoding: hierarchical positional encoding of viewing direction.
    use_late_conditioning: if True, fuses direction only in the final layer.
    decompose: if True, splits prediction into view-independent and view-dependent components.
    """
    if decompose:
        # Predict view-independent base color
        base_color = nn.Linear(feature_vector.shape[1], 3)(feature_vector)
        # Predict view-dependent modulation
        modulation = nn.Linear(feature_vector.shape[1] + view_direction_encoding.shape[1], 3)(
            torch.cat([feature_vector, view_direction_encoding], dim=-1)
        )
        color = base_color * modulation
    elif use_late_conditioning:
        # Process features through intermediate layers without direction
        hidden = nn.ReLU()(nn.Linear(feature_vector.shape[1], 128)(feature_vector)))
        # Fuse direction only in the final layer
        final_input = torch.cat([hidden, view_direction_encoding], dim=-1)
        color = nn.Linear(final_input.shape[1], 3)(final_input)
    else:
        # Standard NeRF: concatenate and predict
        color = nn.Linear(feature_vector.shape[1] + view_direction_encoding.shape[1], 3)(
            torch.cat([feature_vector, view_direction_encoding], dim=-1)
        )
    return color
```

## Subtopics

### [UrbanIR](16200-urbanir.md)
UrbanIR is a method for inverse rendering of large-scale urban scenes from a single monocular video under single illumination, inferring shape, albedo, visibility, and sun/sky illumination to enable relighting and night simulation. It differs from standard NeRFs by learning intrinsic attributes independent of lighting, solving the problem where standard NeRFs bake shading and shadows into observed color, making them non-relightable. Chosen when relighting urban scenes from limited video input is required.

### [See-NeRF](18115-see-nerf.md)
See-NeRF is a unified sensor-physics grounded NeRF framework for sharp High Dynamic Range (HDR) novel view synthesis from single-exposure blurry Low Dynamic Range (LDR) images and corresponding event data. It solves the problem of suboptimal HDR and deblurring results caused by sensor-physics mismatches, where traditional methods ignore the non-linear camera response and temporal integration processes. Chosen for HDR/deblurring tasks with event camera data.

### [REF2-NeRF](18124-ref2-nerf.md)
REF2-NeRF is a neural radiance field method designed to accurately model scenes containing transparent objects, specifically glass cases with multiple reflective and refractive surfaces. It solves the problem of spurious correlations and dataset bias in standard NeRF by decomposing the scene into view-independent (direct light/refraction geometry) and view-dependent (reflection) components using two independent MLPs. Chosen for synthesizing transparent/refractive environments.

### [Unsupervised Decomposition and Enhancement in NeRF](18127-unsupervised-decomposition-and-enhancement-in-nerf.md)
This method decomposes the view-dependent color in a Neural Radiance Field (NeRF) into a view-dependent lighting component and a view-independent reciprocal color basis, then enhances the lighting component without ground truth supervision to correct low-light conditions and color distortions. It differs from standard NeRF by explicitly separating illumination from material properties and applying a neural enhancement function to the illumination, constrained by gray-world priors and smoothness losses. Chosen for low-light novel view synthesis without ground truth.

### [SAMURAI](18647-samurai.md)
SAMURAI is a joint optimization framework that estimates 3D shape, BRDF material properties, per-image illumination, camera poses, and camera intrinsics from unconstrained in-the-wild image collections with varying backgrounds and illuminations. It distinguishes itself from sibling methods by explicitly decomposing radiance into reflectance and illumination, enabling relightable assets, and by employing a camera multiplex strategy to handle extremely coarse pose initialization without relying on inter-image correspondences. Chosen for inverse rendering of arbitrary objects under varying illumination.

### Late Viewing Direction Conditioning
A design choice to fuse the viewing direction only in the last layer of the color MLP [S2]. This prevents the optimization from bypassing the neural voxel to learn a direct mapping from viewing direction to output sample color, which leads to erroneous camera poses and geometry [S2]. Chosen when reconstructing geometry and camera poses simultaneously to avoid photometric loss minimization via MLP bypass [S2].

### NeRFactor
A method that starts with a pre-trained NeRF model to recover a relightable model by simplifying the pre-trained NeRF’s volumetric geometry into a surface model [S3, unofficial]. It optimizes MLPs to represent light source visibility and surface normals at any point on the surface, and optimizes a representation of the environment lighting and the BRDF at any surface point [S3, unofficial]. Chosen for efficient relightable rendering where volumetric geometry can be approximated as a single surface [S3, unofficial].

## Background
Predicting colors with a view direction condition was suggested by the original NeRF for modeling view-dependent effects and was by default applied in most follow-up works (Chan et al., 2021; Niemeyer & Geiger, 2021b) [S1, unofficial]. However, this design gives the model additional freedom to capture spurious correlations and dataset bias, especially with single-view targets [S1, unofficial]. Consequently, some methods remove the view direction in color prediction to improve synthesis consistency [S1, unofficial].

## Sources
[S1] StyleNeRF: A Style-based 3D-Aware Generator for High-resolution Image Synthesis, https://doi.org/10.48550/arxiv.2110.08985, fetched 2026-10-26 (unofficial)
[S2] Robust Dynamic Radiance Fields, https://doi.org/10.1109/cvpr52729.2023.00010, fetched 2026-10-26
[S3] Advances in Neural Rendering, https://doi.org/10.48550/arxiv.2111.05849, fetched 2026-10-26 (unofficial)
