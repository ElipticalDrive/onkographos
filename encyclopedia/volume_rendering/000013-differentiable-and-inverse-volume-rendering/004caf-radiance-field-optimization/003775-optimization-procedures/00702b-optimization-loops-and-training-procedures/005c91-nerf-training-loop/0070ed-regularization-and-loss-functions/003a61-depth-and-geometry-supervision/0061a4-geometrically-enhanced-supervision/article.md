# Geometrically Enhanced Supervision

Also called: Feature Splatting Supervision, MVS Feature Loss

## Overview
Geometrically Enhanced Supervision (GES) is a regularization technique for 3D Gaussian Splatting that prevents geometric degradation under sparse views by incorporating off-the-shelf Multi-View Stereo (MVS) features into the optimization process [S1]. It distinguishes itself from standard photometric losses by fixing the sampled color and feature values during training, thereby forcing the network to learn geometry rather than overfitting to appearance [S1].

## How it works
**Inputs and Outputs:**
*   **Inputs:** A set of input images $\{I_i\}_{i=1}^N$, a pre-trained MVS network (specifically CLMVSNet) to extract feature maps, and a set of 3D Gaussian primitives defined by position, opacity, and other attributes [S1].
*   **Outputs:** A rendered feature map $\hat{\mathbf{f}}$ and a scalar loss value $\mathcal{L}_{fea}$ used to update the Gaussian geometry parameters [S1].

**Data Structures:**
*   **Gaussian Primitive:** Each primitive $m$ stores an opacity $\alpha_m$, a feature vector $\mathbf{f}_m$, and a color $\mathbf{c}_m$ [S1]. The feature vector $\mathbf{f}_m$ is initialized from the MVS feature map [S1].
*   **Feature Map:** Extracted from the Feature Pyramid Network (FPN) of CLMVSNet for each input image $I_i$, denoted as $\mathbf{F}_i$ [S1].

**Steps:**
1.  **Feature Extraction:** For each input image $I_i$, extract the corresponding feature map $\mathbf{F}_i$ using the FPN of the CLMVSNet [S1].
2.  **Sampling:** For each 3D Gaussian primitive $m$ with center $\mathbf{p}_{ij}$ (projected from pixel $(i,j)$), sample the RGB color $\mathbf{c}_{ij}$ and MVS feature $\mathbf{f}_{ij}$ from the respective image and feature map using the projection function $\pi(\cdot)$ [S1]:
    $$ \mathbf{f}_{ij} = \mathbf{F}_i(\pi(\mathbf{p}_{ij})), \quad \mathbf{c}_{ij} = I_i(\pi(\mathbf{p}_{ij})) $$
3.  **Freezing Attributes:** Fix the values of $\mathbf{f}_{ij}$ and $\mathbf{c}_{ij}$ for all primitives during optimization [S1]. This prevents the simultaneous learning of appearance and geometry, which causes degradation under sparse views [S1].
4.  **Rendering:** Render the feature map $\hat{\mathbf{f}}$ for a target view by alpha-compositing the fixed features of $M$ Gaussian primitives along each ray [S1]:
    $$ \hat{\mathbf{f}} = \sum_{m=1}^{M} \mathbf{f}_m \cdot \alpha_m \prod_{o=1}^{m-1} (1 - \alpha_o) $$
    where $\alpha_m$ is the opacity of the $m$-th primitive [S1].
5.  **Loss Computation:** Compute the loss using cosine similarity between the sampled feature $\mathbf{f}_{ij}$ and the rendered feature $\hat{\mathbf{f}}_{ij}$ [S1]:
    $$ \mathcal{L}_{fea} = 1 - \frac{\mathbf{f}_{ij} \cdot \hat{\mathbf{f}}_{ij}}{\|\mathbf{f}_{ij}\| \|\hat{\mathbf{f}}_{ij}\|} $$
6.  **Optimization:** Backpropagate $\mathcal{L}_{fea}$ to update the geometry parameters (position, scale, rotation) of the Gaussian primitives [S1].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import math

def project_3d_to_2d(point_3d, K, pose):
    # Standard pinhole camera projection [G]
    cam_x = pose[0][0]*point_3d[0] + pose[0][1]*point_3d[1] + pose[0][2]*point_3d[2] + pose[0][3]
    cam_y = pose[1][0]*point_3d[0] + pose[1][1]*point_3d[1] + pose[1][2]*point_3d[2] + pose[1][3]
    cam_z = pose[2][0]*point_3d[0] + pose[2][1]*point_3d[1] + pose[2][2]*point_3d[2] + pose[2][3]
    u = (K[0][0]*cam_x + K[0][1]*cam_y + K[0][2]) / cam_z
    v = (K[1][0]*cam_x + K[1][1]*cam_y + K[1][2]) / cam_z
    return u, v

def geometrically_enhanced_supervision(input_images, gaussian_primitives, mvs_network, rays, camera_intrinsics, camera_pose):
    # Step 1: Extract MVS features for all input images
    feature_maps = [mvs_network.extract_features(img) for img in input_images]

    # Step 2 & 3: Sample and freeze attributes for each primitive
    target_features = {}
    for prim in gaussian_primitives:
        u, v = project_3d_to_2d(prim.position, camera_intrinsics, camera_pose)
        u_int, v_int = int(round(u)), int(round(v))
        prim.color = input_images[prim.source_index][v_int][u_int]
        prim.feature = feature_maps[prim.source_index][v_int][u_int]
        prim.color.requires_grad = False
        prim.feature.requires_grad = False
        target_features[(prim.ray_idx, v_int, u_int)] = prim.feature

    # Step 4: Render features for each ray
    rendered_features = []
    for ray_idx, ray in enumerate(rays):
        # Sort primitives by depth along the ray
        sorted_prims = sorted(
            gaussian_primitives,
            key=lambda p: (p.position[0] - ray.origin[0])*ray.direction[0] + 
                           (p.position[1] - ray.origin[1])*ray.direction[1] + 
                           (p.position[2] - ray.origin[2])*ray.direction[2]
        )
        transmittance = 1.0
        rendered_feat = [0.0, 0.0, 0.0]
        for p in sorted_prims:
            alpha = p.opacity
            f = p.feature
            for k in range(3):
                rendered_feat[k] += f[k] * alpha * transmittance
            transmittance *= (1 - alpha)
        rendered_features.append(rendered_feat)

    # Step 5: Compute Loss
    loss = 0.0
    for ray_idx, ray in enumerate(rays):
        u, v = project_3d_to_2d(ray.origin, camera_intrinsics, camera_pose)
        u_int, v_int = int(round(u)), int(round(v))
        sampled_feat = target_features.get((ray_idx, v_int, u_int), [0.0, 0.0, 0.0])
        rendered_feat = rendered_features[ray_idx]
        dot = sum(a * b for a, b in zip(sampled_feat, rendered_feat))
        norm_s = math.sqrt(sum(a * a for a in sampled_feat))
        norm_r = math.sqrt(sum(a * a for a in rendered_feat))
        cosine_sim = dot / (norm_s * norm_r + 1e-8)
        loss += (1 - cosine_sim)
    return loss / len(rays)
```

**Parameters:**
*   **MVS Network:** CLMVSNet [S1].
*   **Loss Weight:** Not given in the sources [S1].

**Edge Cases and Pitfalls:**
*   **Geometric Degradation:** Simultaneous learning of appearance (color) and feature with geometry leads to geometric degradation under sparse views because color overfits [S1]. This is mitigated by fixing $\mathbf{f}_{ij}$ and $\mathbf{c}_{ij}$ [S1].
*   **Sparse Views:** The method is specifically designed to address challenges in textureless regions and sparse view scenarios where standard image-based loss fails [S1].

## Subtopics

### [Reference View Synthesis Loss](24161-reference-view-synthesis-loss.md)
A differentiable volumetric rendering loss for unsupervised MVS that uses Gaussian-Uniform mixture sampling to resolve occlusion incompleteness. Choose when handling ambiguous unsupervised MVS supervision. [Reference View Synthesis Loss](24161-reference-view-synthesis-loss.md)

### Geometric Baseline Regularization
A standard geometric regularization method. Choose as a baseline for comparison. [Geometric Baseline Regularization](7475-geometric-baseline-regularization.md)

### Guided Optimization of NeRF
Optimization guided by external priors. Choose when external guidance improves convergence. [Guided Optimization of NeRF](7496-guided-optimization-of-nerf.md)

### Depth-Supervised NeRF
NeRF optimization supervised by depth maps. Choose when explicit depth targets are available. [Depth-Supervised NeRF](8687-depth-supervised-nerf.md)

### Robust Depth Loss
A robust loss function for depth supervision. Choose when depth targets contain outliers. [Robust Depth Loss](9368-robust-depth-loss.md)

### Depth Structural Consistency Regularization
Regularization enforcing structural consistency in depth. Choose when preserving depth topology is critical. [Depth Structural Consistency Regularization](9371-depth-structural-consistency-regularization.md)

### Indirect Depth Supervision (KL Loss)
Supervision using KL divergence on depth distributions. Choose when modeling depth uncertainty. [Indirect Depth Supervision (KL Loss)](10481-indirect-depth-supervision-kl-loss.md)

### Novel View Regularization
Regularization based on novel view consistency. Choose when enforcing multi-view consistency is prioritized. [Novel View Regularization](10806-novel-view-regularization.md)

### Volumetric Supervision
Supervision applied directly to the volume. Choose when volume-level constraints are needed. [Volumetric Supervision](11100-volumetric-supervision.md)

### Direct Depth Supervision
Direct comparison with ground truth depth. Choose when accurate depth maps are available. [Direct Depth Supervision](11396-direct-depth-supervision.md)

### 3D Point Supervision Loss
Supervision using 3D point clouds. Choose when sparse 3D points are available. [3D Point Supervision Loss](12693-3d-point-supervision-loss.md)

### Generalized Ray Supervision
Supervision along rays. Choose when ray-based constraints generalize better. [Generalized Ray Supervision](14127-generalized-ray-supervision.md)

### Depth Refinement and Filtering
Post-processing for depth. Choose when refining rendered depth outputs. [Depth Refinement and Filtering](14242-depth-refinement-and-filtering.md)

### S-NeRF Confidence Components
Confidence-aware components in S-NeRF. Choose when modeling rendering uncertainty. [S-NeRF Confidence Components](15152-s-nerf-confidence-components.md)

### Depth Priors and Initialization
Using priors for initialization. Choose when initializing geometry from prior knowledge. [Depth Priors and Initialization](15188-depth-priors-and-initialization.md)

## Operating characteristics
*   **Time Complexity:** Not given in the sources [S1].
*   **Memory Complexity:** Not given in the sources [S1].
*   **Strengths:** Prevents geometric degradation under sparse views; handles textureless regions better than color-only supervision [S1].
*   **Limitations:** Requires an off-the-shelf MVS network (CLMVSNet) [S1]; relies on the quality of the MVS features [S1].
*   **When to use:** Sparse view reconstruction where standard Gaussian Splatting suffers from geometric degradation [S1].
*   **When not to use:** Not given in the sources [S1].

## Background
Geometrically Enhanced Supervision was proposed in "Sparse2DGS: Geometry-Prioritized Gaussian Splatting for Surface Reconstruction from Sparse Views" [S1]. It addresses the limitation of standard 3D/2D Gaussian Splatting, where coupling color and geometry optimization through image-based loss leads to severe degradation under sparse views due to color overfitting [S1]. The method leverages expressive MVS features from CLMVSNet to enhance geometric supervision [S1].

## Sources
[S1] Sparse2DGS: Geometry-Prioritized Gaussian Splatting for Surface Reconstruction from Sparse Views, https://doi.org/10.1109/CVPR52734.2025.01056, fetched 2026-10-29
