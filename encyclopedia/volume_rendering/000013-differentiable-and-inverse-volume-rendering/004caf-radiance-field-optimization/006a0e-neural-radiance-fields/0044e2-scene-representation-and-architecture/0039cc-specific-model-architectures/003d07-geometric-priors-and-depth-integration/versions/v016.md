# Geometric Priors and Depth Integration


## Overview
Geometric Priors and Depth Integration refers to a family of NeRF optimization strategies that incorporate explicit geometric constraints—such as monocular depth estimates, Structure-from-Motion (SfM) features, or Signed Distance Fields (SDF)—to resolve the ambiguity inherent in sparse-view or ill-posed volume rendering [G]. Unlike standard NeRF, which relies solely on photometric consistency and often produces "floaters" or translucent artifacts in unobserved regions, these methods enforce hard geometric boundaries or depth ordering, enabling metric reconstruction and robust novel view synthesis from limited input [G].

## Shared principles
All methods in this family build on [Specific Model Architectures](8585-specific-model-architectures.md) but diverge in how the geometric information is integrated into the optimization loop [G]. The shared mechanism involves augmenting the standard photometric loss with geometric terms or modifying the ray sampling process to respect geometric boundaries [G].

**Geometric Loss Functions:**
Many methods introduce explicit loss terms that penalize deviations from geometric priors [G]. Common forms include:
1.  **Depth Consistency Loss:** Minimizes the difference between the rendered depth (computed as the expected depth along the ray) and a prior depth map $D_{prior}$:
    $$ L_{depth} = \| D_{rendered} - D_{prior} \|_1 $$
2.  **Normal Smoothness:** Encourages surface normals derived from the density field to be smooth or aligned with estimated normals [G].
3.  **Epipolar Constraints:** Enforces that 3D points reconstructed from matched features in different views lie on the corresponding epipolar lines [G].

**Depth-Guided Sampling:**
Instead of uniform or hierarchical sampling along the entire ray, these methods use depth priors to concentrate samples near the estimated surface [G]. This reduces computational cost and mitigates the "transparent" artifacts common in standard NeRF when geometry is ambiguous [G]. For example, samples are clustered around the depth value predicted by a monocular depth estimator [G].

**Signed Distance Fields (SDF):**
Some variants replace the volumetric density $\sigma$ with a Signed Distance Field (SDF) [G]. The rendering integral is modified to integrate weights based on the SDF value relative to a truncation distance $tr$, effectively creating a thin shell around the surface rather than a volumetric blob [G]. The weight for a sample at distance $d$ is often computed as:
$$ w = \sigma\left(\frac{d}{tr}\right) \cdot \sigma\left(-\frac{d}{tr}\right) $$
This allows for direct mesh extraction via Marching Cubes [G].

## Subtopics

### [SfMNeRF](8664-sfmnerf.md)
Integrates SfM constraints (matched features, epipolar geometry) into the training loop to improve geometric accuracy under sparse inputs. Choose when camera poses are known but feature matches are sparse.

### [DASNeRF](8668-dasnerf.md)
Uses dynamic optimal sampling guided by monocular depth priors (DepthAnythingV2) to enforce depth ordering and structural consistency. Choose for sparse-view reconstruction where lighting artifacts are a concern.

### [GeoNeRF](8710-geonerf.md)
A generalizable method using a cascaded 3D cost volume and Transformer to separate geometry reasoning from appearance. Choose for few-shot or zero-shot novel view synthesis without per-scene optimization.

### [Neural RGB-D Surface Reconstruction](11352-neural-rgb-d-surface-reconstruction.md)
Replaces density with a Truncated Signed Distance Field (TSDF) to generate watertight meshes from RGB-D sequences. Choose when metric surface geometry and mesh extraction are required.

### [DINER](11354-diner.md)
Leverages dense depth priors to guide feature fusion and sampling for sparse inputs with high disparity. Choose when relative camera distances are large and implicit correspondence fails.

### [Volume Rendering Prior (VRPrior)](14662-volume-rendering-prior-vrprior.md)
Uses a learnable neural network to map Unsigned Distance Fields (UDF) to density, incorporating 3D context from neighboring points. Choose for robust surface reconstruction without explicit depth supervision during final optimization.

### [Geometric Structure Constraint](16347-geometric-structure-constraint.md)
Combines normal smoothness with bilateral edge-aware constraints to preserve sharp boundaries in complex imaging conditions (e.g., satellite). Choose when preserving geometric sharpness is critical.

## Background
The integration of geometric priors into Neural Radiance Fields emerged to address the "floaters" and transparency issues in standard NeRF, particularly in sparse-view scenarios where photometric loss alone is insufficient to constrain the volume [G]. Early works like [SfMNeRF](8664-sfmnerf.md) introduced explicit multi-view geometry constraints, while later methods like [Neural RGB-D Surface Reconstruction](11352-neural-rgb-d-surface-reconstruction.md) adapted TSDF representations from volumetric fusion techniques to enable direct mesh extraction [G]. The use of monocular depth estimators (e.g., MiDaS, DepthAnything) as priors became prevalent in methods like [DASNeRF](8668-dasnerf.md) and [DINER](11354-diner.md) to guide sampling and regularization [G]. More recent approaches like [GeoNeRF](8710-geonerf.md) and [Volume Rendering Prior (VRPrior)](14662-volume-rendering-prior-vrprior.md) focus on generalizable priors learned from large datasets or learned mappings, moving away from per-scene optimization for geometry [G].

