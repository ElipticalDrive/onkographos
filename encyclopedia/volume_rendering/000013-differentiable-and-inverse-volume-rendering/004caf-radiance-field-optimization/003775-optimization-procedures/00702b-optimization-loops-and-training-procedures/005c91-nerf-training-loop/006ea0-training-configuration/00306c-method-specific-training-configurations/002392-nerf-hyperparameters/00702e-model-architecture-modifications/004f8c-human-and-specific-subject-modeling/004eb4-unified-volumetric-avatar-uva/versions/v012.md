# Unified Volumetric Avatar (UVA)
## Overview
Unified Volumetric Avatar (UVA) is a neural radiance field representation for dynamic human avatars that enables local and independent editing of both geometry and texture while supporting novel view and pose synthesis [S1, unofficial]. It distinguishes itself from UV-mapping-based methods by anchoring structured latent codes to a deformable mesh in canonical space, thereby avoiding the 3D-to-2D directionality limitation that hinders local texture editing, and from two-stage distillation methods by being end-to-end trainable with joint optimization of the skinning field [S1, unofficial].

## How it works
**Inputs:**
- Target space observation points $\mathbf{x}_t$ sampled along rays [S1, unofficial].
- A deformable canonical mesh $\mathcal{M}$ with anchor nodes [S1, unofficial].
- Skeleton pose parameters defining the target pose [S1, unofficial].
- Top-$K$ parameter for nearest-neighbor search [S1, unofficial].

**Outputs:**
- Final pixel color $\mathbf{c}(\mathbf{r})$ for each ray $\mathbf{r}$ [S1, unofficial].
- Volume density $\sigma$ and base color $\mathbf{c}_0$ for volume rendering [S1, unofficial].

**Data Structures:**
1. **Deformable Canonical Mesh $\mathcal{M}$:** A mesh in canonical space with $N$ anchor nodes [S1, unofficial]. Each node $i$ stores:
    - Position $\mathbf{p}_i$ in canonical space [S1, unofficial].
    - Geometry latent code $\mathbf{l}_{geo}^{(i)}$ [S1, unofficial].
    - Appearance latent code $\mathbf{l}_{rgb}^{(i)}$ [S1, unofficial].
    - UV coordinates $(u_i, v_i)$ on the canonical surface [S1, unofficial].
2. **Neural Deformation Field:** An MLP $\phi_{def}$ that predicts non-rigid deformation offsets $\Delta \mathbf{x}$ given a canonical point and pose [S1, unofficial].
3. **Radiance MLP:** $\phi$ takes interpolated latent codes and signed height indicator to predict $\sigma$ and $\mathbf{c}_0$ [S1, unofficial].
4. **Shading MLP:** $\phi_{shade}$ takes pose parameters and view direction to predict shading factor $s$ [S1, unofficial].

**Numbered Steps:**
1. **Compute LBS Weights:** For a target point $\mathbf{x}_t$, determine its Linear Blending Skinning (LBS) weights $\mathbf{w}_b$ by interpolating the weights of its Top-$K$ nearest neighbors (NNs) on the posed mesh [S1, unofficial].
2. **Transform to Canonical Space:** Combine the inverted LBS transformation (using $\mathbf{w}_b$) with a neural deformation field to transform $\mathbf{x}_t$ into the canonical space $\mathbf{x}_c$ [S1, unofficial]:
    $$ \mathbf{x}_c = \text{LBS}^{-1}(\mathbf{x}_t, \mathbf{w}_b) + \Delta \mathbf{x} $$
    where $\Delta \mathbf{x} = \phi_{def}(\mathbf{x}_c, \text{pose})$ [S1, unofficial].
3. **Interpolate Latent Codes:** In the canonical space, calculate the latent code for $\mathbf{x}_c$ through Nearest-Neighbor (NN) interpolation of the anchored latent codes [S1, unofficial]:
    $$ \mathbf{l}_{geo} = \text{NN}(\mathbf{x}_c, \{\mathbf{l}_{geo}^{(i)}\}), \quad \mathbf{l}_{rgb} = \text{NN}(\mathbf{x}_c, \{\mathbf{l}_{rgb}^{(i)}\}) $$
4. **Compute Signed Height Indicator:** Calculate the local signed height indicator $\tilde{h}$ for $\mathbf{x}_c$ relative to the canonical mesh $\mathcal{M}$ [S1, unofficial]:
    $$ \tilde{h} = [u, v, \bar{d}] $$
    where $(u, v)$ are the UV coordinates of the closest point on the canonical mesh surface to $\mathbf{x}_c$, and $\bar{d}$ is the signed point-to-surface distance [S1, unofficial].
5. **Predict Density and Base Color:** Use an MLP to predict volume density $\sigma$ and base color $\mathbf{c}_0$ given the interpolated latent codes and the signed height indicator $\tilde{h}$ [S1, unofficial]:
    $$ \sigma, \mathbf{c}_0 = \phi(\mathbf{l}_{geo}, \mathbf{l}_{rgb}, \tilde{h}) $$
6. **Modulate Color with Shading:** Compute a pose-dependent shading factor $s$ using the current pose and view direction, then modulate the base color $\mathbf{c}_0$ with $s$ to represent surface illumination in different poses [S1, unofficial]:
    $$ \mathbf{c} = \mathbf{c}_0 \otimes s $$
    where $\otimes$ denotes element-wise multiplication [G: Standard shading modulation].
7. **Volume Rendering:** Integrate the modulated colors $\mathbf{c}$ and densities $\sigma$ along the target ray $\mathbf{r}$ using standard volume rendering equations to produce the final color $\mathbf{c}(\mathbf{r})$ [S1, unofficial].

**Parameters:**
- **Top-$K$:** The number of nearest neighbors used for interpolating LBS weights and latent codes [S1, unofficial]. Typical values are not given in the sources.

**Edge Cases and Pitfalls:**
- **Spatial Ambiguity:** Using discrete latent codes defined on mesh nodes and diffusing them via nearest-neighbor interpolation can lead to spatial query indistinguishability, where points in different regions might map to the same latent code if they share the same nearest neighbors [S1, unofficial]. This is mitigated by the signed height indicator $\tilde{h}$, which provides continuous local context [S1, unofficial].
- **Boundary Conditions:** The accuracy of the signed height indicator $\bar{d}$ and UV coordinates $(u, v)$ depends on the quality of the canonical mesh $\mathcal{M}$ [G]. Degenerate mesh regions may lead to inaccurate $\tilde{h}$ values [G].

## Operating characteristics
- **Time Complexity:** Not given in the sources.
- **Memory Complexity:** Not given in the sources.
- **Strengths:** Enables local and independent editing of geometry and texture by allowing direct manipulation of latent codes on specific mesh nodes [S1, unofficial]. Supports novel view and pose synthesis [S1, unofficial]. End-to-end trainable [S1, unofficial].
- **Limitations:** Relies on the quality of the canonical mesh and the skinning motion field [S1, unofficial]. Spatial ambiguity from NN interpolation requires the signed height indicator for resolution [S1, unofficial]. Designed for dynamic avatars rather than static objects [S1, unofficial].
- **When to use:** When local editing of geometry and texture is required for dynamic human avatars, and novel view/pose synthesis is needed [S1, unofficial].
- **When not to use:** For static scenes where simpler methods suffice, or when high-fidelity global illumination is required without pose-dependent shading approximations [G].

## Background
Unified Volumetric Avatar (UVA) was proposed in the paper "UVA: Towards Unified Volumetric Avatar for View Synthesis, Pose rendering, Geometry and Texture Editing" [S1, unofficial]. It addresses the limitations of previous neural field methods for humans, which either relied on pre-defined UV mapping (making local texture editing difficult) or two-stage distillation (requiring manual tuning and being suitable only for static objects) [S1, unofficial]. The method builds on the baseline NeRF architecture [Parent](3065-nerf-hyperparameters.md) by augmenting the input space with structured latent codes anchored to a mesh and modifying the output space to include pose-dependent shading [S1, unofficial].

## Sources
[S1] UVA: Towards Unified Volumetric Avatar for View Synthesis, Pose rendering, Geometry and Texture Editing, https://doi.org/10.48550/arXiv.2304.06969, fetched 2026-10-29 (unofficial)
