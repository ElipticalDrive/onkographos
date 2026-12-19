# Hybrid Surface-Volume and Mesh Representation


## Overview
This family of methods addresses the ambiguity and artifacts inherent in pure volume rendering (e.g., "floaters" or lack of geometric precision) and pure surface rendering (e.g., dependency on masks or inability to handle transparent/thin structures) by unifying implicit surface representations with volumetric radiance fields [G]. Unlike standard [Neural Radiance Fields](4972-neural-radiance-fields.md) which entangle density and color, these methods explicitly model geometry (via occupancy, SDF, or explicit meshes/surfels) while maintaining a volumetric rendering pipeline for appearance [G]. They distinguish themselves from siblings like [NeRF](1185-nerf-neural-radiance-fields.md) by enforcing geometric constraints on the radiance field, enabling high-fidelity novel view synthesis with precise surface extraction and often supporting direct 3D editing [G].

## Shared principles
The family relies on the differentiability of the forward rendering operator and the propagation of gradients through the integration steps [G]. The core mechanism is the evaluation of the volume rendering equation and the computation of gradients with respect to scene parameters (density, geometry, transfer functions, camera poses) [G].

The standard emission-absorption model computes the color $\hat{C}(\mathbf{r})$ for a ray $\mathbf{r}$ as:

$$
\hat{C}(\mathbf{r}) = \sum_{i=1}^N T_i (1 - \exp(-\sigma_i \delta_i)) \mathbf{c}_i
$$

where $\sigma_i$ is the density, $\delta_i$ is the step size, $\mathbf{c}_i$ is the color, and $T_i = \exp\left(-\sum_{j=1}^{i-1} \sigma_j \delta_j\right)$ is the transmittance [G].

Differentiation strategies fall into three main categories [G]:
1. **Reverse-Mode Automatic Differentiation (AD):** Standard backpropagation through the computational graph [G].
2. **Adjoint Method:** Computes gradients by propagating adjoint variables backward through the rendering algorithm [G].
3. **Analytic Inversion / Explicit Gradients:** Uses a-priori knowledge of the DVR operations to derive closed-form gradients, reducing memory consumption [G].

## Subtopics

### [Neural Surfel Radiance Fields](7358-neural-surfel-radiance-fields.md)
Represents scenes as a dynamic set of neural surfels (points with normals, radii, and learned features) [G]. It enables efficient incremental updates and fast rendering without per-scene optimization, distinguishing itself from point-based methods by using explicit surfel primitives with learned neural features for easier feature fusion [G]. Choose it for large-scale indoor scenes requiring online reconstruction and rendering [G].

### [Unified Neural Implicit Surface and Radiance Field Rendering](9732-unified-neural-implicit-surface-and-radiance-field-rendering.md)
UNISURF unifies volume and surface rendering by parameterizing occupancy directly via a continuous field $o_\theta$ [G]. It solves the ambiguity of volume-only rendering and mask-dependency of surface-only rendering by rendering through the volume for coarse structure and directly on the surface for geometric precision, eliminating the need for hierarchical two-stage sampling [G]. Choose it when precise surface extraction is needed without per-pixel object masks [G].

### [NeuMesh++](11394-neumesh.md)
A mesh-based representation that encodes a scene using disentangled geometry, texture, and semantic codes attached to a mesh scaffold [G]. It solves the problem of high-fidelity novel view synthesis while enabling efficient, fine-grained 3D editing without UV mapping, extending to unbounded scenes by blending mesh-based foreground with an implicit hash grid background [G]. Choose it for scenes requiring explicit 3D editing and semantic guidance [G].

### [Structured Latent Codes Anchored to Mesh](12715-structured-latent-codes-anchored-to-mesh.md)
Stores structured geometry and appearance latent codes at anchor nodes (mesh vertices) on a deformable mesh [G]. It solves the ambiguity of point-to-latent mapping by anchoring codes to a mesh surface, allowing the density field to track vertex movements for geometry editing and supporting fine-grained local manipulations [G]. Choose it for deformable objects requiring local editing and deformation tracking [G].

### [Volume Relaxation](22789-volume-relaxation.md)
A heuristic optimization strategy that relaxes the opaque surface assumption in challenging regions (e.g., sub-pixel structures) to enable volumetric alpha blending, while retaining surface-like properties elsewhere [G]. It differs from siblings by dynamically switching the loss supervision mode per sample based on a local heuristic, rather than using a fixed hybrid representation [G]. Choose it to refine converged surface scenes where the opaque assumption fails [G].

### DoubleField
- **Definition:** A framework combining surface field and radiance field for high-fidelity human reconstruction and rendering, bridging them via a shared feature embedding and surface-guided sampling strategy [S1]. The core representation is a joint implicit function $f_{db}$ that bridges the surface field and radiance field, allowing shared learning space for geometry and radiance reconstruction [S1].
- **Step:** Build associations between surface and radiance fields using a feature embedding shared by these fields in the network architecture [S1]. Apply a surface-guided sampling strategy to disentangle the geometry component from the appearance modeling [S1].
- **Parameter:** Input resolution: Ultra-high resolution images, e.g., 4K, are used as input to the method [S1].
- **Comparison:** Unlike PIFu which isolates geometry and texture making texture learning space discontinuous, DoubleField enables joint implicit function learning [S1]. Unlike NeRF which entangles density and color leading to inconsistent geometry with sparse views, DoubleField imposes geometry constraints on the radiance field [S1].

### Medial Atom Ray Fields
- **Definition:** A neural object representation enabling differentiable surface rendering with a single network evaluation per camera ray [S2]. It maps camera rays to multiple medial intersection candidates [S2]. It addresses multi-view consistency and surface discontinuities using a medial shape representation, offering cost-effective geometrically grounded surface normals and analytical curvature computation [S2].

## Background
**Unified Implicit Surface and Radiance Field (UNISURF):** Introduced by Shen et al. (2021), UNISURF [9732-unified-neural-implicit-surface-and-radiance-field-rendering.md] was one of the first to unify occupancy networks and radiance fields [G]. It replaced volume density with an occupancy field $o_\theta$, allowing the model to render both through the volume (for coarse structure) and directly on the surface (for geometric precision) [G]. It eliminated the need for hierarchical two-stage sampling used in earlier methods like [NeRF](1185-nerf-neural-radiance-fields.md) by using the occupancy field for root-finding and a decaying sampling interval [G].

**NeuMesh and NeuMesh++:** NeuMesh [11394-neumesh.md] introduced a mesh-based neural radiance field representation, encoding a scene using disentangled geometry, texture, and semantic codes attached to a mesh scaffold [G]. NeuMesh++ [11394-neumesh.md] improved upon this by introducing a local space parameterization and a decoder-free modification color to stabilize training and improve editing fidelity, extending to unbounded scenes by blending the mesh-based foreground with an implicit hash grid background [G].

**Neural Surfel Radiance Fields (SurfelNeRF):** Shao et al. [7358-neural-surfel-radiance-fields.md] proposed SurfelNeRF, an online photorealistic reconstruction method that represents large-scale indoor scenes using a dynamic set of neural surfels [G]. It distinguishes itself from point-based representations by using explicit surfel primitives with learned neural features, allowing for easier location of overlapping surfels and simpler feature fusion [G]. Unlike DeepSurfel, which performs appearance fusion only on fixed geometry, SurfelNeRF performs online appearance and geometry integration [G].

**DoubleField:** Shao et al. [S1] introduced DoubleField, a framework combining the merits of both surface field and radiance field for high-fidelity human reconstruction and rendering [S1]. Within DoubleField, the surface field and radiance field are associated together by a shared feature embedding and a surface-guided sampling strategy [S1]. The joint implicit function $f_{db}$ bridges the surface field and the radiance field, allowing shared learning space for geometry and radiance reconstruction [S1].

**Medial Atom Ray Fields (MARF):** Mentioned in [S2], MARF is a neural object representation enabling differentiable surface rendering with a single network evaluation per camera ray [S2]. It maps camera rays to multiple medial intersection candidates and addresses challenges like multi-view consistency and surface discontinuities by using a medial shape representation [S2].

**Volume Relaxation:** A heuristic optimization strategy [22789-volume-relaxation.md] that relaxes the opaque surface assumption in challenging regions (e.g., sub-pixel structures, directional materials) to enable volumetric alpha blending, while retaining surface-like properties elsewhere [G]. It differs from its siblings by dynamically switching the loss supervision mode per sample based on a local heuristic, rather than using a fixed hybrid representation or separate surface/volume branches [G].

**Structured Latent Codes Anchored to Mesh:** This approach [12715-structured-latent-codes-anchored-to-mesh.md] stores structured geometry ($l_{geo}$) and appearance ($l_{rgb}$) latent codes at anchor nodes (typically mesh vertices) on a deformable mesh, enabling local editing and deformation tracking [G]. It solves the ambiguity of point-to-latent mapping in 3D space by anchoring codes to a mesh surface, allowing the density field to track vertex movements for geometry editing [G].

## Sources
[S1] DoubleField: Bridging the Neural Surface and Radiance Fields for High-fidelity Human Reconstruction and Rendering, https://doi.org/10.1109/cvpr52688.2022.01541, fetched 2026-10-29
[S2] Geometric implicit neural representations for signed distance functions, https://doi.org/10.1016/j.cag.2024.104085, fetched 2026-10-26
