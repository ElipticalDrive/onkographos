# Structured Latent Codes Anchored to Mesh

Also called: anchor mesh latent codes, l_geo / l_rgb

## Overview
This method stores structured geometry ($l_{geo}$) and appearance ($l_{rgb}$) latent codes at anchor nodes (typically mesh vertices) on a deformable mesh, enabling local editing and deformation tracking [S1, unofficial]. It solves the limitation of global shape parameters in parametric models by allowing fine-detail local modifications, such as bulges or texture changes, while ensuring the density field tracks mesh movements [S1, unofficial]. It differs from sibling methods by explicitly anchoring latent codes to a mesh structure rather than relying solely on implicit fields or unstructured point clouds, facilitating direct mesh-guided editing [S1, unofficial].

## How it works
**Inputs:** A canonical mesh (e.g., SMPL in rest pose) serving as the anchor structure; a 3D query point $\mathbf{x}$ in canonical space; the number of nearest neighbors $K$ [S1, unofficial].
**Outputs:** Interpolated geometry latent code $l_{geo}$ and appearance latent code $l_{rgb}$ for $\mathbf{x}$ [S1, unofficial].

**Data Structures:**
*   **Anchor Nodes:** Vertices of the canonical mesh [S1, unofficial].
*   **Latent Codes:** Vectors of dimension 32 for both $l_{geo}$ and $l_{rgb}$ [S1, unofficial].
*   **Signed Height Indicator:** A local signed height $\tilde{h}$ combined with UV coordinates to resolve ambiguity for points perpendicular to the surface [S1, unofficial].

**Steps:**
1.  **Identify Neighbors:** For a query point $\mathbf{x}$ in canonical space, find the $K$ nearest mesh vertices $\{v_i\}_{i=1}^K$ [S1, unofficial].
2.  **Compute Weights:** Calculate inverse distance weights $w_i$ for each neighbor:
    $$w_i = \frac{1}{\|\mathbf{x} - v_i\|^2}$$
    Normalize weights to sum to 1:
    $$\hat{w}_i = \frac{w_i}{\sum_{j=1}^K w_j}$$
    [S1, unofficial]
3.  **Interpolate Latent Codes:** Compute the latent code $l_{geo/rgb}$ using the normalized weights:
    $$l_{geo/rgb} = \sum_{i=1}^K \hat{w}_i l_{geo/rgb}^i$$
    where $l_{geo/rgb}^i$ is the latent code stored at vertex $v_i$ [S1, unofficial].
4.  **Resolve Ambiguity:** To handle points along the direction perpendicular to the surface where multiple points share the same latent code, introduce a local signed height indicator $\tilde{h}$ equipped with UV coordinates. This maps the 3D point to a 2.5D volume representation [S1, unofficial].

**Parameters:**
*   $K$: Number of nearest neighbors. Not given in the sources.
*   Latent Code Dimension: 32 [S1, unofficial].

**Edge Cases and Pitfalls:**
*   **Perpendicular Ambiguity:** Simple NN interpolation leads to ambiguity for points along the surface normal. The signed height indicator resolves this by incorporating UV coordinates [S1, unofficial].
*   **Mesh Selection:** The anchor mesh can be any form (parametric or off-the-shelf), but SMPL is commonly used as a baseline [S1, unofficial].

## Subtopics

### [Texture Swapping](12720-texture-swapping.md)
Texture swapping transfers appearance latent codes from a source mesh area to a target mesh area within trained neural mesh representations. It solves the problem of reusing textures between objects with slightly different geometries by performing non-rigid 3D alignment of anchor nodes. Unlike [Texture Painting](12730-texture-painting.md), which modifies appearance directly on a single model, swapping operates between two distinct trained models or areas, leveraging pre-blended latent codes for better 3D consistency.

### [Texture Painting](12730-texture-painting.md)
Texture painting is a method for locally editing the appearance of a 3D avatar or mesh by fine-tuning specific latent codes to match a 2D input painting. It solves the problem of transferring 2D artistic intent to a 3D neural representation while preserving the geometry and appearance of unedited regions. It operates on a subset of anchor nodes, allowing for independent, spatial-aware local edits.

### Mesh-Guided Geometry Editing
Mesh-guided geometry editing allows local manipulation of avatar geometry by moving anchor nodes on the mesh, with the density field tracking these movements [S1, unofficial]. Users move anchor nodes in 3D modeling software (e.g., Blender) or using mesh deforming methods (e.g., ARAP) [S1, unofficial]. To enable animation, the movements of corresponding vertices from the canonical mesh are copied to the target mesh, deforming the skinning field in sync [S1, unofficial].

## Operating characteristics
**Time and Memory Complexity:**
Not given in the sources. The method requires storing latent codes per mesh vertex and performing $K$-nearest neighbor searches and weighted interpolations for each query point [G].

**Measured Performance:**
Training takes about 10 hours using two NVIDIA Tesla V100 GPUs for 300K iterations with a batch size of 1024 [S1, unofficial]. The appearance network is an 8-layer MLP, density network is a 4-layer MLP, and shading network is a 3-layer MLP [S1, unofficial].

**Strengths and Limitations:**
*   **Strengths:** Enables fine-detail local geometry and texture editing; supports animation via mesh-based skinning field deformation; provides 3D consistency for texture swapping [S1, unofficial].
*   **Limitations:** Relies on the quality of the underlying mesh (e.g., SMPL); interpolation may require signed height indicators to avoid ambiguity [S1, unofficial].

**When to Use:**
Use when local editing of geometry or texture is required, or when transferring textures between similar meshes [G]. Not suitable when global parametric control is sufficient or when mesh structure is unavailable [G].

## Background
Originated in the work "UVA: Towards Unified Volumetric Avatar for View Synthesis, Pose rendering, Geometry and Texture Editing" [S1, unofficial]. The method builds on the principles of hybrid surface-volume representations and differentiable rendering, leveraging the differentiability of the forward rendering operator [G]. It addresses the limitations of traditional parametric body models (like SMPL) which only offer global shape control [S1, unofficial].

## Sources
[S1] UVA: Towards Unified Volumetric Avatar for View Synthesis, Pose rendering, Geometry and Texture Editing, https://doi.org/10.48550/arXiv.2304.06969, fetched 2026-10-29 (unofficial)
