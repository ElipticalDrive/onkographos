# Deformation-Guided Neural Fields

Also called: Deformation Field NeRF, Morphable Model Guided NeRF, RigNeRF

## Overview
Deformation-Guided Neural Fields utilize a morphable 3D face model (3DMM) to guide a deformation field MLP, enabling the creation of fully 3D face portraits with controllable pose and expression [S1]. This method addresses the limitations of standard NeRF approaches, which struggle with moving bodies and non-rigid facial dynamics, by establishing a paradigm where a baseline skeleton or mesh drives an MLP-based deformation field [S1]. It sets itself apart from sibling methods like [Neural Deformation Field](12724-neural-deformation-field.md) by explicitly leveraging the parametric structure of a morphable model to constrain and guide the deformation, ensuring anatomical plausibility and controllable animation [S1].

## How it works
The method operates on the principle of canonical space warping, building on [Deformation Field Parametrization](12731-deformation-field-parametrization.md) [G]. A static canonical volume $\mathbf{V}_0$ represents the face at a reference configuration (typically a neutral expression) [G]. For any query point $\mathbf{x}$ in world space at time $t$ (or driven by expression parameters), a deformation field $\mathbf{D}$ computes the corresponding canonical coordinate $\mathbf{x}_0$:

$$
\mathbf{x}_0 = \mathbf{D}(\mathbf{x}, t)
$$

The radiance field is queried using this canonical coordinate:

$$
\mathbf{V}(\mathbf{x}, t) = \mathbf{V}_0(\mathbf{D}(\mathbf{x}, t))
$$

**Inputs:**
1.  World space query point $\mathbf{x} \in \mathbb{R}^3$ [G].
2.  Time or driving parameters $t$ (e.g., 3DMM coefficients for pose and expression) [G].
3.  A pre-defined 3DMM mesh or skeleton structure [G].

**Outputs:**
1.  Density $\sigma \in \mathbb{R}$ [G].
2.  Color $\mathbf{c} \in \mathbb{R}^3$ [G].

**Data Structures:**
1.  **3DMM Mesh:** A set of vertices $\mathcal{V}$ and faces $\mathcal{F}$ representing the mean face geometry [G].
2.  **Deformation MLP:** A neural network $\mathbf{D}_{MLP}$ that takes $\mathbf{x}$ and $t$ as input and outputs a displacement vector $\Delta \mathbf{x}$ [G].
3.  **Canonical Radiance Field:** A neural network $\mathbf{V}_{MLP}$ that takes $\mathbf{x}_0$ as input and outputs $(\sigma, \mathbf{c})$ [G].

**Steps:**
1.  **Parameter Extraction:** Extract pose and expression parameters $t$ from the input image or driving signal [G].
2.  **Deformation Field Computation:** Compute the deformation $\Delta \mathbf{x}$ using the guided MLP:
    $$
    \Delta \mathbf{x} = \mathbf{D}_{MLP}(\mathbf{x}, t)
    $$
    [G]
3.  **Canonical Coordinate Mapping:** Calculate the canonical coordinate:
    $$
    \mathbf{x}_0 = \mathbf{x} + \Delta \mathbf{x}
    $$
    [G] In some implementations, the deformation is applied relative to the 3DMM mesh vertices rather than absolute world coordinates to ensure consistency with the model's basis [G].
4.  **Radiance Field Query:** Query the canonical radiance field to obtain density and color:
    $$
    (\sigma, \mathbf{c}) = \mathbf{V}_{MLP}(\mathbf{x}_0)
    $$
    [G]
5.  **Volume Rendering:** Render the image by integrating $\sigma$ and $\mathbf{c}$ along rays sampled in the deformed space, following the standard volume rendering equation [G].

**Parameters:**
*   **3DMM Basis:** The number of shape and expression coefficients used to define $t$. Not given in the sources.
*   **MLP Architecture:** The depth and width of $\mathbf{D}_{MLP}$ and $\mathbf{V}_{MLP}$. Not given in the sources.

**Edge Cases and Pitfalls:**
*   **Fitting Errors:** If the 3DMM fitting to real data is imperfect, the deformation field may introduce artifacts. A warping field network can be introduced to correct these errors [S1].
*   **Boundary Conditions:** The deformation field must handle points outside the face geometry gracefully, typically by returning zero displacement or relying on the background model. Not given in the sources. [G]

## Subtopics

### [Canonical Face Space Transformation](13405-canonical-face-space-transformation.md)
Canonical Face Space Transformation normalizes world coordinates to a canonical face space using a rigid transform to address face shape variations between training data and real-world inputs, making the NeRF robust to geometry and pose variations. It addresses the challenge of rendering novel views of faces from a single frontal image by normalizing geometric variations across different subjects into a shared canonical space, allowing a single pre-trained NeRF model to be fine-tuned for individual subjects. It sets itself apart from methods that rely on detailed mesh priors or non-rigid deformation fields by using only a rigid alignment derived from a mean geometry, avoiding the need for mesh details during view synthesis.

### Mesh-anchored Hash Table Blendshapes
Mesh-anchored Hash Table Blendshapes is a 3D neural avatar system achieving real-time rendering with high fidelity and fine-grained control through mesh-anchored hash table blendshapes [S1]. Each vertex of a 3DMM mesh is linked to a local hash table, allowing for expression-dependent embeddings and localized facial deformations [S1]. Local blendshapes are combined using per-vertex weights predicted in UV space from driving signals [S1]. A hash encoding with decoding MLP in a hybrid neural implicit field is used to predict color and density from 3D queries using volume rendering [S1].

### HiDe-NeRF
HiDe-NeRF is a neural radiation field technique for detailed, unobstructed dynamic head synthesis [S2]. It depicts a three-dimensional dynamic environment as a standard appearance field encompassing the standard source face, and a subtle deformation field that mimics the primary pose and expression [S2]. Equipped with a multi-scale generalized appearance module (MGA) and a streamlined expression-aware deformation module (LED), it enhances expression precision while preserving identity data [S2].

## Operating characteristics
*   **Time Complexity:** Depends on the evaluation of the deformation MLP and the canonical radiance field MLP [G]. Real-time rendering is achievable with optimizations like hash table blendshapes [S1].
*   **Memory Complexity:** Proportional to the size of the MLPs and the 3DMM mesh [G].
*   **Strengths:** Controllable pose and expression; robust to face shape variations; high fidelity [S1, S2].
*   **Limitations:** Relies on the accuracy of the 3DMM fitting; may struggle with extreme expressions not covered by the 3DMM basis [S1].
*   **When to use:** When rendering dynamic faces with controllable animation is required [G].
*   **When not to use:** For non-facial scenes or when high-fidelity non-rigid deformation outside the 3DMM basis is needed [G].

## Background
Deformation-Guided Neural Fields emerged as a solution to the limitations of standard NeRF approaches in handling moving bodies and non-rigid facial dynamics [S1]. RigNeRF, introduced in June 2022, innovated on this topic by using deformation fields MLP guided by a morphable 3D face model, creating a fully 3D face portrait with controllable pose and expression [S1]. This approach was inspired by the mesh deformation approach of Neural Body, which was able to interpolate between frames and between poses [S1]. The paradigm of using a baseline skeleton or mesh equipped with an MLP-based deformation field was established by works such as A-NeRF (Feb 2021) and Animatable NeRF (May 2021) [S1].

## Sources
[S1] Neural Radiance Fields in 3D Vision: A Comprehensive Review, https://doi.org/10.26599/cvm.2026.9450535, fetched 2026-10-28
[S2] Neural Radiance Field-based Visual Rendering: a Comprehensive Review, https://ieeexplore.ieee.org/abstract/document/11455380, fetched 2026-10-30
