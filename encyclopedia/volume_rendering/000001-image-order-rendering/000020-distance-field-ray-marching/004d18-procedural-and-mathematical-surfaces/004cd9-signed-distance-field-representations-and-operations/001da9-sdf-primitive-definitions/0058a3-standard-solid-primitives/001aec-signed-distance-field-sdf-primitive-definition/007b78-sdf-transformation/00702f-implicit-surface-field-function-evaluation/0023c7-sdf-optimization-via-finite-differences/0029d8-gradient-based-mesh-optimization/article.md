# Gradient-Based Mesh Optimization

Also called: nvdiffrec-style optimization

## Overview
Gradient-Based Mesh Optimization reconstructs unknown 3D geometry by optimizing a parameterized representation, typically a Signed Distance Field (SDF), to minimize geometric discrepancies between rendered multi-view images and a reference mesh [S1, unofficial]. It sets itself apart from its sibling [SDF Optimization via Finite Differences](3086-sdf-optimization-via-finite-differences.md) by directly optimizing SDF values or mesh parameters against multiview mask and depth losses, often incorporating specific regularizers for fabricability or pipeline stability [S1, unofficial].

## How it works
**Inputs and Outputs:**
- **Inputs:** A randomly initialized SDF field or mesh parameters, a reference mesh, and multi-view masks or depth maps [S1, unofficial].
- **Outputs:** An optimized SDF field or deformed mesh geometry that minimizes multiview mask and depth losses against the reference mesh [S1, unofficial].

**Data Structures:**
- **SDF Field:** A grid or set of vertices where each vertex $v_i$ holds an SDF value $S_i \in \mathbb{R}$ and optionally a deformation vector $\Delta v_i \in \mathbb{R}^3$ [S3].
- **Sphere Set:** For sphere-fitting variants, a collection of spheres defined by center positions and radii, connected as an embedded graph to drive deformation [S2].

**Steps:**
1. **Initialization:** Initialize the SDF field randomly [S1, unofficial]. For sphere-fitting variants, determine initial sphere positions and radii by minimizing the total volume outside the mesh while encouraging surface coverage [S2].
2. **Rendering:** Render the current geometry from multiple camera viewpoints to generate predicted masks $M'$ and depth maps [S1, unofficial][S3].
3. **Loss Calculation:** Compute the loss between the rendered output and the ground truth reference, including mask loss, depth loss, and optional regularization terms [S1, unofficial][S3].
4. **Optimization:** Update the SDF values, deformation parameters, or sphere parameters using gradient descent to minimize the total loss [S1, unofficial][S2, S3].
5. **Regularization Adjustment:** Incrementally increase regularization weights if artifacts appear, starting with low weights to avoid hindering convergence [S1, unofficial].

**Formulas:**
- **Mask Loss:** L1 norm between ground truth mask $M$ and rendered mask $M'$:
  $$L_{mask} = \frac{|M - M'|}{2}$$ [S3]
- **Eikonal Loss:** Implicit Geometric Regularization (IGR) constraining the SDF gradient magnitude to 1:
  $$L_{eikonal} = E_{v_0 \in V_0} (||\nabla f_\theta (v_0 )||^2 - 1)^2$$ [S3]

**Parameters:**
- **Regularization Weights:** Initially low to avoid hindering convergence; incrementally increased if artifacts appear [S1, unofficial].
- **L1 Regularizer on Flexible Weights:** Generally low impact for single shapes but stabilizes generative pipelines [S1, unofficial].
- **Progressive Position Encoding:** Frequency gradually increased after training reaches a certain stage to alleviate high-frequency noise while retaining details [S3].

**Edge Cases and Pitfalls:**
- **High-Frequency Noise:** Direct optimization of SDF values can introduce noise; mitigated by progressive position encoding [S3].
- **Convergence Hindrance:** High regularization weights early in training can prevent convergence [S1, unofficial].

## Subtopics

### Inverse Mesh Recovery with Spatiotemporal Bilateral Gradient Filtering [13136-inverse-mesh-recovery-with-spatiotemporal-bilateral-gradient.md]
Reconstructs unknown mesh geometry by optimizing vertex positions to minimize geometric differences between rendered multi-view images and a reference mesh [S1, unofficial]. It sets itself apart from its sibling [Gradient-Based Mesh Optimization](4628-gradient-based-mesh-optimization.md) by replacing the standard Laplacian postfilter with a mesh cross-bilateral filter, which preserves sharp edges and silhouettes better than Laplacian smoothing, leading to faster convergence on thin structures [S1, unofficial]. Choose this variant when preserving sharp geometric features and accelerating convergence on thin structures is critical.

### Gradient-Based Mesh Optimization via Sphere Fitting
Approximates non-deformed initial mesh geometry with a set of spheres to compute visibility and drive deformation [S2]. It sets itself apart from its sibling [Gradient-Based Mesh Optimization](4628-gradient-based-mesh-optimization.md) by parameterizing mesh deformation through the rotation and translation of an embedded sphere graph rather than direct vertex or SDF updates [S2]. Choose this variant when visibility-related rendering effects like shadows need to supervise geometry updates in inverse problems [S2].

### DMTet Surface Reconstruction with Eikonal Regularization
Defines object geometry as a Signed Distance Field (SDF) on a tetrahedral mesh T, updating vertices as $v_i' = v_i + \Delta v_i$ [S3]. It sets itself apart from its sibling [Gradient-Based Mesh Optimization](4628-gradient-based-mesh-optimization.md) by explicitly incorporating an eikonal loss to constrain the SDF gradient magnitude to 1, alongside progressive position encoding [S3]. Choose this variant when reconstructing explicit meshes from SDFs while requiring strict distance field properties and noise suppression [S3].

## Operating characteristics
Not given in the sources.

## Background
Originated from workflows for reconstructing unknown meshes by optimizing SDFs to minimize geometric differences against reference meshes [S1, unofficial]. Developed in the context of differentiable rendering and inverse graphics, allowing for the optimization of 3D structures from 2D observations [S1, unofficial][S2, S3]. Used in applications such as 3D reconstruction, shape editing, and generative modeling [S1, unofficial][S2, S3].

## Sources
[S1] GitHub - nv-tlabs/FlexiCubes, https://github.com/nv-tlabs/FlexiCubes, fetched 2026-10-27 (unofficial)
[S2] Efficient and Differentiable Shadow Computation for Inverse Problems, https://doi.org/10.1109/iccv48922.2021.01286, fetched 2026-11-01
[S3] An Index of Refraction Adaptive Neural Refractive Radiance Field for Transparent Scenes, https://doi.org/10.3390/electronics14061073, fetched 2026-10-29
