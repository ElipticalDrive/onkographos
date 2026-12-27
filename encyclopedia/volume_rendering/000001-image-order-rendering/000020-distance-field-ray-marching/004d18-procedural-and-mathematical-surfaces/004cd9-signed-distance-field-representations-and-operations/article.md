# Signed Distance Field Representations and Operations


## Overview
Signed Distance Field (SDF) Representations and Operations define a scene as a scalar field $f(\mathbf{p})$ where the zero-level set $f(\mathbf{p}) = 0$ represents the surface [S1, unofficial]. This family solves the problem of representing complex geometry with low memory footprint and analytical continuity, enabling efficient ray marching via sphere tracing [G]. It is distinguished from [Distance Field Representations and Sampling](8725-distance-field-representations-and-sampling.md) by focusing on the mathematical definition and composition of the field rather than its storage or sampling interface, and from [SDF Transformations](11027-sdf-transformations.md) by defining the base primitives rather than manipulating the coordinate space [G].

## Shared principles
The family operates on the principle that a scene is defined by a scalar field $f(\mathbf{p})$ where the zero-level set $f(\mathbf{p}) = 0$ represents the surface [G]. For sphere tracing to be valid, the function must satisfy the Lipschitz condition with constant 1, ensuring $|f(\mathbf{p}_1) - f(\mathbf{p}_2)| \le \|\mathbf{p}_1 - \mathbf{p}_2\|$ [G]. This guarantees that the value $f(\mathbf{p})$ is a safe lower bound on the distance to the surface, allowing the ray marcher to step forward by exactly $f(\mathbf{p})$ without tunneling [G].

Composition is achieved through Boolean operations on the distance values:
*   **Union**: $f_{union}(\mathbf{p}) = \min(f_1(\mathbf{p}), f_2(\mathbf{p}))$ [G].
*   **Intersection**: $f_{intersect}(\mathbf{p}) = \max(f_1(\mathbf{p}), f_2(\mathbf{p}))$ [G].
*   **Subtraction**: $f_{sub}(\mathbf{p}) = \max(-f_1(\mathbf{p}), f_2(\mathbf{p}))$ [G].

Transformations are applied by mapping the query point $\mathbf{p}$ into the local coordinate space of the primitive using the inverse transformation matrix $M^{-1}$ before evaluation [G]. Procedural noise (e.g., FBM) is often used to perturb these analytical surfaces, creating hypertextures where the isosurface is defined by $SDF(\mathbf{p}) + B_n(\mathbf{p}) = 0$ [G].

## Subtopics

### [SDF Primitive Definitions](1578-sdf-primitive-definitions.md)
Provides atomic, closed-form SDFs for basic shapes (spheres, boxes, tori, planes) [G]. Distinguished by defining base geometry rather than transforming space or sampling data [G]. Choose when exact analytical distances for standard primitives are required.

### [Distance Field Representations and Sampling](8725-distance-field-representations-and-sampling.md)
Defines mechanisms for querying scalar fields via distance metrics, focusing on the *sampling interface* and *data structures* (textures, grids, neural networks) required for efficient evaluation [G]. Choose when storage, access patterns, or data structure optimization are the primary concerns.

### [SDF Transformations](11027-sdf-transformations.md)
Modifies the spatial domain of an SDF primitive by applying geometric operations to the query point $\mathbf{p}$ before evaluation, enabling repetition, deformation, and dynamic animation without mesh processing. Choose when procedural geometry, tiling, or time-varying deformations are needed.

### [Global Distance Query via Local-Global Blending](14434-global-distance-query-via-local-global-blending.md)
Constructs a global SDF $F_G$ that retains sharp geometric features of a local patch-based representation $F_L$ while enabling valid distance queries across the entire bounding domain. Choose when local representations become unstable far from the surface but global fields lose high-frequency details.

### [SDF Text Rendering](18123-sdf-text-rendering.md)
Renders text by sampling a pre-computed font atlas in screen space. Solves the problem of rendering crisp, scalable text with outlines on constrained hardware by omitting complex 3D effects. Choose for UI text rendering where performance and scalability are prioritized over 3D shading.

### [Implicit Surface Taxonomy](20200-implicit-surface-taxonomy.md)
Categorizes implicit surface models into Distance Field, Pseudo Signed Distance Field, Conservative Distance Field, and Lipschitz Scalar Field based on mathematical properties and gradient constraints. Choose when determining operator compatibility and avoiding geometric artifacts in construction trees.

### [Signed Euclidean Distance Field (SDF) Representation](20957-signed-euclidean-distance-field-sdf-representation.md)
A continuous implicit representation mapping any 3D point to the shortest Euclidean distance to the nearest surface, with a sign indicating inside/outside status. Choose when a watertight, continuous distance field is required for grid-based or neural implicit storage.

### [Multiphase Signed Distance Field Interface Extraction](23060-multiphase-signed-distance-field-interface-extraction.md)
Extracts the complete set of thin, non-manifold interfaces separating distinct material phases within a multiphase SDF model, preserving the 1-Lipschitz property. Choose when explicit geometric handles for multi-material junctions are needed without losing phase boundaries.

### [Multiphase Signed Distance Field](23061-multiphase-signed-distance-field.md)
Extends classical SDFs by integrating phase information directly into a construction tree (PhaseTree), enabling native representation of multi-material objects while preserving the 1-Lipschitz property. Choose when constructing complex multi-material scenes with CSG workflows and thin shell operators.

### Distance Map
#### definition
- [S1, unofficial] A distance map is a method of creating volumetric data where every point $F(x,y,z)$ indicates the distance to a surface. The surface itself is the iso-surface where the distance is 0.
#### pitfall
- [S1, unofficial] When using distance maps for surface representation, only points with value 0 are strictly required for the surface geometry; other points may have any value, though the sign might be used to denote interior/exterior.

## Background
The concept of using distance fields for surface representation dates back to early voxel-based modeling [G]. The term "distance map" was used to describe volumetric data where each point indicates the distance to a surface, with the surface defined by the zero-level set [S1, unofficial]. Early implementations often used dense 3D matrices, which were inefficient due to the $O(N^3)$ storage requirement for resolution $N$ [S1, unofficial]. Sparse structures like octrees were proposed to mitigate this, storing only relevant data near the surface [S1, unofficial].

## Sources
[S1] How do you store voxel data?, https://stackoverflow.com/questions/27810937/how-do-you-store-voxel-data, fetched 2026-10-28 (unofficial)
