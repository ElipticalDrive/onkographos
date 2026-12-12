# Signed Distance Field Voxelization


## Overview
Signed Distance Field (SDF) Voxelization maps a continuous parametric object $Q_c$ into a digital representation $D_p$ defined on a 3D grid, where each voxel stores the signed Euclidean distance to the nearest point on the surface [G]. It solves the problem of converting explicit geometric representations (like triangle meshes) into implicit fields suitable for ray marching, fluid simulation, or surface reconstruction [G]. It is distinguished from [Analytic Voxelization](10493-analytic-voxelization.md) by storing exact metric distances rather than occupancy or fractional volume, and from [Surface-Aware Discretization](6820-surface-aware-discretization.md) by its focus on the scalar field's gradient properties rather than just boundary alignment [G].

## Shared principles
Builds on the shared principles of [Analytic and Algebraic Methods](7913-analytic-and-algebraic-methods.md) [G].

## Subtopics

### [Signed Distance Field (SDF) Generation from Scanned Surfaces](854-signed-distance-field-sdf-generation-from-scanned-surfaces.md)
Converts a triangulated surface mesh into a scalar field based on signed distances, enabling the mesh to be rendered as an implicit surface via ray marching. Unlike [Slice-based SDF Voxelization](1736-slice-based-sdf-voxelization.md), which processes the mesh slice-by-slice, this method typically computes the distance for every voxel in a volume texture by querying the mesh geometry directly, often using GPU-accelerated ray tracing or brute-force triangle iteration. Choose this for static scanned geometry requiring high-fidelity implicit rendering.

### [SDF-based Binary Voxelization](2402-sdf-based-binary-voxelization.md)
Converts a continuous Signed Distance Field (SDF) into a discrete binary volume by classifying each voxel as inside or outside based on the sign of the distance value. It implements spatial enumeration for the digitization of solids, aiming to generate N-separating, N-minimal, and covering sets where N is application dependent. Unlike recursive subdivision methods, this direct voxelization approach avoids the computational expense of model decomposition into rectangular subspaces. Choose this when a binary occupancy grid is required for collision detection or boolean operations.

### [MeshIntegrator Integration](3630-meshintegrator-integration.md)
Writes a triangle mesh's truncated signed distance field (TSDF) into a `VoxelBlockGrid`'s `tsdf` and `weight` attributes. It solves the problem of efficiently rasterizing arbitrary triangle meshes into a volumetric representation suitable for surface reconstruction or neural rendering, by integrating geometric proximity information from multiple triangles into a sparse voxel structure. Choose this for multi-view fusion or neural rendering pipelines where sparse storage and truncation are beneficial.

### [Dense Volume SDF Generation](4499-dense-volume-sdf-generation.md)
Converts a continuous triangle mesh into a discrete, dense 3D grid where every voxel stores a signed distance value to the nearest surface point. It solves the problem of discretizing geometry for applications requiring full volumetric access, such as simulation, marching cubes extraction, or machine learning inputs, distinguishing itself from sparse narrow-band methods by populating the entire bounding volume. Unlike brute-force nearest-neighbor searches, it often employs optimized distance transforms or parallelized ray-casting to determine signs and distances efficiently. Choose this for dense simulation or ML inputs where sparse structures are inefficient.

### [Level Set Water Representation](4635-level-set-water-representation.md)
Uses a signed distance field to track the interface between liquid and air in a 3D grid, enabling efficient fluid simulation and rendering on GPUs. It distinguishes itself by explicitly defining the fluid domain for physics calculations based on the sign of the distance field, rather than merely representing static geometry. It differs from [Signed Distance Field (SDF) Generation from Scanned Surfaces](854-signed-distance-field-sdf-generation-from-scanned-surfaces.md), [SDF-based Binary Voxelization](2402-sdf-based-binary-voxelization.md), [MeshIntegrator Integration](3630-meshintegrator-integration.md), and [Dense Volume SDF Generation](4499-dense-volume-sdf-generation.md) by tracking a dynamic fluid interface rather than static geometry or scanned meshes. Choose this for real-time fluid simulation where the interface is advected by velocity fields.

### Function Volume SDF
A method that stores no data in memory, returning a function object that computes distance on each query, trading computational power for memory savings [S1].
- Load mesh and calculate `oneDimVoxelSize` using `mm.suggestVoxelSize(mesh, 1e7)` [S1].
- Calculate origin and dimensions using `mm.calcOriginAndDimensions(mesh.computeBoundingBox(), oneDimVoxelSize)` [S1].
- Set `dist.signMode` to `mm.SignDetectionMode.HoleWindingRule` [S1].
- If CUDA is available, create `FastWindingNumber` mesh and assign to `params.fwn` [S1].
- Call `mm.meshToDistanceFunctionVolume(mesh, params)` to generate `functionVolume` [S1].
- Call `mm.marchingCubes(functionVolume, mcParams)` to extract `offMesh` [S1].
- **voxelSize**: Vector3f diagonal size. Calculated via `mm.suggestVoxelSize(mesh, 1e7)` [S1].
- **origin**: Vector3f defining the grid origin, calculated via `mm.calcOriginAndDimensions` [S1].
- **dimensions**: Vector3i defining the grid dimensions, calculated via `mm.calcOriginAndDimensions` [S1].
- **maxDistSq**: float squared maximum distance to calculate. Set to `(3 * oneDimVoxelSize)^2` [S1].
- **nullOutsideMinMax**: boolean. If True, do not calculate values too far [S1].
- **signMode**: enum for sign detection. `mm.SignDetectionMode.HoleWindingRule` is robust [S1].
- **fwn**: Optional FastWindingNumber object (GPU/CUDA) for accelerated sign calculation [S1].

## Background
The techniques described here, such as MeshIntegrator and dense volume generation, are implemented in libraries like MeshLib for Python and C++ [S1].

## Sources
[S1] Mesh to SDF (Signed Distance Field) Library for Python & C++, https://meshlib.io/feature/mesh-to-sdf/, fetched 2026-10-30
