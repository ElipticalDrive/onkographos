# Topological Correctness Guarantees

Also called: Ambiguity resolution, extended lookup tables, connectedness couples

## Overview
Topological Correctness Guarantees are a family of isosurface extraction techniques that resolve the topological ambiguities inherent in the standard Marching Cubes algorithm [S1, unofficial]. They set themselves apart from standard Marching Cubes by explicitly testing for and resolving face-level or interior ambiguities, and from [Marching Tetrahedra](1733-marching-tetrahedra.md) by often operating on the cubic grid topology rather than subdividing cells [G].

## Shared principles
All methods in this family address the failure of linear interpolation to capture the topology of the trilinear interpolant $g(x,y,z)$ within a voxel [G]. The core problem is that for certain vertex sign configurations, linear interpolation yields two possible valid triangulations, but only one matches the topology of the true trilinear surface [G]. The general approach involves:
1. **Ambiguity Detection:** Identifying voxel configurations where the vertex signs alone are insufficient to determine the correct topology [G]. This typically occurs when a face has alternating signs on its vertices [S1, unofficial].
2. **Topology Resolution:** Using additional information to select the correct connectivity [G]. This information may include scalar values at the face center or saddle points (Asymptotic Decider) [G], digital geometry connectedness rules for binary data (Connectedness Couples) [G], interior tests on vertex groups (Extended Trilinear Triangulation) [G], or subdivision of the voxel into tetrahedra (Marching Tetrahedra) [G].
3. **Manifold Enforcement:** Ensuring the resulting mesh is a 2-manifold [G]. This may involve using extended lookup tables with subcases [S1, unofficial].

## Subtopics

### [Asymptotic Decider](790-asymptotic-decider.md)
Resolves face-level ambiguities by comparing the isovalue to the saddle point value of the bilinear interpolant on the ambiguous face. It sets itself apart by operating on the existing cubic grid without subdividing cells, addressing only face ambiguities rather than interior ones. Choose it when face-level ambiguities dominate and computational overhead must be minimized.

### [Marching Cubes with Hermite Data and Full Case Table](961-marching-cubes-with-hermite-data-and-full-case-table.md)
Extends Marching Cubes by incorporating Hermite interpolation and a full case table that considers face corner averages and second-order data. It ensures a topologically correct, 2-manifold mesh by resolving ambiguities that vertex signs alone cannot handle. It sets itself apart by using gradient/Hermite data for higher geometric accuracy and ambiguity resolution. Choose it when gradient data is available and higher geometric accuracy is required.

### [Topologically Correct Marching Cubes](1368-topologically-correct-marching-cubes.md)
Guarantees the output mesh is homeomorphic to the trilinear interpolant by inserting additional vertices within ambiguous cells (e.g., at the cell center) to correctly represent tunnels or handles. It sets itself apart by modifying the cell topology internally rather than just changing edge connections, ensuring watertightness for interior surfaces. Choose it when interior tunnels or handles must be preserved without grid subdivision.

### [Topologically Defined Isosurfaces](1428-topologically-defined-isosurfaces.md)
Extracts a topologically correct, closed, oriented 2-manifold isosurface from binary volumetric images by modifying the Marching Cubes configuration table based on digital geometry connectedness. It sets itself apart by being designed specifically for binary data and guaranteeing consistency with the inverse image. Choose it for binary volumetric data requiring strict topological guarantees.

### [Topologically Defined Isosurface via Connectedness Couples](1430-topologically-defined-isosurface-via-connectedness-couples.md)
Extracts a topologically correct isosurface from binary data by defining surface geometry through valid connectedness couples $(\alpha, \lambda)$ of foreground and background voxels. It sets itself apart by constructing a complete graph of oriented loops and subdividing them based on strict adjacency rules, guaranteeing a self-crossing-free surface. Choose it for binary data where foreground/background separation must be mathematically rigorous.

### [Extended Trilinear Triangulation](1618-extended-trilinear-triangulation.md)
Extends the Marching Cubes 33 (MC33) algorithm by introducing a three-state vertex classification (`+`, `-`, `=`) and an interior test to distinguish between topologically distinct configurations (Simple Leaf, Tunnel, Interior Point). It sets itself apart by simultaneously solving triangle degeneracy and topological correctness using convex hulls of vertex groups. Choose it when triangle degeneracy and topological correctness must be resolved simultaneously.

### [Marching Tetrahedra](1733-marching-tetrahedra.md)
Resolves topological ambiguities by decomposing each cubic voxel into tetrahedra. By processing tetrahedra independently, it guarantees a manifold surface without cracks or ambiguous configurations. It sets itself apart from cubic-grid methods by using a tetrahedral topology, which inherently avoids the ambiguous cases of Marching Cubes, at the cost of increased triangle count. Choose it when crack-free, manifold output is critical and increased triangle count is acceptable.

### [Topology/Normal Consistency Loss](4351-topology-normal-consistency-loss.md)
A differentiable regularization term for learned Marching Cubes networks. It enforces topological correctness and geometric smoothness by computing a loss based on predicted triangle probabilities, connectivity constraints, and surface normals. It sets itself apart by being probabilistic and gradient-based, allowing end-to-end optimization with neural networks rather than deterministic geometric tests. Choose it for differentiable rendering or neural network training pipelines.

### [Marching Cubes / Marching Tetrahedra](22773-marching-cubes-marching-tetrahedra.md)
A comparative overview of MC and MT. It highlights that MT resolves MC's ambiguities by decomposition but restricts vertices to a sparse lattice, preventing sharp feature fitting. It sets itself apart as a reference for the trade-offs between cubic and tetrahedral approaches. Choose it as a reference for comparing cubic vs tetrahedral trade-offs.

### [Cut Validity Check](24255-cut-validity-check.md)
A pre-processing verification method for interactive volume cutting. It ensures a user-defined contour can successfully partition a 3D volume surface into two distinct sub-volumes. It sets itself apart by validating input geometry before extraction, failing if the contour topology is incompatible, rather than modifying the mesh to fix invalid cuts. Choose it as a pre-processing step for interactive volume cutting to prevent invalid partitions.

### MSS Extension
**Definition:** An extension to the original MC algorithm that resolves ambiguous face configurations by adding inverse basis configurations to the LUT [S1, unofficial].
**Steps:** Identify MC basis configurations containing an ambiguous face: cases 3, 6, 7, 10, 12, and 13 [S1, unofficial]. Add the inverse of each identified basis configuration to the set of basis configurations [S1, unofficial]. Ensure the LUT consistently separates vertices outside the isosurface for ambiguous faces, preventing holes arising from inconsistent topology between cells [S1, unofficial].

## Background
The standard Marching Cubes algorithm, introduced by Lorensen and Cline in 1987, is prone to topological ambiguities in 6 specific cases where linear interpolation fails to represent the trilinear surface correctly [S1, unofficial]. Nielson (2003) provided an in-depth analysis of these configurations [S1, unofficial]. Montani, Scateni & Scopigno (1994) proposed an extended set of basis configurations to resolve face ambiguities, a method implemented in VTK [S1, unofficial]. Marching Tetrahedra, introduced by Williams (1975) and popularized by Lorensen and Cline, offers a robust alternative by avoiding ambiguities through subdivision [G].

## Sources
[S1] Visualization of Scalar Adaptive Mesh Refinement Data, https://digital.library.unt.edu/ark:/67531/metadc901373/?q=adaptive mesh refinement visualization ray casting, fetched 2026-10-28 (unofficial)
