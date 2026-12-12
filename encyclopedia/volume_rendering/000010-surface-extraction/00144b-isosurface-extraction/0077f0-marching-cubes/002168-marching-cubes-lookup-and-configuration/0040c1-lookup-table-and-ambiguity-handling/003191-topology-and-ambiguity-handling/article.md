# Topology and Ambiguity Handling
## Overview
Topology and Ambiguity Handling resolves the topological inconsistencies and non-manifold artifacts that arise in standard Marching Cubes when the isosurface passes through saddle points or critical points within a voxel [S1, S2]. It solves the problem where adjacent voxels resolve ambiguous configurations (such as cases 46, 47, 98, 99, 210, 213, 214, 215) differently, leading to cracks, holes, or non-manifold edges in the final mesh [G]. The family addresses these issues through dynamic decision rules, disjoint patch decomposition, or dual structures to ensure topological correctness and manifold continuity [S1, S2].

## Shared principles
The family builds on [Lookup Table and Ambiguity Handling](10327-lookup-table-and-ambiguity-handling.md). Specifically, it operates on the 8 ambiguous cases where the standard `triangleTable` fails to guarantee a consistent manifold [G]. The core challenge is that the standard edge intersection table does not capture the full topology of the trilinear interpolant within the cube [S1]. When the isosurface passes through the cube center or ambiguous faces, the connectivity of the surface is not determined solely by the vertex signs but also by the relative values of the field at critical points (saddle points) [S1].

## Subtopics

### [Hermite Dual Marching Cubes](2197-hermite-dual-marching-cubes.md)
Hermite Dual Marching Cubes combines the topological guarantees of Dual Marching Cubes with the feature-preserving capability of Dual Contouring. It sets itself apart by always producing a topological manifold via a dual structure, unlike standard Dual Contouring which may produce non-manifold vertices and edges on ambiguous configurations. Choose this method when processing ambiguous sign configurations on uniform grids while requiring sharp feature reproduction.

### [Marching Cubes with Disjoint Patch Decomposition](5004-marching-cubes-with-disjoint-patch-decomposition.md)
Marching Cubes with Disjoint Patch Decomposition resolves topological ambiguities by decomposing the surface within each voxel into disjoint connected components (patches). It sets itself apart by isolating ambiguities through graph-based edge coloring instead of selecting a single triangulation, preventing non-manifold edges or topological conflicts with neighbors. Choose this method when avoiding topological conflicts between adjacent voxels is critical.

### [Marching Cubes Ambiguity Resolution](22821-marching-cubes-ambiguity-resolution.md)
Marching Cubes Ambiguity Resolution applies a deterministic tie-breaking rule to resolve ambiguous triangulations when an isosurface value exactly equals a voxel value. It sets itself apart by modifying the cube classification step to ensure consistent connectivity on shared faces, preventing holes caused by adjacent incompatible face triangulations. Choose this method when topological consistency with the underlying interpolated field is required.

### Natarajan's Method
#### definition
- [S1] A method addressing interior ambiguities in Marching Cubes by comparing the scalar field value at critical points with vertex values. It determines the correct triangulation for ambiguous cases (such as cases 4 and 6) by evaluating the trilinear interpolant's behavior at saddle points [S1].
#### pitfall
- [S1] The table remains incomplete and cannot correctly represent all trilinear interpolant behaviors in the cube interior [S1]. While it was the first to consider the possibility of "tunnels" (isosurfaces homeomorphic to a cylinder) inside the cube, it does not cover all topological configurations [S1].
#### history
- [S1] Proposed by Natarajan in 1994 [S1].

### Marching Cubes with 23 base topologies (MC23)
#### definition
- [S2] A variant of MC that uses 23 base topologies to produce a watertight isosurface without holes, solving the face ambiguity problem by only exploiting rotational symmetry [S2]. It reduces the 256 cases to 23 base cases, ensuring that the common face of adjoining cells has mesh vertices linked consistently [S2].
#### step
- [S2] Reduce the 256 cases to 23 base cases using only rotational symmetry [S2]. This approach guarantees a watertight isosurface without "holes" by enforcing consistent connectivity on ambiguous faces [S2].

## Background
The ambiguity problem in Marching Cubes was first identified by Nielson and Hamann, who proposed the Asymptotic Decider (AD) to resolve face ambiguities by comparing the isovalue with the saddle point value of the bilinear interpolant on ambiguous faces [S2]. In 1994, Natarajan extended this work by identifying interior ambiguities, noting that cases 4 and 6 admit additional triangulations beyond those proposed by Nielson and Hamann [S1]. Natarajan's method was the first to consider complex topologies like tunnels within a single voxel, although his table was incomplete [S1]. In 1995, Chernyaev proposed Marching Cubes 33, which provided a more complete table of 33 cases (32 geometrically distinct) to handle these ambiguities [S1]. Later, Nielson described 23 base topologies (MC23) that exploit rotational symmetry to ensure watertight surfaces [S2].

## Sources
[S1] A Evolucao do Algoritmo Marching Cubes, https://doi.org/10.5540/03.2017.005.01.0107, fetched 2026-10-26
[S2] New metric for evaluating the accuracy of marching isosurfacing algorithms, https://doi.org/10.1145/2638404.2638484, fetched 2026-11-05
