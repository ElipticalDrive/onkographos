# Surface-following Marching Cubes with Blocking
## Overview
Surface-following Marching Cubes with Blocking is a surface extraction method designed for unbounded rendering of particle-based simulations [S1]. Unlike standard Marching Cubes, which processes voxels independently, this method grows the isosurface through adjacent spatial blocks while using a point-insert 3D lookup cache for exact particle queries [S1]. It is distinguished by its exact lookup mechanism, which avoids the coarse-grid traversal overhead and extraneous particle returns of sibling methods [S1].
## How it works
The method extracts an isosurface from a set of particles by propagating a mesh through a spatial blocking structure, utilizing a 3D lookup cache for particle retrieval [S1].
**Inputs and Outputs:**
- Input: A set of particles with positions and scalar values (e.g., density) [S1].
- Input: A blocking structure defining the spatial subdivision for traversal [S1].
- Input: A 3D lookup cache implemented via a hash map for particle storage and retrieval [S1].
- Output: A polygonal mesh representing the isosurface [S1].
**Data Structures:**
- **Lookup Cache:** A hash map storing particle references, supporting point insertion and exact 3D lookups [S1].
- **Block Structure:** Spatial blocks that define the traversal volume and enable unbounded rendering [S1].
**Steps:**
1. **Initialization:** Identify seed triangles or regions to begin surface growth within the blocking structure [G].
2. **Particle Lookup:** Query the 3D lookup cache to retrieve particles within the exact radius $R_c$ for the current block [S1].
3. **Mesh Generation:** Extract isosurface triangles from the retrieved particles using standard Marching Cubes topology rules [G].
4. **Surface Propagation:** Add newly generated edges to a traversal queue and process adjacent blocks using the blocking algorithm [G].
5. **Termination:** Repeat until all connected surface regions are extracted [G].
**Formulas:**
- Lookup Volume Comparison: Coarse-grid sibling methods search a cubic volume of $(3R_c)^3$, whereas this method's exact lookup searches a spherical volume of $\frac{4}{3}\pi R_c^3$ [S1].
- Particle Return Ratio: Coarse-grid approaches return approximately $6.5\times$ more particles than necessary due to the volumetric difference, requiring subsequent floating-point distance culling [S1].
**Parameters:**
- $R_c$: The cube size or radius defining the lookup neighborhood [S1].
- Lookup Grid Resolution: Must be balanced; increasing resolution reduces false positives but increases insertion and lookup costs, which can dominate overall isosurface extraction performance [S1].
**Edge Cases and Pitfalls:**
- **Lookup Grid Resolution:** High resolution significantly increases computational cost for insertion and lookup, potentially bottlenecking real-time performance [S1].
- **Unbounded Rendering:** Block boundaries must be handled carefully to ensure continuous surface growth across the entire simulation domain [S1].
## Subtopics

### [Edge Growth Marching Cubes](9433-edge-growth-marching-cubes.md)
A variant that resolves topological ambiguities by growing the iso-surface from seed triangles via a queue of growth edges, ensuring topological consistency across adjacent cubes. Choose this when topological correctness is critical for 3D reconstruction from scattered data.

## Operating characteristics
- **Time Complexity:** Not given in the sources. Exact lookups reduce the number of particles processed per voxel compared to coarse-grid culling methods [S1].
- **Memory Complexity:** Not given in the sources. Requires storage for the 3D lookup cache (hash map) and the blocking structure [S1].
- **Performance:** Tested on a 3.2 GHz Intel Core 2 Duo processor with 4 MB L2 cache, the method demonstrated competitive frame rates and memory usage compared to Marching Slices with block subdivision and hash-map-based Marching Cubes [S1].
- **Strengths:** Provides exact particle lookups, avoiding the overhead of culling extraneous particles returned by coarse-grid sibling methods [S1].
- **Limitations:** Lookup grid resolution significantly impacts performance; high resolution increases computational cost for insertion and lookup [S1].
- **Use Cases:** Suitable for real-time particle isosurface extraction in unbounded simulations (e.g., fountain, blob, explosion) where efficient particle retrieval is required [S1].
## Background
The method was introduced in the context of real-time particle isosurface extraction, offering an alternative to approaches that use point insertion with 3D lookup or 3D insertion with point lookup [S1]. It was compared against Marching Slices with block subdivision and 2D projection 1D lookup particle caches, as well as Marching Cubes using hash maps for corners and particles [S1]. The approach addresses the limitations of Triquet [TMC01] and other methods that rely on coarse grids for particle lookups, which lead to excessive false positives and culling overhead [S1].
## Sources
[S1] Real-time particle isosurface extraction, https://doi.org/10.1145/1342250.1342256, fetched 2026-11-04
