# Grid Structure and Topology


## Overview
Grid Structure and Topology defines the geometric and combinatorial frameworks used to discretize scalar fields for isosurface extraction, determining how voxels, cells, and vertices are connected to ensure manifold continuity and topological correctness [G]. It sets itself apart from [Marching Cubes Lookup and Configuration](2518-marching-cubes-lookup-and-configuration.md) by addressing the underlying lattice geometry (e.g., Cartesian, BCC, FCC, or hierarchical AMR) and the specific connectivity rules (e.g., 6/18/26 connectivity) required to resolve ambiguities and cracks that standard cubic topology cannot handle alone [G].

## Shared principles
The family relies on the mechanism, terms, and math defined in the parent [Marching Cubes Lookup and Configuration](2518-marching-cubes-lookup-and-configuration.md) [G].

## Subtopics

### [Marching Cubes on Structured Grids](6051-marching-cubes-on-structured-grids.md)
Marching Cubes on Structured Grids extracts a 3D polygonal mesh from a scalar field defined on a regular 3D grid by evaluating the field at grid vertices and applying the standard Marching Cubes topology lookup. It builds on [Marching Cubes Lookup and Configuration](2518-marching-cubes-lookup-and-configuration.md) by operating directly on the IJK coordinate space of the structured grid, mapping the resulting vertices back to the physical XYZ space. Unlike [Dual Grid Isosurface Extraction](10271-dual-grid-isosurface-extraction.md) which operates on cell centers, this method relies on vertex-centered data and standard cube topology.

### [Dual Grid Isosurface Extraction](10271-dual-grid-isosurface-extraction.md)
Dual Grid Isosurface Extraction extracts crack-free isosurfaces from cell-centered Adaptive Mesh Refinement (AMR) data by interpreting cell centers as vertices of a new dual grid, thereby avoiding the dangling nodes that cause discontinuities in standard vertex-centered Marching Cubes. It sets itself apart from other crack-fixing methods by using a rigorous tessellation scheme that ensures only vertices, edges, and complete faces are shared between cells.

### [Dual-Grid Non-Manifold Contouring](14936-dual-grid-non-manifold-contouring.md)
Dual-Grid Non-Manifold Contouring extracts non-manifold meshes from segmented volumes containing multiple materials by associating material attributes with voxel centers rather than grid cells. Unlike generalized marching cubes methods that require large lookup tables for multi-material topological cases, this approach avoids complex combinatorial logic by generating quadrilateral faces at the boundaries between adjacent voxels. It is specifically designed for scenarios with many materials where traditional cell-based contouring becomes computationally prohibitive due to the explosion of topological configurations.

### [Sparse and Hierarchical Grid Methods](21072-sparse-and-hierarchical-grid-methods.md)
Sparse and Hierarchical Grid Methods extract isosurfaces from data structures that are not uniform, such as sparse voxel grids or adaptive mesh refinement (AMR) trees, addressing the memory and computational inefficiency of applying standard Marching Cubes to dense, uniform grids. Unlike [Marching Cubes on Structured Grids](6051-marching-cubes-on-structured-grids.md) which assumes a dense, regular topology, these methods adapt the extraction topology to handle missing voxels, varying resolutions, or hierarchical transitions, often using dual-based approaches or specialized transition cells to maintain manifold connectivity.

### [Marching Octahedra](24312-marching-octahedra.md)
Marching Octahedra is an isosurface extraction method designed for data sampled on a Body-Centred Cubic (BCC) lattice. It substitutes octahedral cells for the tetrahedral cells of the BCC Delaunay complex to reduce the total number of polyhedral cells compared to Marching Tetrahedra, while maintaining topological consistency. It differs from [Marching Cubes on Structured Grids](6051-marching-cubes-on-structured-grids.md) by operating on the BCC lattice structure rather than a Cartesian grid, and from [Dual Grid Isosurface Extraction](10271-dual-grid-isosurface-extraction.md) by using primal octahedral cells rather than dual edges.

### [Configuration Table Generation for 18/6 and 26/6 Connectivity](24472-configuration-table-generation-for-18-6-and-26-6-connectivit.md)
This method pre-computes the combinatorial structure (arcs and loops) for all 256 possible voxel configurations within an 8-cube to ensure topological correctness (no holes) in iso-surface extraction. It specifically generates lookup tables for the connectivity pairs $(18, 6)$ and $(26, 6)$, allowing standard Marching Cubes algorithms to operate without modification. Unlike methods that require algorithmic changes to handle topology, this approach integrates directly into existing pipelines by providing pre-calculated local subdivisions.

#### Octree for Marching Cubes
- **Definition**: The 3D analogous structure of a quadtree, partitioning a 3D space region into eight subregions (octants) [S1].
- **Step**: Build the tree directly from the volume data. For non-regular grids (dimensions not power of two), subregions have different sizes as they partition cell regions [S1].

#### FCC Grid MC Adaptations
- **Definition**: Three adaptations of MC for preserving topology on a face-centered cubic (FCC) grid [S2].
- **Step**: First adaptation: Combine three partitioning schemes including Delaunay mesh partitioning. Second adaptation: Use tetrahedra mesh partitioning of the FCC grid [S2]. Third adaptation: Use rhombic dodecahedra partitioning [S2].

#### Modified Marching Hexahedra
- **Definition**: An isosurfacing method simplifying the BCC mesh into hexahedra, with one spine edge and one hexahedron per sample [S3]. A method for BCC lattices using hexahedral cells formed by diagonal edges, providing topological consistency with tetrahedral extraction [S3].
- **Step**: Form hexahedra using three diagonal directions as a basis; the hexahedron consists of six tetrahedra sharing the remaining diagonal direction as a spine [S3]. Apply new connectivity rules for face diagonals: if two vertices above (or below) are connected by an edge, they may not be separated by the isosurface; if not connected by an edge, they must always be separated [S3]. Perform symmetric case reductions based on rotations around the spine or flipping the spine end-over-end, rather than rotations around x, y, or z axes [S3]. In Case 13, add a vertex along the spine to avoid separating vertices connected by an edge [S3]. In all other cases, avoid adding vertices along the spine to keep triangle count down [S3].
- **Layout**: The hexahedron has 6 tetrahedra sharing a spine. Six edges from the primary and secondary lattice appear as diagonals of the faces of the hexahedra [S3].

#### Delaunay Complex for Isosurfacing
- **Definition**: The set of cells used for isosurface generation, defined as the spatial dual of the Voronoï diagram. Two vertices are connected if their Voronoï regions share a face [S3]. For Cartesian lattices, this yields the cubic cells of Marching Cubes [S3]. For BCC lattices, it yields a mesh of tetrahedra [S3].
- **Step**: Construct the mesh by connecting each sample to its nearest neighbours to form the Delaunay complex. For BCC, this results in a tetrahedral mesh [S3].
- **Pitfall**: Boundary cases at the edge of the primary lattice where the secondary lattice would stretch past the boundary [S3]. Handled by adding an extra layer of secondary lattice vertices off the boundary, with an assigned isovalue of 0 [S3].

## Background
The foundation of grid topology in isosurface extraction was established by Lorenson and Cline in 1987 with the introduction of the Marching Cubes algorithm, which defined the standard cubic cell topology and lookup tables [G]. Subsequent research addressed the limitations of this topology, particularly regarding cracks in hierarchical data and ambiguities in non-Cartesian lattices [G]. Strand and Stelldinger introduced adaptations for Face-Centered Cubic (FCC) grids using Delaunay, tetrahedral, and rhombic dodecahedra partitioning to preserve topology [S2]. Cui and Liu proposed Simplified Marching Cubes (SpMC) to reduce triangulation cases [S2]. For Body-Centred Cubic (BCC) lattices, the Delaunay complex was identified as the natural cell structure, leading to Marching Tetrahedra and later optimized variants like Marching Octahedra and Modified Marching Hexahedra to reduce triangle counts while maintaining consistency [S3]. The use of octrees for hierarchical data partitioning allows for efficient processing of non-regular grids [S1].

## Sources
[S1] Marching cubes technique for volumetric visualization accelerated with graphics processing units, https://doi.org/10.1007/s13173-012-0097-z, fetched 2026-10-26
[S2] Evaluation of Manifold Dual Contouring Algorithms Based on K-d Tree and Octree Data Structures, https://doi.org/10.31449/inf.v48i3.5420, fetched 2026-10-26
[S3] Isosurfaces on Optimal Regular Samples, https://doi.org/10.2312/vissym/vissym03/039-048, fetched 2026-10-29
