# Adaptive Mesh Refinement (AMR) Data Structures


## Overview
Adaptive Mesh Refinement (AMR) data structures represent volumetric data using a hierarchical partitioning of the domain, where resolution is increased locally in regions of interest rather than uniformly across the entire volume [S1][S2, unofficial][S3, book]. This approach solves the prohibitive storage and computational costs associated with uniform high-resolution grids for multi-scale phenomena, enabling efficient rendering and analysis of large, sparse datasets [S1, S7]. Unlike sibling methods such as [Tetrahedral Mesh Representation](10537-tetrahedral-mesh-representation.md) which rely on unstructured simplicial elements, or [Point Cloud Density Evaluation](1743-point-cloud-density-evaluation.md) which uses implicit fields, AMR structures explicitly maintain a hierarchy of grid cells (often hexahedral or tetrahedral) with defined topological relationships between refinement levels [S1][G].

## Shared principles
All methods in this family share the following mechanisms and mathematical foundations:
1. **Unstructured Topology:** Data is stored in elements (tetrahedra, hexahedra, cells) defined by arbitrary vertex positions, rather than a regular lattice. [G]
2. **Adaptive Resolution:** The domain is partitioned hierarchically or locally refined based on error metrics, gradient magnitudes, or feature density. [G]
3. **Basis Function Evaluation:** Scalar values at query points are computed using basis functions defined over the elements. [G]
4. **Ray-Element Intersection:** Rendering requires determining the entry and exit points of rays through element shapes. [G]
5. **Continuity and Regularization:** In differentiable rendering contexts, maintaining mesh validity (non-inverted elements) is critical. [G]

## Subtopics

### [TET-AMR Data Structure](1094-tet-amr-data-structure.md)
A forest of tetrahedral refinement trees designed to store unstructured volume data at all refinement levels, enabling efficient point location and ray traversal during direct volume rendering. It stores child counts, direct face neighbors, and associated scalars for each element, and uses a bounding volume hierarchy over the coarse mesh to identify which refinement trees to sample from.

### [Homogeneity-Based KD-Tree Construction](1325-homogeneity-based-kd-tree-construction.md)
Constructs a hierarchical KD-tree for AMR datasets to enable efficient ray traversal and rendering without replicating cells into a voxel grid. It solves the memory waste and performance penalties of homogeneous page tables by grouping same-level cells into axis-aligned patches.

### [Redundant coarse data bridging](11016-redundant-coarse-data-bridging.md)
Eliminates geometric cracks and holes between refinement levels in AMR datasets. It solves topological discontinuity by reusing coarse-level data points that are typically unused during post-analysis to bridge adjacent levels. Unlike the stitching cells algorithm, which constructs new unstructured geometry across levels, this method capitalizes on the existing spatial overlap inherent in patch-based AMR structures.

### [VisIt UCD Conversion](11172-visit-ucd-conversion.md)
Converts AMR data into Unstructured Cell Data (UCD) format to enable visualization using standard tools like VisIt. It solves the problem of incompatibility between hierarchical AMR structures and conventional unstructured grid renderers by generating a static mesh representation. Unlike methods that preserve hierarchical connectivity for efficient traversal, this approach flattens the AMR hierarchy into a flat unstructured grid, sacrificing the implicit connectivity and hierarchical acceleration structures inherent to AMR.

### [BSAMR Data Representation and SFC Indexing](12139-bsamr-data-representation-and-sfc-indexing.md)
BSAMR (Block-Structured AMR) is a hierarchical data structure for time-series volume data where each time step contains a sequence of nested Level of Detail (LOD) grids. It solves the problem of efficiently indexing and storing adaptive mesh refinement data by mapping 3D spatial positions of voxel groups (bricks) to unique 1D indices using Space-Filling Curves (SFC). Unlike unstructured AMR methods that rely on complex tree traversals, BSAMR maintains a strict nested hierarchy where coarser LODs fully cover the domain, ensuring no empty space and enabling out-of-core access patterns.

### [Interpolation and reconstruction methods](17874-interpolation-and-reconstruction-methods.md)
Defines how scalar values are estimated at arbitrary query points within unstructured, hierarchically refined AMR datasets for volume rendering [G]. It solves the problem of mapping discrete, non-uniform cell data to continuous ray samples while maintaining visual continuity across level boundaries [G]. Unlike sibling methods that rely on virtual cells, surface propagation, or specific tree structures (e.g., [Adaptive Octree Construction](830-adaptive-octree-construction-with-2-1-balance-and-surface-pr.md), [TET-AMR](1094-tet-amr-data-structure.md)), this family focuses on the mathematical basis functions and temporal consistency required to stitch multi-level data seamlessly [G].

### [Octree-based hierarchical structures](19897-octree-based-hierarchical-structures.md)
Covers methods that represent volume data using recursive 3D space subdivision into octants to enable adaptive resolution [G]. It concentrates detail in regions of interest, avoiding the prohibitive storage costs of uniform grids for complex multi-scale volumetric data [G].

### [Composite Template Construction and Synchronization](20212-composite-template-construction-and-synchronization.md)
A two-step preprocessing method for compositing and synchronizing AMR data from a series of timesteps to enable query-driven visualization on a common grid hierarchy. It solves the problem of temporal disparities in spatial refinement, where the disparity of cell refinement between grid hierarchies at a fixed spatial location across timesteps prevents the simultaneous evaluation of data necessary for many visualization algorithms. Unlike temporally sequential methods that render individual timesteps as an animation, this method presents important features from multiple timesteps in a single, meaningful image (multitemporal visualization). It differs from independent grid treatment or physical combination by preserving the greatest refinement from each timestep and providing a consistent basis for mapping across timesteps.

### [AMR Grid Hierarchy & Time-stepping](20298-amr-grid-hierarchy-time-stepping.md)
Defines the structural organization and temporal evolution of AMR data, where the domain is partitioned into a nested hierarchy of successively refined axis-aligned grids. It solves the problem of managing multi-resolution data consistency and temporal synchronization, ensuring that finer grids advance at appropriate rates relative to coarser grids while maintaining physical accuracy through data synchronization. It sets itself apart from sibling methods by explicitly defining the recursive time-stepping logic and the "proper nesting" topological constraint that governs how grids of different refinement levels interact, whereas siblings like [Octree-based hierarchical structures](19897-octree-based-hierarchical-structures.md) focus on spatial indexing and [Interpolation and reconstruction methods](17874-interpolation-and-reconstruction-methods.md) focus on value estimation [G].

### AMR with 3DTM
A technique rendering AMR data using 3DTM, partitioning the volume into axis-aligned bricks of the same level of resolution [S1]. It extends the AMR tree-based 3DTM to render large and sparse data sets [S1].

### Subdivision for Cell-Centered AMR Boundaries
A challenge in cell-centered AMR where stitching across boundaries requires unstructured mesh geometry because dual grids do not align across levels [S2, unofficial]. This approach (subdividing into tets/hexes) is contrasted with the paper's basis function method which avoids subdivision [S2, unofficial].

### hp-adaptive Finite Element (FE) Data Handling
A discretization approach where the physical domain $\Omega$ is divided into a compatible mesh $M$ with $N$ elements. $h$-adaptive methods vary element size ($h$-refinement), $p$-adaptive methods vary the order of basis functions ($p$-refinement), and $hp$-adaptive methods combine both to increase convergence order [S3, book]. The mesh $M$ is defined as the union of $N$ elements: $M = \bigcup_{i=1}^{N} e_i$, where $e_i$ is the $i$-th element [S3, book]. Mapping functions transform coordinates from reference space to world space [S3, book]. The current implementation only handles transformations including rotation, translation, reflection, and scaling, excluding non-linear mappings [S3, book]. In Discontinuous Galerkin methods, the solution is computed separately for each element, meaning the solution can be discontinuous at element boundaries [S3, book].

### Feature Tree for AMR
A data structure describing how connected components of an isosurface change as AMR refinement levels are successively added, allowing tracking of isosurface components over time [S4, unofficial]. Nodes in the tree represent connected components of an isosurface [S4, unofficial]. Each level in the tree corresponds to a level in the AMR hierarchy [S4, unofficial]. The tree describes whether a connected component splits or merges when considering a finer hierarchy level [S4, unofficial].

### Ghost Cell Layer for Interpolation
A specific application of ghost cells where a layer of ghost cells is created around each patch containing values of neighboring cells from other patches, used to ensure correct interpolation at patch boundaries when abutting patches are at the same refinement level [S5, unofficial]. When abutting patches are at the same refinement level, create a layer of ghost cells around each patch. Populate these ghost cells with values of neighboring cells from the other patches [S5, unofficial]. For hanging nodes at the boundary of patches at different refinement levels, interpolation is done incorrectly in VisIt, resulting in cracked isosurfaces [S5, unofficial]. Cracked isosurfaces do not occur when abutting patches are at the same refinement level because the ghost cell layer allows for correct interpolation [S5, unofficial].

### Persistent Object Storage
A custom serialization protocol to store and retrieve analysis objects (like clumps) between sessions without storing the entire AMR grid hierarchy, by storing a physical description of the object and a unique dataset ID [S6]. Replicate the parameters used to create the AMRData object (e.g., radius and center of a sphere) to form a physical description of the object [S6]. Store the object description in a standalone file or local data store [S6]. Maintain a persistent per-user storage file containing unique IDs for all 'known' datasets, updating these IDs when new datasets are opened [S6]. Upon retrieval, look up the unique ID affiliated with the stored object, open the corresponding dataset, and return the object to the user [S6]. Standard Python 'pickle' is greedy and stores affiliated data like the entire AMR grid hierarchy, parameter files, and user-space variables, leading to large storage sizes [S6].

### Adaptive Coarsening of AMR Grids
Reduces dataset size by merging or removing cells in regions where physical properties show little variation, while preserving regions with high variation [S7]. Define important regions as areas where observed physical properties vary greatly; these are excluded from coarsening [S7]. Subject regions where observed physical properties do not vary to coarsening [S7]. Apply coarsening to a flattened uniform grid to produce a multi-resolution grid frame following AMR hierarchy properties [S7]. On the Argon Bubble dataset, coarsening reduces a timestep from 25 million cells to 5 levels of refinement with 8.6 million cells, yielding ~65% storage savings [S7].

### AMR Contribution Grid Construction
Construction of an AMR Cartesian contribution grid from a density distribution to accelerate direction-dependent integrations [S8, unofficial]. It places spatial resolution in dense, non-uniform regions [S8, unofficial]. Subdivide a cell if its maximum hydrogen number density satisfies $n_{H,\max} \geq n_{H,PDR}$ AND its relative density variation satisfies $(n_{H,\max} - n_{H,\min})/n_{H,\max} \geq 1\%$ [S8, unofficial]. Otherwise, retain as a leaf cell [S8, unofficial]. $n_{H,PDR}$: Minimum PDR density for refinement, set to $1 \text{ cm}^{-3}$ [S8, unofficial].

## Background
Adaptive Mesh Refinement (AMR) originated in computational fluid dynamics and astrophysics to handle multi-scale phenomena efficiently [G]. Early implementations used octrees to encode hierarchical volume "bricking" for multiresolution data representation [S1]. Kähler and Hege extended this by rendering AMR data using 3D Texture Mapping (3DTM), partitioning the volume into axis-aligned bricks of the same resolution level [S1]. Gao et al. proposed parallel multiresolution techniques to accelerate large dataset visualization [S1]. Wavelet compression was also employed by Nguyen et al. and Guthe et al. to split 3D data into small blocks for compression and on-the-fly level-of-detail extraction [S1]. In the context of volume rendering, challenges such as stitching across boundaries in cell-centered AMR data led to the development of unstructured mesh geometry approaches (subdividing into tets/hexes) and basis function methods that avoid subdivision [S2, unofficial]. VisIt implements ghost cell layers to address cracked isosurfaces at patch boundaries [S5, unofficial]. UCD conversion addresses interoperability between hierarchical AMR structures and conventional unstructured grid renderers [S2, unofficial]. Recent developments include composite template construction for multitemporal visualization [S1], and hp-adaptive finite element methods for high-order surface isocontouring [S3, book].

## Sources
[S1] Volume Visualization: A Technical Overview with a Focus on ..., https://pmc.ncbi.nlm.nih.gov/articles/PMC3138940/, fetched 2026-10-27
[S2] CPU volume rendering of adaptive mesh refinement data, https://www.researchgate.net/publication/321321949_CPU_volume_rendering_of_adaptive_mesh_refinement_data, fetched 2026-10-26 (unofficial)
[S3] Interactive Isocontouring of High-Order Surfaces, https://doi.org/10.4230/dfu.vol2.sciviz.2011.276, fetched 2026-10-29 (book)
[S4] Visualization Tools for Adaptive Mesh Refinement Data, https://digital.library.unt.edu/ark:/67531/metadc894061/, fetched 2026-10-26 (unofficial)
[S5] Visualization of Scalar Adaptive Mesh Refinement Data, https://digital.library.unt.edu/ark:/67531/metadc901373/?q=adaptive mesh refinement visualization ray casting, fetched 2026-10-28 (unofficial)
[S6] YT: A Multi-Code Analysis Toolkit for Astrophysical Simulation Data, https://digital.library.unt.edu/ark:/67531/metadc834104/?q=fluid simulation volume rendering, fetched 2026-10-28
[S7] Query-Driven Visualization of Time-Varying Adaptive Mesh Refinement Data, https://digital.library.unt.edu/ark:/67531/metadc897115/?q=amr volume rendering, fetched 2026-10-28
[S8] RAYTHEIA: A high-performance ray-tracing algorithm for three-dimensional direction-dependent equations in astronomical simulations, https://arxiv.org/pdf/2605.09882, fetched 2026-10-24 (unofficial)
