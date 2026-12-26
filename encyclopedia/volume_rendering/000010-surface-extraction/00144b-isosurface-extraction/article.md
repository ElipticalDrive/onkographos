# Isosurface extraction


## Overview
Isosurface extraction is the process of converting a discretized scalar field into an explicit polygonal mesh (typically triangles) representing the locus of points where the scalar value equals a specified threshold (isovalue) [S1, unofficial][S5, unofficial][S6, unofficial]. It solves the problem of visualizing internal structures or boundaries within volumetric data that are obscured by opacity in direct volume rendering, by isolating specific density or intensity levels [G]. What sets this family apart from direct volume rendering is the generation of a discrete geometric representation (mesh) that can be rendered using standard surface shading techniques, trading the ability to see through the volume for faster rendering of specific features and easier integration with geometry pipelines [S11, unofficial][S15, unofficial].

## Shared principles
All methods in this family operate on a discretized domain, typically a regular grid (Cartesian, octree, or tetrahedral) where each cell contains scalar values or occupancy states at its vertices or centers [G]. The core mechanism involves traversing the grid cells and evaluating the data to determine which parts of the domain constitute the surface [G].

1.  **Domain Traversal**: The algorithm iterates over the volume data structure [G]. For regular grids, this often involves checking each cell or voxel [G].
2.  **Surface Determination**: A criterion is applied to identify surface locations [G]. In [Isosurface extraction](30-isosurface-extraction.md), this involves comparing scalar values against a threshold (isovalue) to detect sign changes or equality [S3][S9, unofficial]. In [Blocky meshing](31-blocky-meshing.md), this involves checking occupancy states or material IDs to identify exposed boundaries [G].
3.  **Primitive Generation**: Geometric primitives (vertices, edges, faces) are generated based on the determined surface locations [G].
4.  **Mesh Coherence**: Adjacent primitives are merged or connected to form a coherent mesh, often requiring vertex merging to avoid duplicates and ensure watertightness [G].

## Subtopics

### [Isosurface Extraction API](836-isosurface-extraction-api.md)
Extracts surfaces from analytically defined or dynamically computed volumes using an adaptive octree and callback function, avoiding explicit grid allocation.

### [VESTA](900-vesta.md)
Constructs non-degenerate, closed 3D isosurfaces from voxel data by generating N-cycles from voxel configurations, resolving ambiguities to prevent holes.

### [Marching Squares](918-marching-squares.md)
The 2D counterpart to Marching Cubes, extracting 1D isolines from a 2D scalar field.

### [Extended CLCIR PLIC Reconstruction](954-extended-clcir-plic-reconstruction.md)
Reconstructs a Piecewise Linear Interface Concept (PLIC) plane for Volume of Fluid simulations on arbitrary polyhedral grids.

### [Point Cloud Extraction](1196-point-cloud-extraction.md)
Converts isosurfaces to point clouds by extracting vertices at edge intersections, skipping face generation.

### [Canonical Enumeration](1779-canonical-enumeration.md)
The baseline method for identifying active cells by sequentially visiting every cell and checking if the isovalue lies within the cell's scalar range.

### [Surface Properties and Estimation](2790-surface-properties-and-estimation.md)
Quantifies geometric, topological, and visual characteristics (normals, area, curvature) of extracted isosurfaces.

### [General-purpose Contour Extraction Routine Generator](3666-general-purpose-contour-extraction-routine-generator.md)
A code generator that produces JavaScript functions for extracting surfaces from multi-dimensional `ndarray` structures.

### [Dual Contouring 2D](3668-dual-contouring-2d.md)
Generates 2D polygonal meshes by placing a single vertex inside each grid cell, positioned via Quadratic Error Function (QEF) minimization.

### [THREAD System](3743-thread-system.md)
Reconstructs 3D surfaces from sequences of 2D medical image slices by tessellating between detected outlines.

### [DCX Mesh Extraction via UDF and Marching Cubes](3778-dcx-mesh-extraction-via-udf-and-marching-cubes.md)
Extracts meshes from BVH structures by computing an Unsigned Distance Field (UDF) and applying Marching Cubes.

### [Dual Isosurfacing with Analytical Trilinear Intersection](3798-dual-isosurfacing-with-analytical-trilinear-intersection.md)
Extracts topology of analytical isosurfaces defined by trilinear functions, using dynamic diagonal selection.

### [Domain Search Isosurface Extraction](3871-domain-search-isosurface-extraction.md)
Extracts surfaces from tetrahedral decompositions with explicit case-based vertex generation.

### [Incremental Contouring via Power Diagrams](4955-incremental-contouring-via-power-diagrams.md)
Progressively refines a Delaunay tetrahedralization to extract meshes from Signed Distance Fields (SDFs).

### [Dual Contouring and Surface Nets](6319-dual-contouring-and-surface-nets.md)
Places a single vertex inside each intersected cell to preserve sharp features, using QEF or centroid averaging.

### [Neural and Learning-based Extraction](6371-neural-and-learning-based-extraction.md)
Uses neural networks or differentiable optimization to extract meshes from implicit representations like NeRFs.

### [Cuberille](8276-cuberille.md)
Visualizes volume data by rendering individual voxels as opaque cubes, trading geometric smoothness for speed.

### [Dual Contouring Edge Normal Calculation](8397-dual-contouring-edge-normal-calculation.md)
Calculates surface normals for grid edges by averaging gradient-based normals of defining vertices.

### [Visualization and Rendering Techniques](8434-visualization-and-rendering-techniques.md)
Extracts explicit geometric representations to render specific internal structures, solving opacity accumulation issues.

### [Surface-following Marching Cubes with Blocking](8966-surface-following-marching-cubes-with-blocking.md)
Grows isosurfaces through adjacent spatial blocks using a point-insert 3D lookup cache for particle queries.

### [GPU and Shader-Based Extraction](9036-gpu-and-shader-based-extraction.md)
Performs extraction on the GPU using geometry shaders or compute units for real-time performance.

### [Grid Traversal and Data Structures](10325-grid-traversal-and-data-structures.md)
Adapts data structures and traversal logic for sparse, adaptive, or hierarchical scalar fields to avoid processing empty regions.

### [Multi-Isosurface and Generalized Contouring](10723-multi-isosurface-and-generalized-contouring.md)
Extends extraction to handle multiple thresholds, material types, or higher-dimensional spaces.

### [Unstructured and Arbitrary Grid Methods](11103-unstructured-and-arbitrary-grid-methods.md)
Extracts surfaces from non-regular domains like unstructured tetrahedral meshes or arbitrary polyhedral cells.

### [Interior Volume Tetrahedralization](11141-interior-volume-tetrahedralization.md)
Converts the interior of a discretized grid volume into a tetrahedral mesh, filling the space rather than just the surface.

### [Marching Tetrahedra and Decomposition](11174-marching-tetrahedra-and-decomposition.md)
Operates on a tetrahedral domain to resolve topological ambiguities inherent in cubic voxel decomposition.

### [Isosurface Level Configuration](11533-isosurface-level-configuration.md)
Specifies the scalar threshold value used to slice a discretized volume field for surface generation.

### [Multiresolution and Adaptive Extraction](11893-multiresolution-and-adaptive-extraction.md)
Extracts isosurfaces from hierarchical data structures (octrees) to balance fidelity and performance.

### [Memory and Performance Optimization](12239-memory-and-performance-optimization.md)
Optimizes memory usage and throughput via spatial partitioning, streaming buffers, and job scheduling.

### [Volume-to-Mesh Conversion](12671-volume-to-mesh-conversion.md)
Extracts triangle/quad meshes from SDFs or density grids, supporting adaptive refinement.

### [n-Dimensional and Hyper-surface Methods](13662-n-dimensional-and-hyper-surface-methods.md)
Generalizes extraction to arbitrary dimensions $n$, producing $(n-1)$-dimensional hyper-surfaces.

### [Marching Cubes for EB Generation](14133-marching-cubes-for-eb-generation.md)
Generates Embedded Boundary (EB) geometry on Cartesian grids using MC33 tables and exact edge intersections.

### [Contour Filtering](17678-contour-filtering.md)
Generates isocontours as a processing filter in visualization pipelines, often coupled with stripification.

### [Region-growing and Advancing Front](17871-region-growing-and-advancing-front.md)
Propagates a boundary from seed points, managing connectivity and surface continuity explicitly.

### [VolumetricFire Slice Contouring](18010-volumetricfire-slice-contouring.md)
Extracts isosurfaces by processing slices sequentially, maintaining an active edge list.

### [Topology-Preserving and Combinatorial Methods](18063-topology-preserving-and-combinatorial-methods.md)
Enforces global topological constraints or combinatorial rules to ensure manifold correctness.

### [Hermite Data Generation from Voxel Grid](18125-hermite-data-generation-from-voxel-grid.md)
Generates Hermite data (intersection positions and normals) for downstream surface reconstruction.

### [Marching Cubes (Lewiner variant)](18283-marching-cubes-lewiner-variant.md)
Resolves topological ambiguities by performing local topology tests on cube faces and interiors.

### [Batched Marching Cubes](19943-batched-marching-cubes.md)
Processes volume data in memory-constrained chunks along the X-axis with validity mask checks.

### [Isosurface Extraction via Ray Marching](20054-isosurface-extraction-via-ray-marching.md)
Identifies and renders boundaries per-pixel during ray traversal, allowing interactive isovalue updates.

### [Dual Isosurface Intersection](22472-dual-isosurface-intersection.md)
Computes 3-D lines formed by the intersection of two distinct isosurfaces from different scalar fields.

### [Surface representation](22781-surface-representation.md)
Renders extracted surface meshes as solid surfaces, distinct from volume or outline representations.

### [Contour and Line Extraction](22941-contour-and-line-extraction.md)
Identifies and renders 1D intersection curves or 2D boundary lines within volumetric data.

### [Occupancy-Based Dual Contouring](23057-occupancy-based-dual-contouring.md)
Converts neural occupancy functions into manifold meshes using auxiliary 2D points for normal computation.

### [Multi-Material Dual Contouring](23362-multi-material-dual-contouring.md)
Models solids with multiple materials by replacing binary occupancy signs with material indices.

### [Flying Edges Algorithm](23663-flying-edges-algorithm.md)
Generates surface contours by focusing on grid cell edges where intersections occur, designed for parallel execution.

### [Marching Cubes](23845-marching-cubes.md)
The de-facto standard algorithm generating triangular meshes from 3D scalar fields by processing cells cell-by-cell.

### [Transition Mesh Generation](23917-transition-mesh-generation.md)
Constructs triangle meshes for transition cells between adjacent blocks of different resolutions in octree-based systems.

### [Voxel Meshing](24266-voxel-meshing.md)
Computes SDFs at voxel corners in hybrid voxel-octrees to find zero level-sets across varying voxel densities.

### Fast Marching-Cubes-Style Volume Evaluation
An efficient and accurate volume evaluation method for grid-based level sets that computes the volume of implicitly represented shapes consistent with Marching Cubes surface reconstruction [S21, unofficial]. It utilizes rotational symmetry to combine redundant Marching Cubes cases and avoids explicitly forming local triangulations, using efficient volume computation formulae for pyramids and truncated prisms [S21, unofficial]. The method achieves second-order accuracy convergence and results perfectly consistent with volumes calculated directly from explicit Marching Cubes meshes [S21, unofficial].

### Mask-based Cutaways
A strategy for making inner contour surfaces visible by specifying which cells contribute to the contour surface using a mask [S22]. The mask argument can be a logical array with dimensions matching the data array argument, or a vectorized function returning logical values [S22]. Only cells for which the mask value is true at all eight vertices contribute to the contour surface [S22]. The mask argument can also specify separate masks for each level as a list of logical arrays or functions [S22].

### Vectorized Marching Cubes
Executes each operation on all cubes (or cubes with the same properties) simultaneously on the condition that there is no dependency among cubes [S22]. It vectorizes the determination of cases for each cube and vertices of triangles (bilinear interpolation) [S22]. It also vectorizes computation of table lookup index values; for example, for basic case 6 with face and internal ambiguities, it assigns logical variables `index1` and `index2` for each ambiguity and computes the combined index as `index = index1 + 2 * index2` [S22]. The prerequisite for vectorization is that there is no dependency between successive inputs and outputs [S22].

### Uncertainty Rendering using Texture
Creates a second texture surface that envelops the original isosurface geometry [S23]. The second texture surface is offset slightly from the original isosurface to prevent z-fighting or visual overlap issues [S23]. A stipple texture is mapped to this offset surface [S23]. The opacity of the stipple texture is varied based on the local data uncertainty value: high uncertainty results in high visibility, low uncertainty results in faint or absent texture [S23]. Unlike hue mapping, this method leaves the hue channel available for visualizing a second variate (e.g., temperature) on the isosurface [S23].

### Chunk-based terrain generation with marching cube seam handling
Allocates a chunk list and loops through chunk indices to set heightmap bounds (e.g., x from $2.0+(4i)$ to $6.0+(4i)$) [S24, unofficial]. It builds the heightmap, creates the chunk, and stores it in the list [S24, unofficial]. It links adjacent chunks for marching cubes seam handling by calling `setRightAdjacentChunks` and `setTopAdjacentChunks` for neighboring chunks [S24, unofficial]. Typical parameters include `CHUNK_NUM = 8` (8x8 chunks) and Perlin noise frequency of 0.2 [S24, unofficial].

### Isosurface Noise Removal
A pipeline step to remove small, isolated noise components from an isosurface extracted via marching cubes, resulting in a single connected component representing the main anatomical structure (e.g., brain cortex) [S25]. It applies a 3D discrete Gaussian smoothing filter (mask size 3x3x3) to the input scalar function to remove high-frequency noise without affecting major geometrical features [S25]. It extracts the isosurface using a marching cubes-like algorithm at a validated isovalue [S25]. It identifies multiple components in the resulting mesh, generates a half-edge data structure, distinguishes between different connected components, and selects the largest one as the clean surface [S25].

### Marching Cubes with Level-of-Detail Caching
Displays discrete wavelet objects using the marching cubes algorithm to provide a smooth surface [S26, unofficial]. A data cache manages triangles generated for each level of detail to avoid recomputation [S26, unofficial]. It selects the appropriate level of detail based on the distance between the object and the point of view, and the needed frame rate [S26, unofficial]. It checks if the required level of detail is present in the cache; if present, it uses cached triangles; otherwise, it extracts from wavelets [S26, unofficial]. During sculpture actions, it recomputes the surface only for the parts of the object modified by the tool [S26, unofficial].

### Multi-Label Marching Cubes
A method to generate meshes from dense volumetric labeled images, supporting anisotropic voxel dimensions and multiple label values simultaneously [S4, unofficial]. It accepts dense volumetric labeled images (e.g., uint32 segmentation) in C-order or Fortran-order arrays [S4, unofficial]. It supports anisotropy via a tuple (x, y, z) specifying relative scaling (e.g., (4,4,40)) [S4, unofficial]. It has a `close` boolean flag to close meshes touching the image boundary (default False) [S4, unofficial]. Memory consumption doubles in 64-bit mode if any axis exceeds specific limits (x>1023, y>1023, or z>511) due to a 32-bit format limitation [S4, unofficial]. It supports direct input from Crackle compressed volumes to avoid memory costs of the original image [S4, unofficial].

### Implicit Surface Evaluation
A Houdini node that creates an implicit surface by generating a discrete surface corresponding to the zero set of a given function defined on a 3D volume grid [S27, unofficial]. The `Resolution` parameter specifies the number of divisions used to compute the isosurface, influencing quality because volume values are interpolated from point values [S27, unofficial]. An example implicit function for a torus is $(X*X+Y*Y+Z*Z+.4*.4-.1*0.1)^2-4*.4*.4*(X*X+Y*Y)$ [S27, unofficial].

### Vectorial Volume Surface Rendering
A surface rendering technique for vectorial volumes where each material's distribution volume is treated as an independent binary-like volume to extract surfaces, avoiding the difficulty of defining a vectorial iso-value [S28]. It sets the iso-value to 0.5 and extracts surfaces from each material distribution volume [S28]. It assigns material color and transparency to the corresponding surface and renders the surfaces in the same scene [S28]. The algorithm detects surfaces for both the inside and outside of objects at borders because material probabilities are treated as independent volumes [S28]. It offers fast rendering (> 24 Fps) after extraction but reduces volumes to boundaries, losing internal information [S28].

### Flying Edges 3D Surface Extraction
Extracts a binary mask surface using the Flying Edges algorithm, which provides faster, memory-efficient, and artifact-free isosurfaces compared to traditional marching cubes [S29, unofficial]. It pads the binary mask array by 1 voxel on all sides to close surfaces that touch volume boundaries without shifting voxel centers [S29, unofficial]. It creates a `vtkImageData` from the padded mask, adjusting the origin by subtracting one spacing vector [S29, unofficial]. It instantiates `vtkFlyingEdges3D`, sets input data, and sets the isovalue to 0.5 [S29, unofficial]. It optionally applies WindowedSinc smoothing (15 iterations, 0.1 passband, boundary and feature edge smoothing disabled, coordinate normalization enabled) [S29, unofficial]. It computes vertex normals with consistency enforcement and splitting disabled to preserve manifold topology [S29, unofficial].

### Metaball Marching Cubes (Container)
A Unity MonoBehaviour that manages the evaluation of metaballs using a compute shader and a CubeGrid, generating a mesh from the resulting vertices and triangles [S30, unofficial]. In `Start()`, it initializes the CubeGrid with the current container instance and the compute shader [S30, unofficial]. In `Update()`, it evaluates all metaballs using the grid's `evaluateAll` method [S30, unofficial]. It clears the mesh associated with the MeshFilter component, assigns vertices and triangles from the grid, and recalculates mesh normals if `calculateNormals` is true [S30, unofficial]. Public fields include `safeZone`, `resolution`, `threshold`, `computeShader`, and `calculateNormals` [S30, unofficial].

### Probabilistic Marching Cubes
An edge-crossing probability based approach to predict underlying isosurface topology for uncertain data, where data uncertainty is characterized by probability distributions propagated through the isosurface extraction process [S31]. It derives a probabilistic version of the midpoint decider to resolve ambiguities that arise in identifying topological configurations [S31]. It designs probabilistic techniques for handling uncertainty in cell configurations for isosurface topology determination using vertex-based classification and edge-based classification methods to classify vertex signs [S31].

### Schmitz Vertex Approximation
Calculates an approximated vertex position for a row of isosurface intersections using a particle mass-point simulation based on Hermite data (intersection points and gradient vectors) [S32, unofficial]. It initializes center of mass `c` as the mean of all intersection points: `c += xPoints[i]; c /= pointsCount;` [S32, unofficial]. It iterates `MaxParticleIterations` times, calculating force on mass: `force += xNormal * -1 * Vector3.Dot(xNormal, c - xPoint);` for each intersection point `j` [S32, unofficial]. It dampens force by factor `1 - (float)i / MaxParticleIterations` and updates center: `c += force * damping / pointsCount;` [S32, unofficial]. The threshold is a squared magnitude threshold for force convergence [S32, unofficial]. If `pointsCount == 0`, it returns a zero vector to avoid division by zero [S32, unofficial]. It breaks the loop early if `force.sqrMagnitude < threshold` [S32, unofficial].

## Background
Isosurface extraction is a fundamental technique in scientific visualization and computer graphics. The most prominent algorithm in this family, Marching Cubes, was introduced by W. Lorensen and H. Cline in 1987 in the paper "Marching Cubes: A High Resolution 3D Surface Construction Algorithm" [S4, unofficial][S7, unofficial]. It became the de-facto standard meshing solution adopted by many surface meshing applications [S2, unofficial][S26, unofficial]. The implementation often relies on the marching cubes table provided by Paul Bourke and Cory Gene Bloyd [S4, unofficial].

The technique is widely used for 2D contour maps (elevation, pressure) and 3D isosurfaces (tissue surfaces from tomography, constant pressure or temperature in fluid flow, implicit surfaces from math and CAD) [S5, unofficial]. It is also used to generate 3D mesh surfaces that map points of constant light intensity within a calculated 3D distribution of a propagating wavefield [S20, unofficial]. In medical visualization, it is used to create 3D surface models of objects based on segmented boundaries, allowing for visualization and measurement of shape and size [S19, unofficial].

The basic contouring concept involves covering the plane (or space) with a grid of cells and checking if the function changes sign between adjacent cells or corners [S1, unofficial][S9, unofficial]. Linear interpolation is commonly used to approximate the position of the line segment ends on the edges, rather than placing them at the middle, to improve accuracy [S9, unofficial][S1, unofficial]. However, because the target function is not necessarily linear, it cannot find the exact intersection point. The error of the simple contour never exceeds half of the cell's diagonal [S1, unofficial][S9, unofficial].

Dual Contouring emerged as a conceptual counterpart, swapping the roles of cubes and edges compared to Marching Cubes [S1, unofficial][S9, unofficial]. While Marching Cubes places segments edge-to-edge, Dual Contouring places segments cube-to-cube, allowing for better preservation of sharp features [S1, unofficial][S9, unofficial][S2, unofficial].

## Sources
[S1] Interactive explanation of marching cubes and dual contouring, http://wordsandbuttons.online/interactive_explanation_of_marching_cubes_and_dual_contouring.html, fetched 2026-10-26 (unofficial)
[S2] Analytic Marching: An Analytic Meshing Solution from Deep Implicit Surface Networks, https://arxiv.org/abs/2002.06597v1, fetched 2026-10-26 (unofficial)
[S3] Resolution Adaptive Volume Sculpting, https://doi.org/10.1006/gmod.2001.0558, fetched 2026-10-26
[S4] seung-lab/zmesh, https://github.com/seung-lab/zmesh, fetched 2026-10-26 (unofficial)
[S5] Visualization and Data Analysis for High-Performance Computing, https://doi.org/10.2172/1329547, fetched 2026-10-26 (unofficial)
[S6] cjcamp16/sciviz-paraview, https://github.com/cjcamp16/sciviz-paraview, fetched 2026-10-26 (unofficial)
[S7] emmanueladutwum123/nerf-from-scratch, https://github.com/emmanueladutwum123/nerf-from-scratch, fetched 2026-10-26 (unofficial)
[S8] skanderzoghlami/QT-Project-Surfaces-Implicites-Marching-Cube-Sphere-Tracing, https://github.com/skanderzoghlami/QT-Project-Surfaces-Implicites-Marching-Cube-Sphere-Tracing, fetched 2026-10-26 (unofficial)
[S9] Interactive explanation of marching cubes and dual contouring, https://github.com/guevara/read-it-later/issues/8884, fetched 2026-10-26 (unofficial)
[S10] mesh-voxelization/README.md at master, https://github.com/davidstutz/mesh-voxelization/blob/master/README.md, fetched 2026-10-26 (unofficial)
[S11] A Parallel, Feed-Forward Volume Rendering Algorithm, https://www.cs.unc.edu/techreports/91-029.pdf, fetched 2026-10-27 (unofficial)
[S12] Adding 3D isosurface visualization, https://github.com/trixi-framework/Trixi.jl/pull/1076, fetched 2026-10-27 (unofficial)
[S13] leonhardrobin/svraster-win10, https://github.com/leonhardrobin/svraster-win10, fetched 2026-10-27 (unofficial)
[S14] Medical Visualization & Volume Rendering, https://sbme-tutorials.github.io/2019/CG/notes/7-week7.html, fetched 2026-10-27 (unofficial)
[S15] Volume Rendering, https://docslib.org/doc/4315965/volume-rendering, fetched 2026-10-28 (unofficial)
[S16] elyssov/prometheus-engine, https://github.com/elyssov/prometheus-engine, fetched 2026-10-28 (unofficial)
[S17] The Principles and Practice of Computed Tomography Volume Rendering, https://www.flyriver.com/g/ct-volume-rendering, fetched 2026-10-28 (unofficial)
[S18] Isosurfaces and slicing on the animated field, pages 19/20, https://github.com/sarmatas00/engine-bench/pull/18, fetched 2026-10-28 (unofficial)
[S19] Llama version of Ct Volume Rendering, https://www.flyriver.com/l/ct-volume-rendering, fetched 2026-10-29 (unofficial)
[S20] Fourier Vases | Almost looks like work, https://jasmcole.com/2015/04/26/fourier-vases/, fetched 2026-10-29 (unofficial)
[S21] Fast Marching-Cubes-Style Volume Evaluation for Level Set Surfaces, https://core.ac.uk/download/604058045.pdf, fetched 2026-10-27 (unofficial)
[S22] Computing and Displaying Isosurfaces inR, https://doi.org/10.18637/jss.v028.i01, fetched 2026-10-27
[S23] Uncertainty Visualization Methods in Isosurface Rendering, https://doi.org/10.2312/egs.20031054, fetched 2026-10-26
[S24] Dean904/Senior-Project-Volumetric-Rendering, https://github.com/Dean904/Senior-Project-Volumetric-Rendering, fetched 2026-10-26 (unofficial)
[S25] Hierarchical Isosurface Segmentation Based on Discrete Curvature, https://inria.hal.science/inria-00537470v1, fetched 2026-10-26
[S26] https://www.scitepress.org/PublishedPapers/2006/13546/pdf/index.html, fetched 2026-10-27 (unofficial)
[S27] Implicit Surfaces and Volumes - Houdini Tech Blog, https://marcelpadilla.com/Houdini_Tutorial/tutorials/intermediate/implicit-surfaces/, fetched 2026-10-29 (unofficial)
[S28] A multivolume visualization method for spatially aligned volumes after 3D/3D image registration, https://doi.org/10.1016/j.irbm.2011.01.040, fetched 2026-10-26
[S29] kadmielp/MRI3D, https://github.com/kadmielp/MRI3D, fetched 2026-10-26 (unofficial)
[S30] dario-zubovic/metaballs, https://github.com/dario-zubovic/metaballs, fetched 2026-10-26 (unofficial)
[S31] Evaluation of Manifold Dual Contouring Algorithms Based on K-d Tree and Octree Data Structures, https://doi.org/10.31449/inf.v48i3.5420, fetched 2026-10-26
[S32] theSoenke/ProceduralTerrain, https://github.com/theSoenke/ProceduralTerrain, fetched 2026-10-27 (unofficial)
