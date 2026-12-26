# Voxelization


## Overview
Voxelization is the process of converting continuous geometric primitives, procedural functions, or sampled datasets into a discrete, regular 3D grid of volumetric elements (voxels) [S1, S3][S9, unofficial]. It solves the problem of representing arbitrary spatial data in a format suitable for direct volume rendering, spatial indexing, or physics simulation, where operations must be performed on a fixed lattice [S9, unofficial]. What sets voxelization apart from its siblings is its focus on the *generation* of the spatial grid itself, whereas [Procedural and implicit volumes](13-procedural-and-implicit-volumes.md) often evaluate functions on-the-fly, [Acquisition](14-acquisition.md) focuses on sensor data capture, and [Simulation output](15-simulation-output.md) deals with the results of physical solvers [G].

## Shared principles

## Subtopics

### [VoxelGrid from Mesh (Fill Method)](1013-voxelgrid-from-mesh-fill-method.md)
Converts a triangular mesh into a solid voxel grid by computing a surface occupancy map and filling enclosed voids using morphological operations. It is chosen when a watertight, solid representation is required from a surface mesh, distinguishing it from surface-only methods.

### [Voxel Grid Data Generation Pipeline](1208-voxel-grid-data-generation-pipeline.md)
Iterates through sequential scans to generate voxel grids, handling occlusion and marking invalid voxels based on pose transformations. It solves the problem of creating valid volumetric representations from sparse data by filtering scans with insufficient labeled points and explicitly tracking invalid voxels.

### [Voxel Carving](1213-voxel-carving.md)
Creates a dense, filled voxel grid of a given shape by intersecting the viewing frustums of multiple cameras, unlike surface-only voxelization methods that create occupied voxels only on the geometry boundary. It reconstructs a volumetric representation from 2D depth maps or silhouettes by iteratively marking voxels as occupied based on visibility constraints.

### [Virtual Voxel](1987-virtual-voxel.md)
A rasterization-based renderer that enables real-time visualization of massive voxel scenes (up to $4^{12}$ resolution) by combining virtual texture and virtual geometry concepts. It renders voxels as points to a visibility buffer to select levels of detail based on camera position, streams appropriate data into GPU memory, and stores data linearly to allow efficient real-time modification.

### [Implicit Surface Voxelization](2379-implicit-surface-voxelization.md)
Converts a continuous implicit surface definition into a discrete volumetric representation by rasterizing bounding rectangles and evaluating the implicit function in a pixel shader. It differs from mesh-based voxelization methods by avoiding geometric intersection tests, instead relying on function evaluation at sample points, which allows it to handle arbitrarily complex surfaces provided the shader supports sufficient instruction length.

### [Textured Mesh to Volumetric Attribute Voxelization](2760-textured-mesh-to-volumetric-attribute-voxelization.md)
Samples texture maps into voxel space to produce volumetric attributes, converting a textured mesh asset into a structured 3D grid containing material properties such as base color, metallic, and roughness. It solves the problem of generating a volumetric representation with surface attributes from unstructured polygonal geometry, distinguishing itself from binary occupancy voxelization by explicitly mapping texture data to 3D voxel coordinates.

### [View-Adaptive Voxelization](3313-view-adaptive-voxelization.md)
A GPU-friendly, real-time technique for rendering homogeneous media defined by particles (e.g., SPH fluids) by computing view-adaptive binary voxelizations with on-the-fly compression. It solves the problem of high-resolution volumetric data exceeding available GPU memory by splitting the screen into tiles, voxelizing each tile at full resolution, and immediately compressing the result into a span-based surface representation before discarding the voxel grid.

### [Sparse and Hierarchical Structures](4391-sparse-and-hierarchical-structures.md)
Address the prohibitive memory and computational costs of dense uniform voxel grids by storing only occupied regions and varying resolution based on local complexity [G]. This family sets itself apart from dense voxelization methods by prioritizing sparsity and hierarchical organization, distinguishing it from [Voxel Grid Optimization](4131-voxel-grid-optimization.md) by encompassing the fundamental structural representation rather than just post-hoc compression techniques [G].

### [Asynchronous Voxel Update](5692-asynchronous-voxel-update.md)
Decouples the frequency of voxel grid regeneration from the rendering frame rate to leverage temporal coherency in scenes with static or slowly moving geometry and lighting. Unlike synchronous voxelization methods that update the volume data every frame, this approach updates the voxel world at a lower, configurable frequency, trading geometric accuracy for significant performance gains.

### [Parametric Surface Voxelization](6032-parametric-surface-voxelization.md)
Converts a parametric surface into a voxel grid by rasterizing its parameter domain in the vertex shader rather than the 3D object space. It builds a boodle of points covering the parametric field and processes them as vertices to rapidly generate volumetric data.

### [Volumetric Attribute and Density Formation](6304-volumetric-attribute-and-density-formation.md)
The family of methods responsible for computing the scalar (density/opacity) and vector (color, normal, physical) values assigned to voxels after spatial discretization [G]. It solves the problem of translating geometric, procedural, or multi-modal source data into a physically meaningful volumetric field suitable for Direct Volume Rendering (DVR) or simulation [G]. It differs from its siblings [Interior Voxelize](995-interior-voxelize.md) and [Shell-based Voxelization](1748-shell-based-voxelization.md) by focusing on the *value* assigned to occupied voxels rather than just their existence [G].

### [Voxel Volume Rendering](6488-voxel-volume-rendering.md)
Renders a 3D scalar field directly by projecting light absorption and emission through a discretized grid of voxels, visualizing internal density variations without surface extraction. It solves the problem of visualizing volumetric data by mapping opacity and color at voxel locations, relying on ray shooting through the volume rather than polygon intersection checks.

### [GPU and Parallel Acceleration Voxelization](6878-gpu-and-parallel-acceleration-voxelization.md)
Encompasses methods that accelerate the conversion of continuous geometric primitives or procedural data into discrete 3D voxel grids by leveraging parallel processing architectures, primarily GPUs via rasterization pipelines and compute shaders, and CPUs via multi-threading. It solves the performance bottleneck of naive voxelization by distributing workload across multiple processing units, utilizing techniques such as atomic operations, MSAA rasterization, and thread pools.

### [Specific Data Formats and Primitives](7148-specific-data-formats-and-primitives.md)
Encompasses the specific data structures, formats, and primitive types used to represent volumetric data after voxelization, ranging from binary bitmasks to JSON schemas and analytic functions [G]. It solves the problem of how to store, index, and access the discrete or continuous volumetric representation generated by the parent [Voxelization](12-voxelization.md) methods [G]. What sets this family apart is its focus on the *representation* layer rather than the *generation* layer; while siblings like [Voxel Carving](1213-voxel-carving.md) determine *which* voxels are occupied, this family determines *how* they are stored and accessed [G].

### [Solid Volume Accumulation via Sphere-Box Intersection](7681-solid-volume-accumulation-via-sphere-box-intersection.md)
Computes the exact volume of the intersection between a sphere (defined by a center point and radius) and an axis-aligned voxel box, accumulating these values into a discrete voxel grid.

### [Analytic and Algebraic Methods](7913-analytic-and-algebraic-methods.md)
Convert continuous geometric descriptions into discrete volumetric representations suitable for rendering [G]. This family encompasses techniques that evaluate geometric properties or algebraic constraints directly, distinguishing itself from rasterization-based or purely sampling-driven siblings like [Voxel Grid Data Generation Pipeline](1208-voxel-grid-data-generation-pipeline.md) and [Voxel Carving](1213-voxel-carving.md) [G].

### [Mesh Topology and Robust Digitization](8496-mesh-topology-and-robust-digitization.md)
Converts polygon meshes into discrete volumetric representations (voxel grids) while prioritizing topological validity and robustness against geometric defects [G]. Unlike standard rasterization which may produce gaps or artifacts on non-watertight or low-quality meshes, these techniques enforce structural integrity, ensuring the resulting volume accurately reflects the mesh's interior or surface connectivity [G].

### [Gaussian Voxelization](8884-gaussian-voxelization.md)
Converts continuous 3D Gaussian primitives into discrete voxel grid representations for efficient neural processing, collision detection, or physics simulation. Unlike sibling methods that process raw point clouds or mesh surfaces, this family explicitly handles the probabilistic nature of Gaussians, using their covariance and opacity to determine voxel occupancy, feature aggregation, or spatial subdivision.

### [Coverage Factor Voxelization](9079-coverage-factor-voxelization.md)
Computes a scalar-valued volumetric representation where each voxel stores the percentage of its volume covered by a geometric object, rather than a binary inside/outside flag. It derives these coverage values from a finer-resolution binary solid voxelization. It is distinguished from sibling methods by providing continuous density estimates via an octree-based aggregation of sub-voxel samples, offering 64× supersampling.

### [Triangle-Parallel Solid Voxelization](9770-triangle-parallel-solid-voxelization.md)
A data-parallel algorithm that maps a triangular mesh to a discrete 3D voxel grid by dedicating one processing thread (or work-item) to each triangle. It solves the problem of efficiently determining which voxels are enclosed by a surface without iterating over the entire voxel grid. Unlike sibling methods that parallelize over voxels, this method skips voxels outside the triangle's Axis-Aligned Bounding Box (AABB).

### [Surface Voxel Texture Update](10886-surface-voxel-texture-update.md)
Converts discrete surface voxel data into a GPU-accessible 2D texture format for volume rendering.

### [Voxel Generation with Diffusion Models](10976-voxel-generation-with-diffusion-models.md)
Uses Denoising Diffusion Probabilistic Models (DDPM) to synthesize novel 3D shapes represented as discrete voxel grids. It solves the challenge of generating highly structured volumetric data with realistic outlines and interior details, which is difficult for standard generative models due to the discrete and high-dimensional nature of voxel tensors.

### [Voxel Operations and Tests](11227-voxel-operations-and-tests.md)
Defines the mechanisms for querying, testing, and manipulating discrete voxel data structures after they have been generated [G]. It solves the problem of mapping continuous geometric primitives, point clouds, or logical operations onto a discrete volumetric grid to determine occupancy, connectivity, or attribute values [G]. It differs from its siblings in [Voxelization](12-voxelization.md) by focusing on post-generation analysis (e.g., "is this point inside?") and data manipulation (e.g., block transfers) rather than the initial rasterization or marching cubes process that creates the grid [G].

### [Rasterization and Projection](11836-rasterization-and-projection.md)
Covers methods that map continuous 3D geometry or volumetric data onto discrete representations (voxel grids or 2D projection planes) using rasterization principles or geometric projection. It solves the problem of converting vector or analytic inputs into grid-based formats suitable for volume rendering, tomographic simulation, or neural rendering initialization [G]. It differs from [Voxel Carving](1213-voxel-carving.md) by typically using direct geometric intersection or shader-based coverage rather than multi-view silhouette intersection, and from [Implicit Surface Voxelization](2379-implicit-surface-voxelization.md) by relying on explicit rasterization pipelines [G].

### [USD Voxel Asset Authoring](12531-usd-voxel-asset-authoring.md)
Exports discrete voxel data as a USD asset using `UsdGeom.PointInstancer` to represent individual voxel instances. It persists voxelized point cloud data into a standardized, metadata-rich format that supports live updates, collision detection, and metadata persistence. It differs from direct array-based voxelization methods by leveraging USD's instancing capabilities to store sparse voxel positions and attributes efficiently, rather than dense grid arrays.

### [Reconstruction and Segmentation](12558-reconstruction-and-segmentation.md)
Encompasses methods that generate structured 3D volumetric data from disparate sources (images, point clouds, component files, or mathematical bases) and methods that partition that volume into semantic or spatial regions for efficient rendering or analysis [G]. It solves the problem of transforming raw or partial data into a coherent, addressable voxel grid suitable for volume rendering, while simultaneously enabling localized interaction or optimization through segmentation [G].

### [Image-based Voxelization](12822-image-based-voxelization.md)
Converts a sequence of flat 2D images (PNG, JPG, JPEG) into a 3D voxel geometry, where the image index defines the depth axis and pixel coordinates define the lateral axes. It differs from [Voxel Carving](1213-voxel-carving.md) by directly mapping pixel presence to voxel existence without requiring a pre-existing 3D mesh or camera projection, and from [Image-to-Voxel Heightmap Generation](12828-image-to-voxel-heightmap-generation.md) by treating the image stack as a volumetric block rather than a surface heightfield.

### [Point Generation from Voxel Grid](13038-point-generation-from-voxel-grid.md)
Converts active voxels from a voxel tree into a discrete set of 3D points for rendering or simulation. It differs from full active-voxel iteration by implementing a subsampling strategy when the number of active voxels in a leaf node exceeds a specified limit, ensuring bounded output size per leaf.

### [Voxelization of Delaunay Cover](13421-voxelization-of-delaunay-cover.md)
Generates a volumetric representation by discretizing 3D space using a Centroidal Voronoi Tessellation (CVT) derived from a set of input points, often used for surface reconstruction and neural implicit field optimization. Unlike uniform grid voxelization, it provides a regular, optimized, and manifold-preserving discretization that adapts density to the geometry.

### [Generalized Voxelization with Non-Cubic Elements](14317-generalized-voxelization-with-non-cubic-elements.md)
Approximates a 3D polygonal object $O$ using a discrete set of elements $P$ from a predefined palette, where each element is bounded by and contained within a single voxel $V$ of a regular grid. Unlike standard voxelization which assigns binary values (empty/full) to cubic voxels, this approach minimizes approximation error by selecting the best-fitting non-cubic shape from the palette for partial intersections, without increasing memory occupation.

### [Flood Fill Voxelization](14589-flood-fill-voxelization.md)
A GPU-based algorithm that completes an incomplete binary voxelization by identifying all "outer" voxels (voxels whose centers lie outside the target geometry) that are not visible from infinity along the six orthogonal axes. It builds on [GPU and Parallel Acceleration Voxelization](6878-gpu-and-parallel-acceleration-voxelization.md) by using a parallel seed-fill approach to resolve hidden surfaces and interior primitives that orthogonal projection methods miss.

### [Automatic Occlusion Volume Generation via Voxelization and Box Expansion](15133-automatic-occlusion-volume-generation-via-voxelization-and-b.md)
Automatically generates conservative, simplified occlusion volumes for Hierarchical Z-Buffer Occlusion Culling (HZB-OC) by voxelizing a mesh, identifying dense internal regions, and expanding axis-aligned boxes to cover them. It differs from sibling methods like [VoxelGrid from Mesh (Fill Method)](1013-voxelgrid-from-mesh-fill-method.md) by approximating the solid geometry with a minimal set of merged boxes to reduce overdraw and draw calls, rather than merely filling the volume.

### [Anti-aliased Voxelization (Scalar-valued/Fuzzy)](16138-anti-aliased-voxelization-scalar-valued-fuzzy.md)
Generates scalar-valued voxels that represent the percentage of spatial occupancy within a voxel, creating a fuzzy set where the boundary between inclusion and exclusion is smooth. Unlike binary voxelization, which classifies voxels into a discrete {0,1} set and suffers from object-space aliasing (jagged surfaces) that propagates to image-space aliasing during rendering, this method employs object-space pre-filtering to suppress these artifacts.

### [Voxel Atlas Construction](16296-voxel-atlas-construction.md)
Aggregates individual voxelized asset files into a single compact JSON file containing flat arrays of positions and colors. It consolidates numerous small JSON files into a unified structure optimized for efficient web loading. Unlike discrete voxelization methods that generate grids from geometry, this method focuses on serializing and aggregating pre-existing voxel data for application loading.

### [Post-Voxelization Modifiers](16402-post-voxelization-modifiers.md)
Algorithms applied to a discrete voxel grid after the initial geometric conversion to correct artifacts, optimize storage, or adapt the data for specific rendering pipelines [G]. This family modifies existing voxel attributes (density, material, opacity) without re-evaluating the source geometry [G]. It encompasses interactive editing, LOD downsampling, porosity injection, surface thickening, and multi-volume compositing [G].

### [Detached Re-voxelize](17504-detached-re-voxelize.md)
A rendering technique for detached solids that re-voxelizes geometry into a grid, resolves occlusion via a distance buffer, and projects to trixels. It builds on [Voxelization](12-voxelization.md) by using a round-to-cell mapping for grid placement and an exposed-face mask to gate emission, specifically addressing defects in prior iterations such as coverage holes and stale-mask artifacts.

### [Manifold Voxel Repair](20130-manifold-voxel-repair.md)
Resolves non-manifold contacts in a voxel set by filling empty cells between touching voxels, ensuring the resulting structure is manifold (watertight). It specifically targets edge-only and corner-only contacts where voxels share an edge or vertex but no face. Unlike sibling methods that focus on generation or carving, this method operates on an existing voxel set to enforce topological validity, growing the set only to fill gaps.

### [Voxel Build Process](20713-voxel-build-process.md)
Constructs a voxel representation of a specific `SceneNode` into a persistent "built voxels" container, managing state transitions for undo/redo operations by keeping old and new voxel states. It distinguishes itself from static voxelization methods by atomically swapping voxel data while preserving spatial origin consistency across rebuilds.

### [Voxel Volume Generation](21542-voxel-volume-generation.md)
Computes voxel values by evaluating a procedural generation graph or function at specific world-space coordinates, typically dispatched as a GPU compute kernel. It differs from [VoxelGrid from Mesh (Fill Method)](1013-voxelgrid-from-mesh-fill-method.md), [Voxel Carving](1213-voxel-carving.md), and [Implicit Surface Voxelization](2379-implicit-surface-voxelization.md) by defining the volume through mathematical or script-based evaluation rather than geometric intersection or image projection.

### [Voxel Volume Configuration](21548-voxel-volume-configuration.md)
Defines the spatial domain, resolution, and data layout for a voxelized volume, serving as the bridge between abstract scene geometry and the discrete storage required for rendering. Unlike [Voxelization](12-voxelization.md), which focuses on the algorithmic conversion of primitives to voxels, this method focuses on the container setup: determining voxel count, world-space location, and memory layout.

### [CAD Mesh to Voxel Conversion](21551-cad-mesh-to-voxel-conversion.md)
Converts Computer-Aided Design (CAD) mesh files, specifically Standard Triangle Language (.stl) formats, into Voxelized Geometry Models (VGMs) suitable for import into the FLUKA Monte Carlo simulation code. It solves the problem of directly importing complex, non-primitive CAD geometries into FLUKA, which natively supports only basic geometric shapes via Direct Geometry Models (DGMs).

### [Structured Mesh Subsampling](22172-structured-mesh-subsampling.md)
Remaps unstructured computational mesh data onto a regular 3D structured grid (volume) based on analyst-provided values, allowing for resolution adjustment and subsetting. It solves the problem of efficiently rendering large unstructured datasets by converting arbitrary cells into a uniform grid, enabling the volume renderer to process a regular grid instead of arbitrary cells.

### [Polyhedron Rasterization Voxelization](22898-polyhedron-rasterization-voxelization.md)
Converts 3D polyhedral boundaries into a discrete voxel grid by projecting planar faces onto a 2D plane and rasterizing them to determine vertical extents. It serves as the first stage of a two-stage solid voxelization pipeline, producing a sparse boundary grid that encodes surface intersections via XOR operations.

### [Curve Voxelization](23669-curve-voxelization.md)
Maps 1D geometric inputs (curves, polylines, or line segments) into a 3D voxel grid while guaranteeing specific topological connectivity (6-connected or 26-connected) in the output. It solves the problem of preserving the continuity of thin features in discrete volumetric representations, ensuring that adjacent voxels in the result are connected via faces (6-connectivity) or faces and edges/corners (26-connectivity) without gaps.

### [Topological Surface Voxelization](23672-topological-surface-voxelization.md)
Maps 2D manifold inputs (triangular polygon meshes or TINs) into 3D voxel grids with guaranteed topological connectivity (6- or 26-connected). It differs from rasterization-based methods by using Poincaré duality to define specific geometric "intersection targets" within each voxel; a voxel is included if the surface intersects this target, ensuring the resulting voxel set preserves the connectivity properties of the input surface.

### Voxel Matrix Construction via Local Average
Iterates through each voxel index $i, j, k$ from $0$ to $x\_size-1$, $y\_size-1$, $z\_size-1$ respectively [S10, unofficial]. It calculates voxel boundaries as `x_start = i/self.x_size`, `x_end = (i+1)/self.x_size` (similarly for $y$ and $z$), and identifies points within the voxel using a boolean mask `mask = ((self.point_cloud[:, 0] >= x_start) & (self.point_cloud[:, 0] < x_end) & (self.point_cloud[:, 1] >= y_start) & (self.point_cloud[:, 1] < y_end) & (self.point_cloud[:, 2] >= z_start) & (self.point_cloud[:, 2] < z_end))` [S10, unofficial]. If points exist, it computes the mean of their RGB values and stores them in the voxel matrix [S10, unofficial]. If no points fall within a voxel, it returns `[-1.0, -1.0, -1.0]` to indicate an empty voxel [S10, unofficial].

### Fine-tuning with Differentiable Quantization
An optimization step to mitigate quality loss from quantization (texture seams, aliasing) by fine-tuning extracted assets using pseudo ground truth and differentiable quantization [S11]. It fixes mesh geometry and uses rendered normal and texture images as pseudo ground truth references, optimizing using pixel-wise MSE loss and VGG perceptual loss [S11]. It uses a differentiable quantization module that gives quantized values in the forward pass and keeps gradients untouched in the backward pass [S11].

### Image Space Collision Detection
Transfers intersection computation from geometric space to image space by voxelizing common parts of objects and querying 2D textures [S12, unofficial].

### Multi-Level Voxel Backend Processing
Iterates over each voxel size in `voxel_sizes`, computes bounding boxes from point min/max values, and calls `mean_by_voxel` to aggregate features, colors, and depth confidence into voxels [S13, unofficial]. If `skip_interpolation` is False, it passes voxel data through `point_transformer` and then `voxel_to_point_interpolation`; otherwise, it uses raw voxel features directly [S13, unofficial]. Empty point sets are handled by appending None or zero-filled tensors to avoid errors [S13, unofficial].

### Block-Wise Reconstruction
Reconstructs a cubic block of voxels at once using a three-pass 3D wavelet reconstruction process, rather than reconstructing each voxel individually [S14, unofficial]. It applies a 1D wavelet reconstruction along the $x$, $y$, and $z$ dimensions sequentially [S14, unofficial]. The computational cost for one pass is $mn^3$, and for three passes is $3mn^3$, offering an efficiency factor $k = m^2/3$ compared to point-wise cost $m^3n^3$ [S14, unofficial].

### Penetration Depth Computation via Voxelization
Computes the minimum translational distance to separate two intersecting objects $A$ and $B$ by finding the shortest distance from the origin to the boundary surface of $B \oplus -A$ [S15]. It computes the surface voxelization of $B \oplus -A$, computes the distance from the origin to all surface voxels on each slice, and performs a reduction to find the minimum distance [S15]. Since the algorithm only computes outer boundaries, it may give incorrect results for Minkowski sums with inner holes [S15]. The separation depth is defined as $dp(A, B) = \inf \|d\| : d \in \mathbb{R}^3, (A \oplus d) \cap B = \emptyset$ [S15].

### Two-Surface Refraction
Simplifies multiple refractions into two events: entry and exit, using voxelization to estimate the transmittance distance $d$ more accurately than image-based methods [S16, unofficial]. It aligns the voxelization camera with the rendering camera, voxelize the scene to compute surface normals and refraction indices, and computes the first refraction direction $T_1$ and transmittance distance $d$ to find the second intersection point $P_2 = P_1 + d \cdot T_1$ [S16, unofficial].

### One-Pass Voxelization
Combines opacity and emittance into a single pass, reducing CPU and GPU costs compared to the separate passes in VXGI 1.0 [S17, unofficial].

### Solid Voxelization (Implicit Interior Filling)
A strategy to fill interior voxels on the fly during rendering, based on the observation that surface representations are water-tight, implying an even number of intersections (entrance/exit pairs) along a traversal ray [S16, unofficial]. It aligns the rendering camera to traverse slices in the increasing $z$ direction, setting a flag when encountering a boundary voxel and marking all subsequent voxels as interior until another boundary surface voxel is seen [S16, unofficial].

### Ray Marching Voxelization
An alternative voxelization method using ray marching through the model, performing point testing at fixed intervals [S18, unofficial]. This method is suggested for terrains with overhangs, as simple heightmap voxelization cannot handle them [S18, unofficial].

### Volume Tessellation
A vector-voxel approach for computing solar radiation in 3D building models, applying volume tessellation to the study area extent using a voxel data structure [S19]. It uses voxel resolution to facilitate the rule and size of segmentation for spatial polygons to define object surfaces [S19].

### Voxel Growing
A voxelization technique used for data management and segmentation of large point cloud data from 3D scanners to reduce data size and redundancy [S19]. It searches for neighbors in constant time for each point using its 26 voxel neighbors and adds points using linked voxels to form a connected component of an empty set [S19].

### Space-filling Shapes in R3
Generates space-filling shapes in $\mathbb{R}^3$ by optimizing deformations of repeated shapes within a 'tiling cube' such that they fill the space without overlapping and connect continuously across boundaries [S20]. It initializes shapes randomly inside a cube, then voxelize the entire $[-1, 1]^3$ cube for each mesh $j$ using the differential voxelizer on a voxel grid $C_j \in \mathbb{R}^{d \times d \times d}$ [S20].

### Adaptive Distance Fields
A distance field is a scalar field that specifies the minimum distance to a shape, where the distance may be signed to distinguish between the inside and outside of the shape [S21, book]. ADFs are distance fields that are adaptively sampled according to local detail and stored in a spatial hierarchy for efficient processing [S21, book]. Introduced by Frisken et al. [82], extending work on distance volumes (voxelization section) [S21, book].

## Background
Voxelization converts continuous objects or sampled datasets into a regular grid of voxels stored in a volume buffer [S9, unofficial]. Early tools focused on converting OBJ mesh models into voxelized representations, supporting color extraction from faces, vertices, or texture maps [S8, unofficial]. The technique has evolved to support GPU-accelerated parallel processing for point clouds [S6, unofficial] and serves as a foundational step for indirect lighting calculation in cloud-baked pipelines [S2, unofficial]. Modern applications extend to neural rendering, where voxelization discretizes Gaussian splats for efficient volume rendering [S1], and to procedural generation via diffusion models [S11]. The field continues to expand with methods for topological robustness, anti-aliasing, and integration with standard asset formats like USD [S1, S11].

## Sources
[S1] FaCT-GS: Fast and Scalable CT Reconstruction with Gaussian Splatting, https://doi.org/10.1007/978-3-032-37464-6_13, fetched 2026-10-26
[S2] NetLight: Cloud Baked Indirect Illumination, https://scholarsarchive.byu.edu/cgi/viewcontent.cgi?article=8031&context=etd, fetched 2026-10-26 (unofficial)
[S3] trimesh.voxel.creation - trimesh 5.1.1 documentation, https://trimesh.org/trimesh.voxel.creation.html, fetched 2026-10-26
[S4] Friduric/voxel-cone-tracing, https://github.com/Friduric/voxel-cone-tracing, fetched 2026-10-26 (unofficial)
[S5] Mike-Leo-Smith/SolidVoxelization, https://github.com/Mike-Leo-Smith/SolidVoxelization, fetched 2026-10-27 (unofficial)
[S6] ZJU-Robotics-Lab/Voxelization_API, https://github.com/ZJU-Robotics-Lab/Voxelization_API, fetched 2026-10-27 (unofficial)
[S7] Interfacing with lidR, https://cran.rstudio.org/web/packages/lacunr/vignettes/working-with-lidR.html, fetched 2026-10-27
[S8] Voxelizing mesh data: OBJ to voxels, https://paulbourke.net/dataformats/obj2vox/, fetched 2026-10-28 (unofficial)
[S9] PDF Volume Visualization: Principles and Advances, https://courses.cs.duke.edu/spring03/cps296.8/papers/KaufmanVolumeVisualization.pdf, fetched 2026-10-28 (unofficial)
[S10] MasonAndrewHarrison/Point-Cloud-Voxelizer, https://github.com/MasonAndrewHarrison/Point-Cloud-Voxelizer, fetched 2026-10-27 (unofficial)
[S11] VMesh: Hybrid Volume-Mesh Representation for Efficient View Synthesis, https://core.ac.uk/download/560406650.pdf, fetched 2026-10-27
[S12] (PDF) Real-time Voxelization for Complex Models, https://www.researchgate.net/publication/252533918_Real-time_Voxelization_for_Complex_Models, fetched 2026-11-03 (unofficial)
[S13] Zhaoyibinn/VGVGGT, https://github.com/Zhaoyibinn/VGVGGT, fetched 2026-10-27 (unofficial)
[S14] Direct rendering of multiresolution decomposed volume data., https://doi.org/10.82465/4870, fetched 2026-10-26 (unofficial)
[S15] A GPU-based voxelization approach to 3D Minkowski sum computation, https://doi.org/10.1145/1839778.1839783, fetched 2026-11-05
[S16] Real-time GPU-Based Voxelization and Applications, https://minds.wisc.edu/items/e8fdcf0a-3edc-4603-82ef-f91f70900877, fetched 2026-10-29 (unofficial)
[S17] Advances in Real-Time Voxel-Based GI, https://developer.nvidia.com/downloads/advances-realtime-voxel-based-gi, fetched 2026-10-29 (unofficial)
[S18] Mesh to Voxel data Algorithm? : r/VoxelGameDev - Reddit, https://www.reddit.com/r/VoxelGameDev/comments/1426pgd/mesh_to_voxel_data_algorithm/, fetched 2026-10-30 (unofficial)
[S19] VOXELIZATION TECHNIQUES: DATA SEGMENTATION AND DATA MODELLING FOR 3D BUILDING MODELS, https://doi.org/10.5194/isprs-archives-xlviii-4-w3-2022-149-2022, fetched 2026-10-28
[S20] Differentiable Voxelization of Surface Representations, https://doi.org/10.1145/3799902.3811203, fetched 2026-10-27
[S21] PDF Volume Visualization and Volume Graphics, https://www3.cs.stonybrook.edu/~mueller/teaching/cse332/volvisChapter.pdf, fetched 2026-10-28 (book)
