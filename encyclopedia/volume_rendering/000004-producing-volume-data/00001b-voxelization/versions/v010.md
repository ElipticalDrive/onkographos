# Voxelization

Also called: Volume discretization, Grid conversion, Digitization

## Overview
Voxelization is the process of converting continuous geometric primitives (meshes, points, implicit surfaces) or procedural data into a discrete 3D grid of volumetric elements (voxels) [S1, S3][S9, unofficial]. It solves the problem of representing arbitrary spatial data in a format suitable for volume rendering, simulation, or spatial indexing, where access is based on integer grid coordinates rather than continuous ray intersection [G]. What sets this family apart from its siblings is its focus on the *generation* of the discrete grid structure itself, whereas [Procedural and implicit volumes](13-procedural-and-implicit-volumes.md) defines values analytically, [Acquisition](14-acquisition.md) captures physical data, and [Simulation output](15-simulation-output.md) provides the source data for voxelization [G].

## Shared principles
All methods in this family map a conceptual or physical source into a discrete or analytic volumetric representation suitable for rendering [G]. The core mechanism involves three steps [G]:
1. **Domain Definition**: Establishing a spatial domain, typically a 3D grid with resolution $(N_x, N_y, N_z)$ and bounding box, or an infinite analytic space [G].
2. **Value Assignment**: Determining the value (density, distance, color) for each point in the domain based on the source method (geometric intersection, function evaluation, or physical state) [G].
3. **Storage/Access**: Either storing the result in a discrete array (voxelization, simulation) or providing an interface to compute it on-the-fly (procedural) [G].

## Subtopics

### [VoxelGrid from Mesh (Fill Method)](1013-voxelgrid-from-mesh-fill-method.md)
Converts a triangular mesh into a solid voxel grid by computing a surface occupancy map and filling enclosed voids using morphological operations. It is chosen when a watertight, solid representation is required from a surface mesh, distinguishing it from surface-only methods.

### [Voxel Grid Data Generation Pipeline](1208-voxel-grid-data-generation-pipeline.md)
Generates labeled 3D occupancy grids from sequential LiDAR scans, handling occlusion and temporal consistency between "prior" and "past" data states. It solves the problem of creating valid volumetric representations from sparse point clouds by filtering scans with insufficient labeled points and marking invalid voxels based on pose transformations. Unlike static voxelization, it manages a pipeline with adaptive stride.

### [Voxel Carving](1213-voxel-carving.md)
Creates a dense, filled voxel grid by intersecting the viewing frustums of multiple cameras, reconstructing volume from 2D depth maps or silhouettes. It differs from [Implicit Surface Voxelization](2379-implicit-surface-voxelization.md) and [Parametric Surface Voxelization](6032-parametric-surface-voxelization.md) by producing an explicit, dense grid rather than a boundary representation.

### [Virtual Voxel](1987-virtual-voxel.md)
A rasterization-based renderer for massive voxel scenes (up to $4^{12}$ resolution) using virtual texture and geometry concepts. It renders voxels as points to a visibility buffer, selects levels of detail based on camera position, and streams data via a two-level structure (STree). Unlike graph-based methods, it uses linear storage for efficient real-time modification.

### [Implicit Surface Voxelization](2379-implicit-surface-voxelization.md)
Converts a continuous implicit surface into a discrete volume by rasterizing bounding rectangles and evaluating the implicit function in a pixel shader. It avoids geometric intersection tests, allowing it to handle arbitrarily complex surfaces provided the shader supports sufficient instruction length.

### [Textured Mesh to Volumetric Attribute Voxelization](2760-textured-mesh-to-volumetric-attribute-voxelization.md)
Samples texture maps into voxel space to produce volumetric attributes (color, metallic, roughness) from a textured mesh. It distinguishes itself from binary occupancy voxelization by explicitly mapping texture data to 3D voxel coordinates.

### [View-Adaptive Voxelization](3313-view-adaptive-voxelization.md)
A GPU-friendly technique for rendering homogeneous media (e.g., SPH fluids) by computing view-adaptive binary voxelizations with on-the-fly compression. It solves GPU memory limits by splitting the screen into tiles, voxelizing each at full resolution, and compressing the result into a span-based surface representation before discarding the grid. It requires no preprocessing such as scalar field conversion.

### [Sparse and Hierarchical Structures](4391-sparse-and-hierarchical-structures.md)
Addresses the memory costs of dense grids by storing only occupied regions and varying resolution based on local complexity [G]. It prioritizes sparsity and hierarchical organization (e.g., octrees), distinguishing it from dense methods like [Voxel Grid Data Generation Pipeline](1208-voxel-grid-data-generation-pipeline.md) and from [Voxel Grid Optimization](4131-voxel-grid-optimization.md) which focuses on post-hoc compression [G].

### [Asynchronous Voxel Update](5692-asynchronous-voxel-update.md)
Decouples voxel grid regeneration frequency from the rendering frame rate to leverage temporal coherency. It updates the voxel world at a lower, configurable frequency, trading geometric accuracy for performance gains. It is distinct from view-adaptive or sparse methods by focusing on temporal decoupling.

### [Parametric Surface Voxelization](6032-parametric-surface-voxelization.md)
Converts a parametric surface into a voxel grid by rasterizing its 2D parameter domain in the vertex shader rather than 3D object space. It evaluates the surface function directly on a point boodle and projects results immediately, avoiding fragment-shader ray marching or interval solving.

### [Volumetric Attribute and Density Formation](6304-volumetric-attribute-and-density-formation.md)
Computes the scalar (density/opacity) and vector (color, normal) values assigned to voxels after spatial discretization [G]. It translates geometric or multi-modal source data into a physically meaningful volumetric field suitable for DVR or simulation [G]. It differs from [Interior Voxelize](995-interior-voxelize.md) and [Shell-based Voxelization](1748-shell-based-voxelization.md) by focusing on the *value* assigned to occupied voxels [G].

### [Voxel Volume Rendering](6488-voxel-volume-rendering.md)
Renders a 3D scalar field directly by projecting light absorption and emission through a discretized grid, visualizing internal density variations without surface extraction. It relies on ray shooting through the volume rather than polygon intersection checks, with performance independent of geometric complexity.

### [GPU and Parallel Acceleration Voxelization](6878-gpu-and-parallel-acceleration-voxelization.md)
Accelerates the conversion of continuous primitives into discrete grids by leveraging parallel hardware (GPUs via CUDA/OpenGL/DirectX, multi-threaded CPUs) [G]. It solves the performance bottleneck of sequential CPU-based voxelization, enabling real-time processing for dynamic scenes [G]. It explicitly exploits massive parallelism to handle the embarrassingly parallel nature of rasterization [G].

### [Specific Data Formats and Primitives](7148-specific-data-formats-and-primitives.md)
Encompasses the data structures, formats, and primitive types used to represent volumetric data after voxelization, ranging from binary bitmasks to JSON schemas [G]. It solves the problem of how to store, index, and access the discrete representation [G]. It focuses on the *representation* layer rather than the *generation* layer [G].

### [Solid Volume Accumulation via Sphere-Box Intersection](7681-solid-volume-accumulation-via-sphere-box-intersection.md)
Computes the exact volume of the intersection between a sphere and an axis-aligned voxel box, accumulating these values into a discrete grid.

### [Analytic and Algebraic Methods](7913-analytic-and-algebraic-methods.md)
Converts continuous geometric descriptions into discrete volumes by evaluating geometric properties or algebraic constraints directly [G]. It distinguishes itself from rasterization-based or sampling-driven siblings like [Voxel Grid Data Generation Pipeline](1208-voxel-grid-data-generation-pipeline.md) and [Voxel Carving](1213-voxel-carving.md) [G].

### [Mesh Topology and Robust Digitization](8496-mesh-topology-and-robust-digitization.md)
Converts polygon meshes into discrete volumes while prioritizing topological validity and robustness against geometric defects [G]. Unlike standard rasterization, these techniques enforce structural integrity, ensuring the volume accurately reflects the mesh's interior or surface connectivity [G]. They treat the mesh as a unified solid object rather than independent bounding volumes [G].

### [Gaussian Voxelization](8884-gaussian-voxelization.md)
Converts continuous 3D Gaussian primitives into discrete voxel grids for neural processing or simulation. It explicitly handles the probabilistic nature of Gaussians, using their covariance and opacity to determine voxel occupancy and feature aggregation.

### [Coverage Factor Voxelization](9079-coverage-factor-voxelization.md)
Computes a scalar-valued representation where each voxel stores the percentage of its volume covered by a geometric object, rather than a binary flag. It derives these values from a finer-resolution binary solid voxelization, offering 64× supersampling via octree-based aggregation.

### [Triangle-Parallel Solid Voxelization](9770-triangle-parallel-solid-voxelization.md)
A data-parallel algorithm that maps a triangular mesh to a voxel grid by dedicating one thread to each triangle. It solves the problem of efficiently determining enclosed voxels without iterating over the entire grid. Unlike voxel-parallel methods, it skips voxels outside the triangle's Axis-Aligned Bounding Box (AABB).

### [Surface Voxel Texture Update](10886-surface-voxel-texture-update.md)
Converts discrete surface voxel data into a GPU-accessible 2D texture format for volume rendering.

### [Voxel Generation with Diffusion Models](10976-voxel-generation-with-diffusion-models.md)
Uses Denoising Diffusion Probabilistic Models (DDPM) to synthesize novel 3D shapes as discrete voxel grids. It learns a parameterized Markov chain to iteratively denoise random Gaussians, solving the challenge of generating structured volumetric data with realistic outlines.

### [Voxel Operations and Tests](11227-voxel-operations-and-tests.md)
Defines mechanisms for querying, testing, and manipulating discrete voxel data structures after generation [G]. It focuses on post-generation analysis (e.g., "is this point inside?") and data manipulation rather than the initial rasterization process [G].

### [Rasterization and Projection](11836-rasterization-and-projection.md)
Maps continuous 3D geometry or volumetric data onto discrete representations using rasterization principles or geometric projection [G]. It differs from [Voxel Carving](1213-voxel-carving.md) by typically using direct geometric intersection or shader-based coverage rather than multi-view silhouette intersection [G].

### [USD Voxel Asset Authoring](12531-usd-voxel-asset-authoring.md)
Exports discrete voxel data as a USD asset using `UsdGeom.PointInstancer` to represent individual voxel instances. It persists voxelized point cloud data into a standardized, metadata-rich format, leveraging instancing to store sparse positions efficiently rather than dense arrays.

### [Reconstruction and Segmentation](12558-reconstruction-and-segmentation.md)
Generates structured 3D volumetric data from disparate sources (images, point clouds) and partitions that volume into semantic or spatial regions [G]. It transforms raw data into a coherent, addressable voxel grid while enabling localized interaction through segmentation [G].

### [Image-based Voxelization](12822-image-based-voxelization.md)
Converts a sequence of 2D images into a 3D voxel geometry, where the image index defines the depth axis. It differs from [Voxel Carving](1213-voxel-carving.md) by directly mapping pixel presence to voxel existence without requiring a pre-existing 3D mesh or camera projection.

### [Point Generation from Voxel Grid](13038-point-generation-from-voxel-grid.md)
Converts a sparse voxel grid into a discrete set of 3D points for rendering or simulation. It implements a subsampling strategy (first, last, and strided intermediate points) when the number of active voxels in a leaf node exceeds a limit, ensuring bounded output size.

### [Voxelization of Delaunay Cover](13421-voxelization-of-delaunay-cover.md)
Generates a volumetric representation by discretizing 3D space using a Centroidal Voronoi Tessellation (CVT) derived from input points. It provides a regular, optimized, and manifold-preserving discretization that adapts density to the geometry, advantageous for surface extraction.

### [Generalized Voxelization with Non-Cubic Elements](14317-generalized-voxelization-with-non-cubic-elements.md)
Approximates a 3D polygonal object using a discrete set of elements from a predefined palette, where each element is bounded by and contained within a single voxel. It minimizes approximation error by selecting the best-fitting non-cubic shape from the palette for partial intersections, without increasing memory occupation.

### [Flood Fill Voxelization](14589-flood-fill-voxelization.md)
A GPU-based algorithm that completes an incomplete binary voxelization by identifying all "outer" voxels not visible from infinity along the six orthogonal axes. It builds on [GPU and Parallel Acceleration Voxelization](6878-gpu-and-parallel-acceleration-voxelization.md) by using a parallel seed-fill approach to resolve hidden surfaces and interior primitives that orthogonal projection methods miss.

### [Automatic Occlusion Volume Generation via Voxelization and Box Expansion](15133-automatic-occlusion-volume-generation-via-voxelization-and-b.md)
Generates conservative, simplified occlusion volumes for Hierarchical Z-Buffer Occlusion Culling (HZB-OC) by voxelizing a mesh, identifying dense internal regions, and expanding axis-aligned boxes to cover them. It approximates solid geometry with a minimal set of merged boxes to reduce overdraw, rather than merely filling the volume.

### [Anti-aliased Voxelization (Scalar-valued/Fuzzy)](16138-anti-aliased-voxelization-scalar-valued-fuzzy.md)
Generates scalar-valued voxels representing the percentage of spatial occupancy, creating a fuzzy set where the boundary is smooth. It employs object-space pre-filtering to suppress aliasing artifacts caused by binary classification.

### [Voxel Atlas Construction](16296-voxel-atlas-construction.md)
Aggregates individual voxelized asset files into a single compact JSON file containing flat arrays of positions and colors. It consolidates numerous small JSON files into a unified structure optimized for efficient web loading.

### [Post-Voxelization Modifiers](16402-post-voxelization-modifiers.md)
Algorithms applied to a discrete voxel grid after initial geometric conversion to correct artifacts, optimize storage, or adapt data for specific pipelines [G]. It modifies existing voxel attributes without re-evaluating the source geometry, encompassing interactive editing, LOD downsampling, and porosity injection [G].

### [Detached Re-voxelize](17504-detached-re-voxelize.md)
A rendering technique for detached solids that re-voxelizes geometry into a grid, resolves occlusion via a distance buffer, and projects to trixels. It uses a round-to-cell mapping for grid placement and an exposed-face mask to gate emission, addressing defects like coverage holes and stale-mask artifacts.

### [Manifold Voxel Repair](20130-manifold-voxel-repair.md)
A post-processing step that resolves non-manifold contacts by filling empty cells between touching voxels, ensuring the structure is watertight. It specifically targets edge-only and corner-only contacts where voxels share an edge or vertex but no face.

### [Voxel Build Process](20713-voxel-build-process.md)
Constructs a voxel representation of a specific `SceneNode` into a persistent container, managing state transitions for undo/redo operations by keeping old and new voxel states. It atomically swaps voxel data while preserving spatial origin consistency across rebuilds.

### [Voxel Volume Generation](21542-voxel-volume-generation.md)
Computes voxel values by evaluating a procedural generation graph or function at specific world-space coordinates, typically dispatched as a GPU compute kernel. It defines the volume through mathematical or script-based evaluation rather than geometric intersection.

### [Voxel Volume Configuration](21548-voxel-volume-configuration.md)
Defines the spatial domain, resolution, and data layout for a voxelized volume, serving as the bridge between abstract scene geometry and discrete storage. It focuses on the container setup: determining voxel count, world-space location, and memory layout.

### [CAD Mesh to Voxel Conversion](21551-cad-mesh-to-voxel-conversion.md)
Converts CAD mesh files (e.g., .stl) into Voxelized Geometry Models (VGMs) suitable for import into FLUKA Monte Carlo simulation code. It maps solid materials to voxel grids to solve the problem of importing complex, non-primitive CAD geometries into FLUKA, which natively supports only basic shapes.

### [Structured Mesh Subsampling](22172-structured-mesh-subsampling.md)
Remaps unstructured computational mesh data onto a regular 3D structured grid based on analyst-provided values, allowing for resolution adjustment. It solves the problem of efficiently rendering large unstructured datasets by converting arbitrary cells into a uniform grid.

### [Polyhedron Rasterization Voxelization](22898-polyhedron-rasterization-voxelization.md)
Converts 3D polyhedral boundaries into a voxel grid by projecting planar faces onto a 2D plane and rasterizing them to determine vertical extents. It produces a sparse boundary grid that encodes surface intersections via XOR operations, deferring interior determination to a subsequent prefix-scan stage.

### [Curve Voxelization](23669-curve-voxelization.md)
Maps 1D geometric inputs (curves) into a 3D voxel grid while guaranteeing specific topological connectivity (6-connected or 26-connected). It solves the problem of preserving the continuity of thin features by using **Intersection Targets**—geometric primitives dual to the input dimension—within each candidate voxel.

### [Topological Surface Voxelization](23672-topological-surface-voxelization.md)
Maps 2D manifold inputs (triangular meshes) into 3D voxel grids with guaranteed topological connectivity (6- or 26-connected). It uses Poincaré duality to define specific geometric "intersection targets" within each voxel; a voxel is included if the surface intersects this target, ensuring connectivity preservation.

### Voxel Matrix Construction via Local Average
Iterates through each voxel index to calculate boundaries, identifies points within the voxel using a boolean mask, and computes the mean of their RGB values if points exist [S10, unofficial]. If no points fall within a voxel, it returns `[-1.0, -1.0, -1.0]` to indicate emptiness [S10, unofficial].

### Fine-tuning with Differentiable Quantization
An optimization step to mitigate quality loss from quantization (texture seams, aliasing) by fine-tuning extracted assets using pseudo ground truth and differentiable quantization [S11]. It fixes mesh geometry, optimizes using pixel-wise MSE and VGG perceptual loss, and uses a differentiable quantization module that preserves gradients in the backward pass [S11].

### Image Space Collision Detection
Transfers intersection computation from geometric space to image space by voxelizing common parts of objects and querying 2D textures [S12, unofficial].

### Multi-Level Voxel Backend Processing
Iterates over each voxel size, computes bounding boxes from point min/max values, and calls `mean_by_voxel` to aggregate features, colors, and depth confidence [S13, unofficial]. If `skip_interpolation` is False, it passes voxel data through a point transformer and interpolation; otherwise, it uses raw voxel features [S13, unofficial]. Empty point sets are handled by appending None or zero-filled tensors [S13, unofficial].

### Block-Wise Reconstruction
Reconstructs a cubic block of voxels at once using a three-pass 3D wavelet reconstruction process (x, then y, then z dimensions) rather than individually [S14, unofficial]. This eliminates redundancy. The computational cost for one pass is $mn^3$, totaling $3mn^3$ for three passes, with an efficiency factor $k = m^2/3$ for Haar wavelets ($m=2$) [S14, unofficial].

### Penetration Depth Computation via Voxelization
Computes the minimum translational distance to separate two intersecting objects A and B by finding the shortest distance from the origin to the boundary surface of $B \oplus -A$ [S15]. It computes surface voxelization of the Minkowski sum, calculates distances from the origin to all surface voxels on each slice, and performs reductions to find the minimum distance [S15]. Since it only computes outer boundaries, it may give incorrect results for Minkowski sums with inner holes [S15].

### Two-Surface Refraction
Simplifies multiple refractions into two events (entry and exit) using voxelization to estimate the transmittance distance $d$ more accurately than image-based methods [S16, unofficial]. It aligns the voxelization camera with the rendering camera, computes the first refraction direction $T_1$, estimates $d$ using the voxelization result, and computes the second refraction direction $T_2$ using the extracted normal $N_2$ at $P_2 = P_1 + d \cdot T_1$ [S16, unofficial].

### One-Pass Voxelization
Combines opacity and emittance into a single pass, reducing CPU and GPU costs compared to separate passes in VXGI 1.0 [S17, unofficial].

### Solid Voxelization (Implicit Interior Filling)
A strategy to fill interior voxels on the fly during rendering, based on the observation that surface representations are water-tight, implying an even number of intersections along a traversal ray [S16, unofficial]. It aligns the rendering camera to traverse slices in the increasing z direction, setting a flag when encountering a boundary voxel and marking subsequent voxels as interior until another boundary is seen [S16, unofficial]. Holes or discontinuities in the boundary may cause an odd number of boundary voxels, marking the ray as 'Questionable' [S16, unofficial].

### Ray Marching Voxelization
An alternative method using ray marching through the model, performing point testing at fixed intervals determined by the scale of conversion [S18, unofficial]. It is suggested for terrains with overhangs, as simple heightmap voxelization cannot handle them [S18, unofficial].

### Volume Tessellation
A vector-voxel approach for computing solar radiation in 3D building models, applying volume tessellation to the study area extent using a voxel data structure [S19]. It uses voxel resolution to facilitate the rule and size of segmentation for spatial polygons to define object surfaces [S19].

### Voxel Growing
A voxelization technique used for data management and segmentation of large point cloud data from 3D scanners to reduce data size and redundancy [S19]. It searches for neighbors in constant time for each point using its 26 voxel neighbors and adds points using linked voxels to form a connected component [S19].

### Space-filling Shapes in R3
Generates space-filling shapes in $\mathbb{R}^3$ by optimizing deformations of repeated shapes within a 'tiling cube' such that they fill the space without overlapping and connect continuously across boundaries [S20]. It initializes shapes randomly inside a cube, then voxalizes the entire cube for each mesh using a differential voxelizer on a voxel grid [S20].

### Adaptive Distance Fields
A distance field that specifies the minimum distance to a shape, adaptively sampled according to local detail and stored in a spatial hierarchy [S21, book]. Introduced by Frisken et al. [82], extending work on distance volumes, and subsequently used in the Kizamu sculpting system for designing digital characters [S21, book].

## Background
Voxelization originated as a fundamental technique for discretizing continuous geometry for volume visualization and simulation. Early work focused on efficient rasterization of meshes into voxel grids for scientific visualization [S9, unofficial]. The field has expanded to include GPU-accelerated methods for real-time global illumination, such as Voxel Cone Tracing [S4, unofficial], and modern neural rendering techniques like 3D Gaussian Splatting, which rely on efficient voxelization of Gaussian primitives [S1]. The technique is widely used in computer graphics for collision detection, occlusion culling, and as an intermediate representation for neural implicit fields [S2, unofficial][S11].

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
