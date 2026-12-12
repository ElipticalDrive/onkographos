# Voxelization


## Overview
Voxelization is the process of mapping a continuous conceptual or physical source (such as a triangle mesh, point cloud, or implicit function) into a discrete volumetric representation suitable for rendering or processing [G]. It solves the problem of converting arbitrary geometric primitives or simulation data into a fixed-size array of grid cells (voxels) that can be efficiently accessed by ray marchers, simulators, or compression algorithms [G]. It differs from [Procedural and implicit volumes](13-procedural-and-implicit-volumes.md) by producing a discrete, stored grid rather than an analytic function, and from [Acquisition](14-acquisition.md) by being a deterministic conversion of known geometry rather than a reconstruction from sensor noise [G].

## Shared principles
All methods in this family map a conceptual or physical source into a discrete or analytic volumetric representation suitable for rendering [G]. The core mechanism involves:
1. **Domain Definition**: Establishing a spatial domain, typically a 3D grid with resolution $(N_x, N_y, N_z)$ and bounding box, or an infinite analytic space [G].
2. **Value Assignment**: Determining the value (density, distance, color) for each point in the domain based on the source method (geometric intersection, function evaluation, or physical state) [G].
3. **Storage/Access**: Either storing the result in a discrete array (voxelization, simulation) or providing an interface to compute it on-the-fly (procedural) [G].

## Subtopics

### Point Cloud Voxelization
Converts an unstructured set of 3D points into a discrete volumetric grid representation by mapping each point to a specific voxel index based on spatial coordinates. Chosen when transforming sparse, irregular point data into a regular grid is required.

### [VoxelGrid from Mesh (Fill Method)](1013-voxelgrid-from-mesh-fill-method.md)
Converts a triangular mesh into a dense voxel grid by first computing surface occupancy and then filling internal voids using morphological operations. Chosen when a solid, watertight representation is needed rather than a surface shell.

### [Voxel Grid Data Generation Pipeline](1208-voxel-grid-data-generation-pipeline.md)
Generates labeled voxel grids from sequential scan data by managing occlusions and temporal consistency between prior and target states. Chosen for creating discrete volumetric representations from sparse, potentially occluded sensor data.

### [Virtual Voxel](1987-virtual-voxel.md)
A rasterization-based voxel renderer designed for the real-time visualization and modification of large-scale scenes by combining virtual texture and virtual geometry concepts. Chosen when streaming appropriate levels of detail into GPU memory for interactive editing is required.

### Vessel Voxelizer
Converts vascular structures, defined as line segments with associated radii, into a fuzzy 3D voxel volume where each voxel's value represents the fraction of its volume occupied by the vessels. Chosen for medical or biological simulations requiring partial volume effects rather than binary occupancy.

### [Textured Mesh to Volumetric Attribute Voxelization](2760-textured-mesh-to-volumetric-attribute-voxelization.md)
Samples texture maps into voxel space to produce volumetric attributes, converting a textured mesh asset into a structured voxel grid containing material properties such as base color, metallic, and roughness. Chosen when converting textured mesh assets into structured voxel grids containing material properties.

### [View-Adaptive Voxelization](3313-view-adaptive-voxelization.md)
A GPU-friendly, real-time technique for rendering homogeneous media defined by particles by computing view-adaptive binary voxelizations with on-the-fly compression. Chosen when high-resolution volumetric data exceeds available GPU memory.

### [Sparse and Hierarchical Structures](4391-sparse-and-hierarchical-structures.md)
Organizes volumetric data into non-uniform, tree-based layouts (typically octrees) to efficiently store and access sparse or multi-resolution data, avoiding the memory overhead of dense uniform grids. Chosen to avoid the memory overhead of dense uniform grids.

### [Volumetric Attribute and Density Formation](6304-volumetric-attribute-and-density-formation.md)
Maps conceptual or physical sources (meshes, point clouds, parametric functions, or raw data) into discrete or analytic volumetric representations suitable for rendering [G]. Chosen when converting continuous or sparse data into structured volumes with semantic or physical attributes.

### [Voxel Volume Rendering](6488-voxel-volume-rendering.md)
Visualizes a 3D scalar field by projecting light absorption and emission through a discrete voxel grid, revealing internal density variations without surface extraction. Chosen when rendering the entire volume is preferred over isosurface extraction.

### [GPU and Parallel Acceleration Voxelization](6878-gpu-and-parallel-acceleration-voxelization.md)
Encompasses methods that accelerate the conversion of geometric sources (meshes, point clouds) into discrete volumetric representations by leveraging parallel processing units, primarily GPUs via CUDA or OpenGL/Vulkan, and multi-threaded CPUs. Chosen to solve the performance bottleneck of naive CPU-based voxelization.

### [Specific Data Formats and Primitives](7148-specific-data-formats-and-primitives.md)
Encompasses methods that define the specific volumetric data structures (formats) and the geometric primitives used to represent or generate volume data for rendering. Chosen when defining how continuous models or scalar fields are discretized into specific formats.

### [Solid Volume Accumulation via Sphere-Box Intersection](7681-solid-volume-accumulation-via-sphere-box-intersection.md)
Computes the exact volume of the intersection between a sphere and an axis-aligned bounding box (AABB) for each voxel in a 3D grid, accumulating these values into a dense array. Chosen when converting point-sphere primitives into a continuous volumetric representation is required.

### [Analytic and Algebraic Methods](7913-analytic-and-algebraic-methods.md)
Converts continuous geometric primitives or parametric objects into discrete volumetric representations by evaluating exact mathematical properties (such as volume overlap or distance) rather than relying on rasterization or sampling. Chosen when high-fidelity, alias-free discretization is needed.

### [Mesh Topology and Robust Digitization](8496-mesh-topology-and-robust-digitization.md)
Converts polygon meshes into discrete volumetric representations while prioritizing topological validity and robustness against geometric defects. Chosen when processing non-watertight or low-quality meshes that cause standard rasterization to fail.

### [Coverage Factor Voxelization](9079-coverage-factor-voxelization.md)
Computes a scalar-valued volumetric representation where each voxel stores the percentage of its volume covered by a geometric object, rather than a binary inside/outside flag. Chosen to reduce aliasing and partial volume effects in coarse voxel grids.

### [Surface Voxel Texture Update](10886-surface-voxel-texture-update.md)
Converts discrete surface voxel data into a GPU-accessible 2D texture format for volume rendering. Chosen when transferring geometric surface information from CPU-side voxel structures to the GPU for ray-marching.

### [Voxel Generation with Diffusion Models](10976-voxel-generation-with-diffusion-models.md)
Generates discrete 3D volumetric shapes (binary voxel grids) by training a Denoising Diffusion Probabilistic Model (DDPM) to learn the data distribution of voxelized objects. Chosen for generative tasks where learning the distribution of voxelized shapes is preferred over geometric mapping.

### [Voxel Operations and Tests](11227-voxel-operations-and-tests.md)
Provide the fundamental mechanisms for querying, modifying, and combining discrete volumetric data structures after they have been generated. Chosen when post-processing, combining, or querying existing voxel grids is required.

### Specific Primitives and Techniques
Not given in the sources.

### [Rasterization and Projection](11836-rasterization-and-projection.md)
Generates voxel data by leveraging graphics hardware pipelines, specifically rasterization and projection, to map continuous geometric sources (meshes, implicit surfaces, parametric surfaces) into a 3D grid. Chosen when utilizing standard graphics hardware for fast volume generation.

### [USD Voxel Asset Authoring](12531-usd-voxel-asset-authoring.md)
Exports discrete voxel data as a USD asset using `UsdGeom.PointInstancer` to represent individual voxel instances. Chosen when persisting voxelized point cloud data into a standardized, metadata-rich format is required.

### [Reconstruction and Segmentation](12558-reconstruction-and-segmentation.md)
Encompasses methods that generate structured 3D volumes from non-volumetric sources (such as point clouds, meshes, or image sets) for the purpose of rendering or analysis. Chosen when converting continuous or sparse representations into discrete voxel grids with semantic or structural information.

### [Image-based Voxelization](12822-image-based-voxelization.md)
Converts a sequence of 2D images into a 3D volumetric schematic where the image index maps to the depth axis (Y), and pixel coordinates map to the spatial axes (X and Z). Chosen for specific volume extrusion pipelines that require explicit handling of surface depth from image sequences.

### [Point Generation from Voxel Grid](13038-point-generation-from-voxel-grid.md)
Converts a sparse voxel grid into a discrete set of 3D points, typically for rendering or simulation purposes. Chosen when extracting a representative point cloud from a volumetric representation while controlling output size.

### [Generalized Voxelization with Non-Cubic Elements](14317-generalized-voxelization-with-non-cubic-elements.md)
Approximates a 3D polygonal object $O$ using a discrete set of elements $P$ from a predefined palette, where each element is bounded by and contained within a single voxel $V$ of a regular grid. Chosen when standard binary cubic voxelization is insufficient for representing complex geometries.

### Pyramid Pivot Voxelization
An adaptive voxelization strategy that exploits spatial non-uniformity by allocating finer pivot tokens to geometrically complex regions while keeping smooth regions coarse and compact. Chosen when adaptive resolution and compact representation of complex meshes are prioritized.

### Asynchronous Voxel Update
Updating the voxel world at a lower frequency than the render frame rate to leverage temporal coherency of static or slow-moving light sources and dynamic models [S7, unofficial]. The update frequency can be set to a lower rate, such as every 5 frames [S7, unofficial]. Lower update frequency causes the voxel model to lag behind the triangle mesh, resulting in visual artifacts [S7, unofficial].

### Voxel Matrix Construction via Local Average
Iterates through each voxel index $i, j, k$ from $0$ to $x\_size-1, y\_size-1, z\_size-1$ respectively [S8, unofficial]. Calculates voxel boundaries: `x_start = i/self.x_size`, `x_end = (i+1)/self.x_size` (similarly for y and z) [S8, unofficial]. Identifies points within the voxel using a boolean mask [S8, unofficial]. If points exist, computes the mean of their RGB values and stores in the voxel matrix [S8, unofficial]. If no points fall within a voxel, returns `[-1.0, -1.0, -1.0]` to indicate an empty voxel [S8, unofficial].

### Fine-tuning with Differentiable Quantization
An optimization step to mitigate quality loss from quantization (texture seams, aliasing) by fine-tuning extracted assets using pseudo ground truth and differentiable quantization [S9]. Fixes mesh geometry and uses rendered normal and texture images from the mesh optimization stage as pseudo ground truth references [S9]. Optimizes using pixel-wise MSE loss and VGG perceptual loss [S9]. Uses a differentiable quantization module that gives quantized values in the forward pass and keeps gradients untouched in the backward pass [S9]. Stores mesh as Draco-compressed .obj file; other assets as PNG files [S9]. The Occupancy Image stores occupancy of the $N^3$ grid as an image where each voxel's occupancy status corresponds to a single bit [S9].

### 6-Separating Plane Voxelization
An overlap test criterion to create 6-separating voxelization, adapted from Huang et al. [1998], using specific offsets for plane tests [S10]. Optimizes computations by taking the dominant axis of the triangle's normal into account [S10]. Adapts the determination of the considered voxel range in a voxel column to the modified plane overlap test by projecting a voxel column's center (in the xy plane) along the z axis onto the triangle's plane and taking the according voxel(s) [S10]. The formula is $d_1 = \langle \mathbf{n}, \frac{1}{2} \Delta \mathbf{p} - \mathbf{v}_0 \rangle + \frac{1}{2} \Delta \mathbf{p}_{\perp} |\mathbf{n}_{\perp}|$ with $\diamond = \arg \max_{|\mathbf{n}_{\perp}| = \square, x, y, z}$ and $d_2 = \langle \mathbf{n}, \frac{1}{2} \Delta \mathbf{p} - \mathbf{v}_0 \rangle - \frac{1}{2} \Delta \mathbf{p}_{\perp} |\mathbf{n}_{\perp}|$ [S10]. If the projection touches two voxels, more than one voxel needs to be considered [S10]. In contrast to conservative voxelization, 1D and 2D bounding boxes additionally require plane overlap testing, so specializations for them are omitted [S10].

### Voxel Downsampling with Material Propagation
Determines if a coarse voxel is solid by checking its 8 children; if at least 4 of the 8 children are solid, the coarse voxel is solid [S11, unofficial]. Determines the material of a coarse voxel by taking the most common solid child Material [S11, unofficial]. Edits propagate up all LOD levels immediately, ensuring features like craters are visible from orbit [S11, unofficial].

### Porosity via Spatial Pseudo-Random Hash Drop-out
A technique to achieve desired porosity levels in voxelization by dropping out voxels using a spatial pseudo-random hash function [S12, unofficial]. The `porosity` parameter controls the desired level, passed to `MeshProcessor::voxelize` and exposed via a CLI argument `--porosity <FLOAT>` [S12, unofficial].

### Block-Wise Reconstruction
Reconstructs a cubic block of voxels at once using a three-pass 3D wavelet reconstruction process, rather than reconstructing each voxel individually, eliminating redundancy [S13, unofficial]. Applies a 1D wavelet reconstruction along the x dimension first, then y, then z to reconstruct the final block [S13, unofficial]. Computational cost for one pass is $mn^3$; total cost for three passes is $3mn^3$ [S13, unofficial].

### Voxelization of Delaunay Cover
Initializes a zero matrix $V$ and sets the corresponding voxel index in $V$ to 1 for each point $p_i$ in $P_\kappa$ [S14, unofficial]. Classical 3D matrix representation grows as a cube of cells, causing memory issues; the solution is to use a sparse hash table storing only nonzero entries [S14, unofficial].

## Background
Voxelization is a fundamental technique in computer graphics and scientific visualization, serving as the bridge between continuous geometric representations and discrete volumetric data structures [G]. Its origins lie in the need to render and process 3D data on raster displays and later, on GPU architectures [G]. Early methods focused on scan-converting polygonal meshes into 2D slices or 3D grids for volume rendering and collision detection [S1]. The advent of GPU computing enabled real-time voxelization techniques, such as rasterization-based approaches and GPU-accelerated point cloud voxelization, which are now standard in fields like medical imaging, 3D printing, and real-time global illumination (e.g., Voxel Cone Tracing) [S3, S5, unofficial]. Modern developments include differentiable voxelization for neural rendering and hierarchical sparse structures for large-scale scene management [S11, unofficial][S1].

## Sources
[S1] FaCT-GS: Fast and Scalable CT Reconstruction with Gaussian Splatting, https://doi.org/10.1007/978-3-032-37464-6_13, fetched 2026-10-26
[S2] trimesh.voxel.creation - trimesh 5.1.1 documentation, https://trimesh.org/trimesh.voxel.creation.html, fetched 2026-10-26
[S3] Friduric/voxel-cone-tracing, https://github.com/Friduric/voxel-cone-tracing, fetched 2026-10-26 (unofficial)
[S4] Mike-Leo-Smith/SolidVoxelization, https://github.com/Mike-Leo-Smith/SolidVoxelization, fetched 2026-10-27 (unofficial)
[S5] ZJU-Robotics-Lab/Voxelization_API, https://github.com/ZJU-Robotics-Lab/Voxelization_API, fetched 2026-10-27 (unofficial)
[S6] PDF Volume Visualization: Principles and Advances, https://courses.cs.duke.edu/spring03/cps296.8/papers/KaufmanVolumeVisualization.pdf, fetched 2026-10-28 (unofficial)
[S7] #AltDevBlog » Implementing Voxel Cone Tracing, https://jahej.com/alt/2013_01_31_implementing-voxel-cone-tracing.html, fetched 2026-10-28 (unofficial)
[S8] MasonAndrewHarrison/Point-Cloud-Voxelizer, https://github.com/MasonAndrewHarrison/Point-Cloud-Voxelizer, fetched 2026-10-27 (unofficial)
[S9] VMesh: Hybrid Volume-Mesh Representation for Efficient View Synthesis, https://core.ac.uk/download/560406650.pdf, fetched 2026-10-27
[S10] Fast parallel surface and solid voxelization on GPUs, https://doi.org/10.1145/1882261.1866201, fetched 2026-11-03
[S11] Choose voxel data structure & LOD scheme #9, https://github.com/theHimanshuShekhar/bhayanakvoxel/issues/9, fetched 2026-10-28 (unofficial)
[S12] ✨ Add porosity feature to voxelization ✨ Add porosity feature to voxelization - Added `--porosity <FLOAT>` CLI argument to `src/main.rs`. - Added `porosity` parameter to `MeshProcessor::voxelize` in, https://github.com/lhemerly/voxelizer-rs/pull/175/commits/e0b536fd0e9a9c4f6abd9cc6f9942905193acd13, fetched 2026-10-28 (unofficial)

- Added `--porosity <FLOAT>` CLI argument to `src/main.rs`.
- Added `porosity` parameter to `MeshProcessor::voxelize` in , https://github.com/lhemerly/voxelizer-rs/pull/175/commits/e0b536fd0e9a9c4f6abd9cc6f9942905193acd13, fetched 2026-10-28 (unofficial)
[S13] Direct rendering of multiresolution decomposed volume data., https://doi.org/10.82465/4870, fetched 2026-10-26 (unofficial)
[S14] https://www.scitepress.org/PublishedPapers/2007/20798/pdf/index.html, fetched 2026-10-27 (unofficial)
