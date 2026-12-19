# Voxels rasterized as geometry


## Overview
Voxels rasterized as geometry is a family of object-order rendering techniques that decompose volumetric scalar field data into explicit geometric primitives (typically cubes, quads, or points) and submit them to the graphics pipeline for hardware-accelerated rasterization [S12, S13, unofficial]. Unlike image-order methods that integrate along rays, this approach projects discrete geometric primitives onto the screen plane [S12, S13, unofficial]. It sets itself apart from siblings like [Splatting](23-splatting.md) and [Texture slicing](25-texture-slicing.md) by relying on explicit geometric topology and standard rasterization hardware rather than texture projection or point-based splat accumulation [S12, S13, unofficial]. Modern implementations leverage GPU instancing and texture arrays to efficiently render many cubes with minimal draw calls, addressing performance bottlenecks of naive geometry submission such as separate draw calls per cube or numerous VAOs [S2, S6, unofficial].

## Shared principles
The family shares the fundamental mechanism of converting scalar field data into geometric primitives that are submitted to the graphics pipeline [G].

## Subtopics

### [Binary Volume Rendering (Opacity Thresholding)](1015-binary-volume-rendering-opacity-thresholding.md)
Binary volume rendering converts scalar field data into a 3D binary array by applying a threshold, then renders the resulting occupied voxels as opaque geometric primitives or via direct projection. It solves the problem of visualizing specific structures within a volume by isolating them from background noise or less relevant tissues, effectively reducing the rendering task to projecting opaque surfaces. Unlike direct volume rendering which blends semi-transparent voxels, this method treats voxels as either fully opaque or fully transparent, making it distinct from its siblings in the "Voxels rasterized as geometry" family by eliminating alpha blending in favor of binary visibility and depth buffering.

### [Voxel World Data Structure](1101-voxel-world-data-structure.md)
The Voxel World Data Structure is a sparse storage method that maps 3D integer coordinates to voxel existence using a `HashSet` of integer vectors to ensure grid alignment. It sets itself apart from dense grid alternatives by storing only occupied voxel positions rather than allocating memory for empty space. This structure supports dynamic insertion and removal of blocks at runtime by toggling voxel existence at the camera's integer grid position.

### [OpenGL Display List Voxel Rendering](2220-opengl-display-list-voxel-rendering.md)
OpenGL Display List Voxel Rendering is a technique that pre-compiles voxel geometry into OpenGL 1.0 fixed-pipeline display lists to optimize rendering performance for static or semi-static voxel objects. It eliminates CPU overhead and state-change penalties when rendering auxiliary static geometry by allowing the graphics driver to optimize the stored vertex and color streams for the hardware. Unlike modern dynamic approaches like Geometry Shaders or Vertex Array Objects (VAOs), this method trades high memory consumption and immutability for the fastest possible render times, as the driver caches the compiled representation.

### [Vertex Array Object Voxel Rendering](2226-vertex-array-object-voxel-rendering.md)
Vertex Array Object (VAO) Voxel Rendering is a method that converts voxel data into explicit geometric primitives (quads) stored in GPU memory, leveraging OpenGL's VAO and VBO mechanisms for efficient rasterization.

### [Geometry Shader Processing](2524-geometry-shader-processing.md)
Geometry Shader Processing is a family of rendering techniques that generate geometric primitives dynamically within the geometry shader stage, bypassing CPU-side mesh construction [G]. It solves the problem of rendering voxel-based volumes, particle systems, or vector fields with minimal CPU overhead by expanding sparse data into visible geometry on the fly [G]. Unlike [Voxels rasterized as geometry](27-voxels-rasterized-as-geometry.md) which relies on pre-generated vertex buffers or instancing, this family computes vertex positions and topology per primitive, enabling adaptive culling and specialized effects like velocity visualization or triangle slicing [G].

### [Voxel Billboard Rendering](2554-voxel-billboard-rendering.md)
Voxel Billboard Rendering is a cloud rendering technique that represents a 3D volume using a sparse set of billboards (quads) scattered within a voxel grid. It aims to emulate high-end cloud effects efficiently by combining the depth cues of voxel-based light attenuation with the texture detail of billboards, avoiding the performance cost of rendering large numbers of billboards alone. Unlike pure voxel ray-marching or dense cube rendering, this method relies on CPU-side generation and sorting of instanced quads.

### [Instancing with Procedural/Shader Generation](2794-instancing-with-procedural-shader-generation.md)
This method renders a voxel model by instancing a single unit cube mesh, where each instance represents a voxel positioned via per-instance 3D offsets and colored via per-instance UV coordinates sampled from a 2D palette texture. It solves the problem of efficiently rendering large numbers of voxels by reducing draw calls to a single instanced draw command, leveraging the graphics pipeline's hardware instancing capabilities. It differs from [Naive Voxel Geometry](11683-naive-voxel-geometry.md) by avoiding the creation of unique mesh assets for every voxel, and from [Geometry Shader Processing](2524-geometry-shader-processing.md) by relying on pre-computed instance buffers rather than on-the-fly primitive generation.

### [Quad-to-Geometry Assembly](4604-quad-to-geometry-assembly.md)
Quad-to-Geometry Assembly converts a list of abstract quad primitives into contiguous vertex and index buffers suitable for submission to the graphics pipeline. It solves the problem of translating high-level voxel face descriptions (axis, slice, UV coordinates) into low-level GPU memory layouts (positions, normals, colors, indices). It differs from sibling methods like [Geometry Shader Processing](2524-geometry-shader-processing.md) by performing this assembly on the CPU prior to rendering, and from GPU-side dynamic vertex assembly by avoiding compute shader overhead in favor of direct array manipulation [G].

### [Debug and Visualization](4974-debug-and-visualization.md)
Debug and Visualization methods render explicit geometric primitives (cubes, lines, points) or diagnostic overlays to inspect the internal structure, spatial extent, and rendering state of voxel data, rather than performing volume integration [G]. Unlike [Binary Volume Rendering (Opacity Thresholding)](1015-binary-volume-rendering-opacity-thresholding.md) which produces a continuous semi-transparent surface, these methods prioritize clarity of individual elements or boundaries for development and analysis [G].

### [Rasterizing Proxy Geometry](5164-rasterizing-proxy-geometry.md)
Rasterizing proxy geometry converts volumetric data into simplified geometric primitives (lines, planes, or octree cuts) submitted to the graphics pipeline for specific sampling or visibility tasks. Unlike full volume rendering, it exploits proxy geometry freedom to perform ray-casting, arbitrary slicing, and page visibility determination without traversing hierarchy structures on the GPU. It sets itself apart by using rasterization hardware to generate linear probes or per-pixel lists of non-empty ray segments, thereby avoiding expensive empty-space skipping data structure lookups.

### [Point-Based Chunk Rendering](5555-point-based-chunk-rendering.md)
Point-Based Chunk Rendering is a technique that renders volumetric data by representing occupied voxels as point primitives (`GL_POINTS`) whose sizes are dynamically scaled based on their distance to the image plane, approximating surface continuity. It distinguishes itself from sibling methods by avoiding fixed-size cubes and manual `glPointSize` calls; instead, it enables the use of vertex arrays and display lists for high-performance rendering by precomputing geometry while handling distance attenuation in the shader.

### [Hexagonal Prism Voxel Rendering](5626-hexagonal-prism-voxel-rendering.md)
Hexagonal Prism Voxel Rendering is a geometry-based volume rendering technique that represents occupied voxels as hexagonal prisms to reduce aliasing and improve visual quality compared to cubic voxels. It differs from cubic voxel methods by utilizing a specific hexagonal vertex layout and instanced rendering to optimize draw calls.

### [Voxelization via Rasterization](6352-voxelization-via-rasterization.md)
Voxelization via Rasterization converts 3D scene geometry into a discrete 3D occupancy grid by projecting primitives onto 2D planes and rasterizing them into a 3D texture or buffer using standard graphics pipeline operations. It sets itself apart from sibling methods like [Triangle Projection Voxelization](5432-triangle-projection-voxelization.md) and [DX11.1 Forced Sample Count Optimization](8063-dx11-1-forced-sample-count-optimization.md) by relying on standard fixed-function rasterization for coverage determination rather than custom union-based or MSAA-specific pipeline configurations [G].

### [VoxelGrid Preview Rendering](7218-voxelgrid-preview-rendering.md)
VoxelGrid Preview Rendering converts a voxel grid into explicit geometric primitives for rasterization [G]. It serves as a diagnostic tool for inspecting occupancy and spatial bounds [G]. Unlike production rendering, it prioritizes structural clarity using false colors and wireframes.

### [Sparse Voxel Storage and Management](8435-sparse-voxel-storage-and-management.md)
Sparse Voxel Storage and Management addresses the inefficiency of dense voxel grids by storing only occupied or relevant voxels, thereby reducing memory footprint and enabling real-time rendering of large-scale volumetric data. It solves the problem of high memory consumption and slow traversal inherent in uniform grids by employing various data structures (hash tables, linked lists, sorted arrays) and management techniques (LOD, chunking, regularization). It sets itself apart from siblings by explicitly managing the storage layout and access patterns of sparse geometric primitives rather than just thresholding opacity, and from [Voxel World Data Structure](1101-voxel-world-data-structure.md) by focusing on the specific algorithms for sorting, hashing, and LOD switching required for efficient rasterization and neural rendering [G].

### [Object-Order Volume Rendering](10725-object-order-volume-rendering.md)
Object-order volume rendering is a direct volume rendering technique that traverses volumetric data samples (voxels) and projects their contributions directly onto the image plane via forward mapping. Unlike image-order methods that integrate along rays from the viewpoint, this approach treats each voxel as a basis function influencing a footprint of pixels, facilitating parallel processing across voxels. It is particularly advantageous for objects with intricate shapes and pockets of empty space, as it avoids traversing or storing empty space.

### [Voxel Point Rendering](11652-voxel-point-rendering.md)
Voxel Point Rendering is an object-order technique that represents occupied voxels or voxel faces as point primitives submitted to the graphics pipeline. It reduces vertex count compared to cube-based geometry by submitting a single point per voxel or face.

### [Naive Voxel Geometry](11683-naive-voxel-geometry.md)
Naive Voxel Geometry is a family of object-order rendering techniques that represent scalar field data as explicit geometric primitives (typically cubes or quads) and submit them directly to the graphics pipeline for rasterization [G]. It solves the problem of visualizing discrete volumetric data by treating each occupied voxel as an independent drawable entity [G]. Unlike [Chunk-based Voxel Rendering Pipeline](14105-chunk-based-voxel-rendering-pipeline.md) which merges adjacent faces to reduce draw calls, or [Front-to-Back Object-Order Projection](11222-front-to-back-object-order-projection.md) which sorts voxels for alpha blending, this method renders every filled voxel individually, often resulting in one draw call per voxel [G].

### [Basic Opaque Voxel Rendering Pipeline](13975-basic-opaque-voxel-rendering-pipeline.md)
The Basic Opaque Voxel Rendering Pipeline renders voxel-based geometry by converting voxel data into geometric primitives (typically cubes or quads) and submitting them to a standard rasterization pipeline. It solves the problem of efficiently displaying large, dynamic voxel worlds by avoiding the overhead of traditional triangle mesh generation for every frame, instead relying on batched rendering or instancing after a synchronous baking step. Unlike standard polygonal rendering, it treats voxels as volumetric primitives, often utilizing a 2D texture array for face textures with UV adjustments to prevent texture bleeding. It is distinguished from its siblings by its focus on opaque, front-facing geometry with back-face culling and simple lighting models, serving as a baseline for more complex pipelines like [Voxel Rendering Pipeline](16079-voxel-rendering-pipeline.md) or [Forward Rendering Pipeline Integration](17677-forward-rendering-pipeline-integration.md).

### [Shader-based Rendering](18005-shader-based-rendering.md)
Shader-based Rendering executes voxel geometry processing and shading logic directly within the GPU vertex and fragment shaders [G]. It addresses the performance bottleneck of transferring large voxel meshes to the GPU by computing face connectivity, normals, and lighting on-the-fly [G]. It differs from sibling methods like [Voxel Fragment Shader Rendering](5849-voxel-fragment-shader-rendering.md) by deferring attribute lookup to the vertex stage (ClearView) or performing ray-AABB intersection in screen space (Fragment), rather than relying on pre-generated vertex buffers or display lists [G].

### [UV-mapped Instanced Point Cloud/Voxel Rendering](19241-uv-mapped-instanced-point-cloud-voxel-rendering.md)
This method renders large-scale point clouds or voxel grids by mapping each occupied voxel or point to a unique location in a 2D color texture atlas via UV coordinates, then using face-based object instancing to duplicate a single particle mesh (pseudo-face) at each position. It differs from standard instancing by decoupling per-instance color data from the geometry buffer, storing it in a texture atlas to optimize memory bandwidth and allow for high instance counts on hardware with limited per-instance attribute support.

### [Square-based voxel rendering optimizations](19791-square-based-voxel-rendering-optimizations.md)
Square-based voxel rendering optimizations are techniques designed to reduce the computational load and rasterization overhead when rendering voxel models as geometric primitives (squares or cubes). The primary problem addressed is the excessive number of pixels overwritten due to redundant rasterization of non-visible or distant voxels. These methods distinguish themselves from general geometry rendering by exploiting the structured, grid-based nature of voxel data to skip calculations for occluded or insignificant voxels, often transitioning from square primitives to point primitives at distance.

### [Chunk-Based Voxel Rendering](21851-chunk-based-voxel-rendering.md)
Chunk-Based Voxel Rendering is a method that subdivides a voxel world into fixed-size spatial units (chunks), generating a single mesh and vertex buffer per chunk to optimize rendering performance. It solves the problem of excessive CPU overhead and rendering lag associated with processing individual voxels by allowing the graphics pipeline to handle visibility via standard rasterization, rather than per-voxel culling. It differs from [Binary Volume Rendering](1015-binary-volume-rendering-opacity-thresholding.md) by explicitly constructing geometric primitives (meshes) rather than relying on scalar field thresholding, and from [Instancing with Procedural/Shader Generation](2794-instancing-with-procedural-shader-generation.md) by pre-computing and storing static vertex buffers for chunks rather than generating geometry procedurally per draw call.

### TLAS Instance Traversal
Manages transformed voxel objects by storing local acceleration structures and applying inverse rotations during ray queries [S8, unofficial]. Rays are transformed into instance local space via inverse rotation (transpose, since the matrix is orthogonal) [S8, unofficial]. The `VoxelInstance` structure contains a local `BrickPool` (BLAS), rotation matrix, and bounding sphere (circumsphere of cube diagonal) [S8, unofficial].

### Transient Geometry Caching
Replaces the `my_DrawVolume()` routine to cache transient polygonization geometry across frames [S9]. It invokes `voGeometryAction::drawUtility()` to draw the volumetric object efficiently [S9]. This simplifies volume rendering code by amortizing polygonization cost, but sacrifices precise control over rendering specifics compared to explicit polygonization [S9]. A pitfall is that `drawUtility()` lacks precise semantics and may change in future releases; applications requiring exact control should use explicit polygonization instead [S9].

### Instance Rendering per Voxel Face
A rendering optimization where geometry is not stored per vertex but per voxel face, using instance rendering to draw faces [S10, unofficial]. This reduces memory usage by a factor of 4 compared to storing full vertex data per face [S10, unofficial].

### Instanced Mesh Building
Computes a mask (using `visible_mask(filled)` if `cull_hidden` is True, otherwise `filled`) [S11, unofficial]. Coordinates are obtained via `np.argwhere(mask)` returning an $(N, 3)$ array [S11, unofficial]. Offsets are computed as `coords.astype('f4')` [S11, unofficial]. Colors are computed as `grid.rgba[xs, ys, zs].astype('f4') / 255.0` [S11, unofficial]. Pick IDs are linear indices `xs * (Y * Z) + ys * Z + zs` [S11, unofficial]. Selection is determined by `selection_mask[xs, ys, zs].astype('f4')` or zeros [S11, unofficial]. Linear ID to coordinate decoding uses `x = pick_id // (Y * Z)`, `rem = pick_id % (Y * Z)`, `y = rem // Z`, `z = rem % Z` [S11, unofficial]. The instance buffer carries offset (3f), color (4f), pick_id (1f), and selected (1f) [S11, unofficial].

### Voxel Rendering (Object-Order)
Rendering a voxel grid by meshing it: culling faces shared between two solid cells and rasterizing only the boundary faces [S12, unofficial]. A voxel representation stores the scene as a 3D grid of cells, marking each as solid/empty or assigning density and color [S12, unofficial].

### Cube Rendering
Rendering technique where each solid voxel is drawn as a cube made of 12 triangles. The output is intentionally blocky [S13, unofficial]. For each solid voxel, a cube geometry consisting of 12 triangles is generated [S13, unofficial]. Optimization: Skip drawing faces that are hidden inside the world (adjacent to other solid voxels) [S13, unofficial]. Used by Minecraft [S13, unofficial].

## Background
The concept of rendering voxels as geometry dates back to early scientific and medical imaging, where volumetric data (such as CT or MRI scans) was naturally represented as a grid of density samples [S12, unofficial]. The technique gained widespread popularity in gaming with the rise of voxel-based games like Minecraft, which utilized simple cube rendering with face culling to achieve real-time performance [S13, unofficial]. Modern implementations leverage GPU instancing and texture arrays to efficiently render many cubes with minimal draw calls, addressing performance bottlenecks of naive geometry submission such as separate draw calls per cube or numerous VAOs [S2, S6, unofficial]. The family has evolved to include sparse storage structures, chunk-based management, and advanced shading techniques to support large-scale, dynamic voxel worlds [S1, S4, unofficial].

## Sources
[S1] upupming/volume-rendering, https://github.com/upupming/volume-rendering, fetched 2026-10-26 (unofficial)
[S2] Best strategy on VAO and texture coordinates for voxel rendering?, https://gamedev.stackexchange.com/questions/128440/best-strategy-on-vao-and-texture-coordinates-for-voxel-rendering, fetched 2026-10-26 (unofficial)
[S3] mik14a/VOX4U, https://github.com/mik14a/VOX4U, fetched 2026-10-26 (unofficial)
[S4] UE4 Voxel: Instancing vs Chunking | Zades Dev Blog, https://zadesio.wordpress.com/2020/07/31/ue4-voxel-instancing-vs-chunking/, fetched 2026-10-27 (unofficial)
[S5] Voxel Instancing, http://procworld.blogspot.com/2013/09/voxel-instancing.html, fetched 2026-10-27 (unofficial)
[S6] Best strategy on VAO and texture coordinates for voxel rendering?, https://gamedev.stackexchange.com/questions/128440, fetched 2026-10-28 (unofficial)
[S7] Texturing different block types on an optimized voxel mesh, https://gamedev.stackexchange.com/questions/185036, fetched 2026-10-30 (unofficial)
[S8] NiekMSoftware/bad-apple-voxel-raytracer, https://github.com/NiekMSoftware/bad-apple-voxel-raytracer, fetched 2026-10-24 (unofficial)
[S9] Appendix A. Volume Rendering Examples, https://techpubs.jurassic.nl/library/manuals/3000/007-3720-002/sgi_html/apa.html, fetched 2026-10-30
[S10] Voxel rendering improvements, https://github.com/Doodle-Studios/limonite-client/issues/1, fetched 2026-10-26 (unofficial)
[S11] HollaFoil/Voxmat, https://github.com/HollaFoil/Voxmat, fetched 2026-10-28 (unofficial)
[S12] A field guide to rendering: from triangles to Gaussians, https://www.4rknova.com/blog/2026/07/19/a-field-guide-to-rendering, fetched 2026-10-27 (unofficial)
[S13] A visual guide to voxels - Tiger's Place, https://tigerabrodi.blog/a-visual-guide-to-voxels, fetched 2026-10-27 (unofficial)
