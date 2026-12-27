# GPU-based Projected Tetrahedra

Also called: Tetrahedral Projection using Vertex Shaders, Two-Shader PT, Vertex Shader PT

## Overview
GPU-based Projected Tetrahedra is a method for interactive volume rendering of unstructured scalar data that offloads the classification and decomposition of tetrahedral cells to the graphics processing unit (GPU) using programmable vertex shaders [S2, unofficial][S3, unofficial][S4, unofficial]. It solves the bottleneck of CPU-based sorting and projection by performing volume scan conversion directly on the GPU, allowing for the visualization of large unstructured datasets at interactive frame rates [S1, unofficial][S4, unofficial]. Unlike its sibling [Hardware-Assisted Projected Tetrahedra](1729-hardware-assisted-projected-tetrahedra.md), which may rely on more complex fixed-function or hybrid approaches, this method explicitly uses vertex shaders to implement a finite automata-like classification logic within a fixed-topology basis graph [S2, unofficial][S3, unofficial]. While the original vertex shader implementation maps geometric computations to the GPU via a fixed topology [S2, unofficial][S3, unofficial][S4, unofficial], later variants employ two fragment shaders to compute projections and render elements, avoiding redundant projections [S1, unofficial].

## How it works
The method projects 3D tetrahedral cells into 2D screen space, decomposes them into rasterizable triangles, and composites them using hardware blending, building on the shared principles of [Hardware-Assisted Projection](5625-hardware-assisted-projection.md) [S1, unofficial][S2, unofficial][S3, unofficial][S4, unofficial].

### Inputs and Outputs
*   **Inputs:** A set of tetrahedral cells defined by their four 3D vertices and associated scalar values (thickness/density) [S1, unofficial][S4, unofficial]. The model data is stored in texture memory [S1, unofficial].
*   **Outputs:** A composited 2D image in the framebuffer, where each pixel contains the accumulated color and opacity of the tetrahedra intersecting that pixel [S2, unofficial][S3, unofficial][S4, unofficial].

### Data Structures
*   **Basis Graph:** A fixed topology used for all tetrahedra, consisting of four vertices of the cell plus one additional "phantom" vertex [S2, unofficial][S3, unofficial][S4, unofficial].
*   **Triangle Fan:** The geometric primitive sent to the GPU, comprising the four cell vertices and the phantom vertex [S2, unofficial][S3, unofficial][S4, unofficial].
*   **Lookup Table:** A buffer mapping cell thickness (scalar value) to color and opacity values [S2, unofficial][S3, unofficial][S4, unofficial].

### Numbered Steps
1.  **Preparation:** Store the tetrahedral model data in GPU texture memory [S1, unofficial]. No pre-processing of the data or additional data structures are required [S1, unofficial].
2.  **Primitive Submission:** For each tetrahedron, send the four vertices and an invalid phantom vertex to the GPU as a triangle fan [S2, unofficial][S3, unofficial][S4, unofficial].
3.  **Vertex Shader Classification:** A vertex program performs a series of geometric tests on the incoming vertices to determine the classification of the cell relative to the viewpoint [S2, unofficial][S3, unofficial][S4, unofficial].
4.  **Basis Graph Mapping:** Based on the classification results, map the original vertices to the fixed basis graph topology [S2, unofficial][S3, unofficial][S4, unofficial].
5.  **Phantom Vertex Calculation:** Calculate the position and attributes of the phantom vertex [S4, unofficial]. The thickness of the cell at the phantom vertex is determined by linearly interpolating the vertices [S2, unofficial][S3, unofficial][S4, unofficial].
6.  **Attribute Assignment:** Assign color and opacity to the phantom vertex by querying the lookup table using the calculated thickness [S2, unofficial][S3, unofficial][S4, unofficial].
7.  **Rasterization and Compositing:** Rasterize the modified faces (triangles) and composite them into the framebuffer using hardware blending [S2, unofficial][S3, unofficial][S4, unofficial].

### Pseudocode
The sources do not provide pseudocode for the vertex shader logic. [G] Standard vertex shader pipeline applies view and projection matrices to transform vertices to clip space, and passes interpolated attributes (color, opacity) to fragment shaders for compositing.

### Parameters
*   **Lookup Table:** Maps cell thickness to color and opacity values [S2, unofficial][S3, unofficial][S4, unofficial].
*   **Basis Graph Topology:** Fixed for all tetrahedra, ensuring consistent processing [S2, unofficial][S3, unofficial][S4, unofficial].

### Edge Cases and Pitfalls
*   **Topology Constraints:** Current GPUs cannot change the topology of graphics primitives dynamically. Therefore, the most general topology (the basis graph with the phantom vertex) must always be sent [S2, unofficial][S3, unofficial][S4, unofficial].
*   **Data Persistence:** No data can be saved across vertex primitives. Each primitive must be sent with all relevant data structures, as the GPU does not retain state between different tetrahedra [S2, unofficial][S3, unofficial][S4, unofficial].

## Subtopics

### [Cell Projection with 3D/2D Textures](1996-cell-projection-with-3d-2d-textures.md)
This method extends GPU-based Projected Tetrahedra by pre-computing volume rendering integrals into texture maps, enabling hardware-accelerated compositing of semi-transparent triangles. It supports arbitrary transfer functions via pre-integration using 3D textures, or approximates integral dependencies linearly using 2D textures to reduce memory usage. The 2D texture approximation is limited to linear transfer functions to avoid artifacts.

### [Hardware Caching for Projected Tetrahedra](2693-hardware-caching-for-projected-tetrahedra.md)
Hardware Caching for Projected Tetrahedra reduces redundant computations during tetrahedral volume rendering by storing geometric attributes and transformation matrices in buffers. It addresses the performance cost of recalculating edge lengths, face areas, and inverse tetrahedron matrices for every cell in a strip or under view changes.

### [On-the-fly Shell Geometry Construction](13927-on-the-fly-shell-geometry-construction.md)
On-the-fly shell geometry construction is a method for generating shell geometry (tetrahedrons or prisms) dynamically on the GPU during runtime, enabling shell mapping techniques to be applied to animated surfaces rather than requiring static, offline CPU preprocessing. It differs from traditional shell mapping by eliminating data-dependent preprocessing steps; instead, it uses a deterministic, data-independent rule based on vertex indices to ensure consistency between adjacent prisms, allowing for full parallelization in compute shaders.

### [Sorted Rasterization of Projected Tetrahedra](23441-sorted-rasterization-of-projected-tetrahedra.md)
Projected Tetrahedra with CUDA is an interactive volume rendering method for scalar data on unstructured tetrahedral grids that offloads the computationally intensive projection and sorting stages to the GPU using CUDA, while retaining OpenGL/GLSL for rasterization and compositing. It solves the bottleneck of CPU-based tetrahedron classification and sorting, enabling the visualization of tens of millions of cells at interactive frame rates. Unlike its sibling On-the-fly Shell Geometry Construction, which constructs explicit shell geometry, this method projects tetrahedra directly into screen-space triangles. It differs from Sorted Rasterization of Projected Tetrahedra by using a dedicated CUDA kernel for sorting via the Thrust library rather than relying solely on GPU rasterization order or CPU sorting.

### Bunyk Tetrahedral Projection
Bunyk Tetrahedral Projection is a hybrid approach for tetrahedral meshes that projects the complete mesh onto the screen to simplify the problem from 3D to 2D, using precomputed adjacency information for correct accumulation order [S5, unofficial]. It projects the complete mesh onto the screen [S5, unofficial].

### GPU-based Tetrahedral Projection Code
GPU-based Tetrahedral Projection Code is a method for projecting cells onto the detector, specifically used to simulate the initial set of radiation leaving the hohlraum [S6, unofficial]. It subdivides collapsed cells (single point) and cells with coinciding vertices or nonconvex quadrilateral faces into tetrahedra [S6, unofficial]. It projects remaining hexahedra using the method of Max [S6, unofficial].

## Operating characteristics
*   **Performance:** Capable of rendering over 2.0 million tetrahedra per second (Tet/s) on contemporary graphics hardware [S1, unofficial].
*   **Memory Footprint:** Occupies a substantially smaller memory footprint compared to ray-casting approaches [S1, unofficial].
*   **Scalability:** Allows interactive viewing of large unstructured datasets on a desktop personal computer [S1, unofficial].
*   **Strengths:** No pre-processing of data is required; no additional data structures are needed; leverages commodity graphics hardware for interactive rates [S1, unofficial].
*   **Limitations:** Requires sending the full basis graph topology for every tetrahedron, which can be bandwidth-intensive [S2, unofficial][S3, unofficial][S4, unofficial].

## Background
GPU-based Projected Tetrahedra was introduced by Wylie et al. as an extension of the Projected Tetrahedra (PT) algorithm [S2, unofficial][S3, unofficial][S4, unofficial]. It was designed to leverage the programmable vertex shaders available on commodity graphics cards to perform volume scan conversion within the GPU [S1, unofficial][S2, unofficial][S3, unofficial][S4, unofficial]. It is competitive with recent ray-casting approaches in terms of speed while offering better memory efficiency [S1, unofficial].

## Sources
[S1] Volume and Isosurface Rendering with GPU‐Accelerated Cell Projection, https://www.researchgate.net/publication/227523087_Volume_and_Isosurface_Rendering_with_GPU-Accelerated_Cell_Projection, fetched 2026-10-27 (unofficial)
[S2] PDF A Survey of GPU-Based Volume Rendering of Unstructured Grids, https://www.sci.utah.edu/~stevec/papers/gputet_survey.pdf, fetched 2026-10-27 (unofficial)
[S3] A Survey of GPU-Based Volume Rendering of Unstructured Grids., https://www.researchgate.net/publication/220162223_A_Survey_of_GPU-Based_Volume_Rendering_of_Unstructured_Grids, fetched 2026-10-28 (unofficial)
[S4] A Survey of GPU-Based Volume Rendering of ..., https://www.sci.utah.edu/~csilva/papers/rita2005.pdf, fetched 2026-10-29 (unofficial)
[S5] Interactive Volume Rendering Techniques, https://www.scribd.com/document/479714183/Interactive-Volume-Rendering-with-Ray-Tracing, fetched 2026-10-25 (unofficial)
[S6] Hardware-Accelerated Simulated Radiography, https://digital.library.unt.edu/ark:/67531/metadc876978/?q=front-to-back compositing, fetched 2026-10-29 (unofficial)
