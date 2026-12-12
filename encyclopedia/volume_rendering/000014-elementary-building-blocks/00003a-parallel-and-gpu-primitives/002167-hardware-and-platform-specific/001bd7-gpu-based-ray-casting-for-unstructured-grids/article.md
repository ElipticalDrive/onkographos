# GPU-based Ray-casting for Unstructured Grids

Also called: GPU Ray-Casting for Unstructured Grids, Ours, Per-pixel intersection list method

## Overview
This method is a GPU-based ray-casting algorithm designed for the volume rendering of unstructured grid data, specifically addressing the challenges of irregular memory access and non-convex mesh accuracy [S1, S2, unofficial]. It guarantees accurate rendering results for non-convex meshes by employing per-pixel intersection lists, a concept adapted from the Bunyk algorithm, while optimizing memory access patterns and ray-coherency through an image-tile-based distribution strategy [S1, S2, unofficial]. Unlike sibling methods such as [GPU-based Ray Traversal on Tetrahedral Meshes](3165-gpu-based-ray-traversal-on-tetrahedral-meshes.md) which traverse mesh connectivity directly, or [Pixel Ray Image (PRI)](2467-pixel-ray-image-pri.md) which pre-computes texture-based projections, this method performs on-the-fly ray-casting using array-based intersection lists and on-demand View-Dependent Face Information (VDFI) calculation to maximize GPU throughput [S1, S2, unofficial].

## How it works
**Inputs and Outputs:**
*   **Inputs:** Unstructured grid mesh (vertices and faces), scalar field data associated with vertices or cells, camera parameters (position, orientation, field of view), and rendering parameters (transfer function, ray step size).
*   **Outputs:** A 2D image (color and opacity) for the specified view.

**Data Structures:**
1.  **Intersection Lists:** Instead of linked lists, which cause irregular memory access on GPUs, intersection lists for all pixels are represented as a contiguous array [S1, S2, unofficial]. This array stores the indices of mesh faces intersected by each ray. The construction of this array is performed on the CPU or via a specialized GPU kernel prior to rendering [S2, unofficial].
2.  **Mesh Data:** Vertices and face connectivity stored in GPU global memory, optimized for coalesced access [S1, S2, unofficial].
3.  **Scalar Field:** Stored in GPU texture memory or uniform buffers for efficient interpolation [S1, S2, unofficial].

**Algorithm Steps:**
1.  **Image-Tile Ray Distribution:** Divide the image into square image-tiles. Assign a 2D thread block to each image-tile, where each thread in the block handles one ray within that tile [S1, S2, unofficial]. This grouping improves ray-coherency among threads in the same warp and block [S1, S2, unofficial].
2.  **Ray Casting Loop:** For each thread (ray):
    a.  **Intersection List Access:** Retrieve the pre-computed intersection list for the current pixel from the global array [S1, S2, unofficial].
    b.  **Face Traversal:** Iterate through the faces in the intersection list. For each face, determine if the ray intersects the face segment within the current voxel/cell boundary [S1, S2, unofficial].
    c.  **On-Demand VDFI Calculation:** When a ray intersects a face, compute the View-Dependent Face Information (VDFI) on-demand [S1, S2, unofficial]. VDFI typically includes geometric properties such as the face normal, centroid, or barycentric coordinates required for shading or interpolation [S1, S2, unofficial].
    d.  **Volume Integration:** Sample the scalar field at the intersection points or along the ray segment within the cell. Apply the transfer function to compute color and opacity [S1, S2, unofficial].
    e.  **Front-to-Back Accumulation:** Accumulate the color and opacity contributions from front to back using the standard volume rendering integral [S1, S2, unofficial].
3.  **Image Output:** Write the accumulated color and opacity for each pixel to the frame buffer [S1, S2, unofficial].

**Formulas:**
*   **Ray Equation:** $R(t) = O + tD$, where $O$ is the ray origin, $D$ is the ray direction, and $t$ is the distance [S1, S2, unofficial].
*   **Volume Rendering Integral:** $C = \sum_{i=1}^{N} c_i \alpha_i \prod_{j=1}^{i-1} (1 - \alpha_j)$, where $c_i$ is the color, $\alpha_i$ is the opacity, and $N$ is the number of samples [S1, S2, unofficial].
*   **VDFI:** Computed on-demand when a ray intersects a face. Specific formulas for VDFI depend on the geometric primitives used (e.g., plane intersection) [S1, S2, unofficial].

**Parameters:**
*   **Image-Tile Size:** Square tiles used for thread block mapping. Typical sizes are not explicitly given, but the method emphasizes using a 2D thread block matching the tile size [S1, S2, unofficial].
*   **Warp Size:** 32 threads (NVIDIA standard) [S1, S2, unofficial].

**Edge Cases and Pitfalls:**
*   **Warp Divergence:** Using per-thread local buffers for VDFI causes warp divergence. If one thread in a warp misses the buffer, the entire warp is serialized, negating performance benefits [S1, S2, unofficial]. The on-demand strategy avoids this [S1, S2, unofficial].
*   **Memory Access:** Linked lists for intersection lists lead to irregular memory access, which is inefficient on GPUs. Array-based lists are required [S1, S2, unofficial].
*   **Non-Convex Meshes:** The method guarantees accuracy for non-convex meshes by using per-pixel intersection lists, unlike some prior GPU methods that may fail in these cases [S1, S2, unofficial].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
# Kernel: RayCastUnstructuredGrid
# Each thread handles one ray corresponding to a pixel in an image-tile

def RayCastUnstructuredGrid(ray_origin, ray_direction, intersection_lists, mesh_faces, scalar_field):
    # Get pixel index from thread/block indices
    pixel_idx = get_pixel_index()
    
    # Retrieve intersection list for this pixel
    # intersection_lists is a flat array of face indices per pixel
    face_indices = get_intersection_list(pixel_idx, intersection_lists)
    
    color = vec3(0.0)
    alpha = 0.0
    
    for face_idx in face_indices:
        # Get face geometry
        face = mesh_faces[face_idx]
        
        # Check intersection of ray with face
        t, u, v = intersect_ray_face(ray_origin, ray_direction, face)
        
        if t > 0 and 0 <= u <= 1 and 0 <= v <= 1:
            # On-demand VDFI calculation
            # Compute necessary geometric info (e.g., normal, centroid)
            vdfi = compute_vdfi_on_demand(face, ray_origin, ray_direction)
            
            # Sample scalar field at intersection point
            # Interpolate using barycentric coordinates (u, v) or similar
            scalar_value = sample_scalar_field(face, u, v, scalar_field)
            
            # Apply transfer function
            c, a = apply_transfer_function(scalar_value)
            
            # Front-to-back accumulation
            # C_new = C_old + c * a * (1 - alpha_old)
            # alpha_new = alpha_old + a * (1 - alpha_old)
            color = color + c * a * (1.0 - alpha)
            alpha = alpha + a * (1.0 - alpha)
            
            if alpha >= 1.0:
                break
                
    return color, alpha
```

## Subtopics

### [Pixel Ray Image (PRI)](2467-pixel-ray-image-pri.md)
The Pixel Ray Image (PRI) is a semi-regular data structure for volume rendering of unstructured grids that replaces the irregular mesh with a pixelized projection plane and 1D linear splines defined on sampling rays. It solves the difficulty of mapping irregular unstructured grid data efficiently to GPU hardware by leveraging coherent sample placement and 2D texture storage, avoiding the cell-ordering bottlenecks of direct ray-casting. Unlike sibling methods like [GPU-based Ray Traversal on Tetrahedral Meshes](3165-gpu-based-ray-traversal-on-tetrahedral-meshes.md) which traverse the mesh directly, PRI pre-computes a texture-based representation.

### [GPU-based Ray Traversal on Tetrahedral Meshes](3165-gpu-based-ray-traversal-on-tetrahedral-meshes.md)
A multi-pass hardware-based algorithm for volume rendering on unstructured tetrahedral meshes that traverses rays front-to-back, stopping at intersected cell faces to compute color and opacity for segments, and accumulating the volume integral entirely on graphics hardware to remove memory bottlenecks. It differs from CPU-based traversal by storing mesh and traversal data in GPU textures, enabling concurrent processing for all pixels. Unlike [Pixel Ray Image (PRI)](2467-pixel-ray-image-pri.md), which may use different accumulation strategies, this method strictly relies on iterative render passes to step through the tetrahedral connectivity.

### Hardware-accelerated unstructured volume rendering
A volume rendering technique introduced in EnSight in 2010 that decomposes unstructured geometry into tetrahedra and pushes that representation directly to the graphics card for hardware-accelerated rendering [S3, unofficial]. The method requires exclusive use of local graphics card memory. For large datasets, the memory required on the local graphics card was insufficient, making the method impractical for real-world use [S3, unofficial]. Compared to the structured grid method, this method produces a more precise calculated volume but is significantly slower and less flexible regarding interactive response and memory constraints [S3, unofficial].

## Operating characteristics
*   **Time Complexity:** The method achieves up to 36.5 times higher performance for the ray-casting process and 18.1 times higher performance for the entire volume rendering compared with the Bunyk algorithm using a CPU core [S1, S2, unofficial]. It also shows up to 8.2 times higher performance than a GPU-based cell projection method (HAVS) while generating more accurate rendering results [S1, S2, unofficial].
*   **Memory Complexity:** The method uses array-based intersection lists to optimize memory access. The on-demand VDFI calculation strategy reduces memory access by up to 1.5 times and L2 cache transactions by up to 4.5 times compared to using VDFI buffers, while increasing L1 cache hit ratio by about 18% [S1, S2, unofficial].
*   **Scaling:** The image-tile based ray distribution method improves cache utilization efficiency, taking 21% less L2 cache transactions than a naive pixel-order ray distribution approach [S1, S2, unofficial].
*   **Strengths:** Guarantees accurate results for non-convex meshes, high performance on modern GPUs, memory and cache efficient due to on-demand VDFI calculation and array-based intersection lists [S1, S2, unofficial].
*   **Limitations:** Requires pre-computation of intersection lists. The on-demand VDFI calculation may result in duplicate computations, although this is outweighed by performance gains on modern GPUs [S1, S2, unofficial].
*   **When to use:** When accurate rendering of non-convex unstructured grids is required, and high performance on modern GPU hardware is desired.
*   **When not to use:** When memory constraints on the GPU are extremely tight and pre-computation of intersection lists is not feasible, or when approximate results are acceptable and simpler methods (like cell projection) are preferred for speed [S1, S2, unofficial].

## Background
The method was introduced by Gibeom Gu and Duksu Kim at KISTI and KOREATECH in the EUROVIS 2019 poster 'Accurate and Memory-Efficient GPU Ray-Casting Algorithm for Volume Rendering Unstructured Grid Data' [S1, S2, unofficial]. It builds on the Bunyk algorithm, adapting its per-pixel intersection list concept for GPU execution [S1, S2, unofficial]. Prior approaches, such as VF-GPU, used per-thread local buffers for VDFI, which were found to be inefficient on modern GPUs due to warp divergence [S1, S2, unofficial]. The method was applied to three unstructured grid datasets with different characteristics [S2, unofficial].

## Sources
[S1] Accurate and Memory-Efficient GPU Ray-Casting Algorithm for Volume Rendering Unstructured Grid Data, https://doi.org/10.2312/eurp.20191150, fetched 2026-10-26 (unofficial)
[S2] (PDF) Tetrahedral projection using vertex shaders - ResearchGate, https://www.researchgate.net/publication/221247894_Tetrahedral_projection_using_vertex_shaders, fetched 2026-10-28 (unofficial)
[S3] DTIC ADA579690: EnSight Volume Visualization, https://archive.org/details/DTIC_ADA579690, fetched 2026-10-26 (unofficial)
