# GPU-based Ray-casting for Unstructured Grids

Also called: GPU Ray-Casting for Unstructured Grids, Ours, Per-pixel intersection list method

## Overview
This method is a GPU-accelerated volume rendering algorithm for unstructured grid data that guarantees accurate results for non-convex meshes by employing per-pixel intersection lists [S1, unofficial][S2, unofficial]. It maps irregular unstructured grid data to GPU hardware using array-based data structures and image-tile based ray distribution to improve memory access efficiency and ray-coherency [S1, unofficial][S2, unofficial]. Unlike sibling methods like [GPU-based Ray Traversal on Tetrahedral Meshes](3165-gpu-based-ray-traversal-on-tetrahedral-meshes.md) which traverse the mesh directly, this method pre-computes intersection lists and processes them on the GPU [S1, unofficial][S2, unofficial].

## How it works
**Inputs and Outputs:**
*   **Inputs:** Unstructured grid mesh (vertices, faces, connectivity), volume scalar field values associated with vertices or cells, camera parameters (view matrix, projection matrix, image resolution), and transfer function parameters [S1, unofficial][S2, unofficial].
*   **Outputs:** A 2D color/opacity image [S1, unofficial][S2, unofficial].

**Data Structures:**
1.  **Per-Pixel Intersection List (Array Representation):** Instead of linked lists, which cause irregular memory access on GPUs, intersection lists for all faces are represented as a contiguous array [S1, unofficial][S2, unofficial].
    *   *Layout:* The sources describe a "novel construction algorithm" for this array but do not provide the exact bit-packing or field layout (e.g., head pointers, next indices, or face IDs) [S1, unofficial][S2, unofficial].
2.  **View-Dependent Face Information (VDFI):** Geometric data required for ray-face intersection, computed on-demand during traversal [S1, unofficial].

**Algorithm Steps:**
1.  **Preprocessing (Intersection List Construction):** Construct the per-pixel intersection lists for all pixels in the image and store them in a flat array optimized for GPU memory access [S1, unofficial][S2, unofficial]. *Note: The specific construction algorithm is not detailed in the provided sources [S1, unofficial][S2, unofficial].*
2.  **Ray Distribution (Image-Tile Based):** Divide the image into square image-tiles of a fixed size [S1, unofficial][S2, unofficial]. Map a 2D thread block to each image-tile, where the dimensions of the thread block match the dimensions of the image-tile [S1, unofficial][S2, unofficial]. Each thread in the block handles one ray corresponding to a pixel in the tile [S1, unofficial][S2, unofficial]. This grouping improves ray-coherency within the warp and reduces L2 cache transactions by approximately 21% compared to naive pixel-order distribution [S1, unofficial].
3.  **Ray Casting (Per-Thread Execution):** For each ray, iterate through the pre-computed intersection list array [S1, unofficial][S2, unofficial]. For each face in the list, perform an on-demand calculation of the VDFI for the current face [S1, unofficial]. Compute the intersection of the ray with the face using the VDFI [S1, unofficial]. If an intersection is found, compute the color and opacity contribution of the segment within the cell and accumulate it into the ray's buffer using front-to-back blending [S1, unofficial][S2, unofficial].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
# Kernel: RayCastingTile
# Each thread handles one pixel in a square image-tile
# TILE_SIZE, blockIdx, threadIdx, output_image are standard CUDA simulation variables [G]
def RayCastingTile(pixel_offsets, face_indices, mesh_vertices, mesh_faces, camera, transfer_func, width, height):
    # 1. Thread and pixel coordinates
    tile_x = blockIdx.x * TILE_SIZE
    tile_y = blockIdx.y * TILE_SIZE
    thread_x = threadIdx.x
    thread_y = threadIdx.y
    pixel_x = tile_x + thread_x
    pixel_y = tile_y + thread_y

    if pixel_x >= width or pixel_y >= height:
        return

    # 2. Compute ray origin and direction from camera parameters [G]
    inv_proj = inverse(camera.projection_matrix)
    inv_view = inverse(camera.view_matrix)
    ndc_x = (2.0 * pixel_x / width) - 1.0
    ndc_y = (2.0 * pixel_y / height) - 1.0
    ray_dir_cam = normalize(vec4(ndc_x, ndc_y, -1.0, 0.0) * inv_proj)
    ray_dir = normalize((vec4(ray_dir_cam.xyz, 0.0) * inv_view).xyz)
    ray_origin = camera.position

    # 3. Initialize front-to-back accumulation buffers
    acc_color = vec3(0.0)
    acc_opacity = 0.0

    # 4. Retrieve intersection list bounds from flat array
    idx = pixel_y * width + pixel_x
    start = pixel_offsets[idx]
    end = pixel_offsets[idx + 1]

    # 5. Iterate through faces in the list (front-to-back order implied by construction)
    for i in range(start, end):
        face_id = face_indices[i]
        # 6. On-demand VDFI calculation
        # Compute geometric face properties relative to the ray [G]
        v = mesh_vertices[mesh_faces[face_id]]
        face_normal = cross(v[1] - v[0], v[2] - v[0])
        face_center = (v[0] + v[1] + v[2]) / 3.0

        # 7. Ray-Face Intersection Test [G]
        t, u, v_bary = intersect_triangle(ray_origin, ray_dir, v[0], v[1], v[2])

        if t > 0: # Intersection found
            hit_point = ray_origin + t * ray_dir
            # 8. Sample volume data and apply transfer function [G]
            scalar_value = interpolate_volume(mesh_vertices, mesh_faces, hit_point)
            color, opacity = apply_transfer_function(transfer_func, scalar_value)

            # 9. Front-to-back blending
            acc_color = acc_color + (1.0 - acc_opacity) * opacity * color
            acc_opacity = acc_opacity + (1.0 - acc_opacity) * opacity

            if acc_opacity >= 1.0:
                break # Ray is fully opaque, stop processing

    # 10. Write result to output image
    output_image[pixel_y, pixel_x] = acc_color
```

**Parameters:**
*   **Image-Tile Size:** Determines the 2D thread block size [S1, unofficial][S2, unofficial]. Typical values are not explicitly given in the sources.
*   **Warp Size:** 32 threads (NVIDIA standard) [S1, unofficial].

**Edge Cases and Pitfalls:**
*   **Warp Divergence with Buffers:** Using thread-local VDFI buffers causes warp divergence [S1, unofficial]. If one thread in a warp misses the buffer, the entire warp is serialized, invalidating the benefit for other threads [S1, unofficial]. This is why the on-demand strategy is preferred [S1, unofficial][S2, unofficial].
*   **Non-Convex Meshes:** The per-pixel intersection list approach is specifically chosen to guarantee accuracy for non-convex meshes, unlike some cell projection methods [S1, unofficial][S2, unofficial].
*   **Memory Access:** Linked lists are inappropriate for GPU memory access patterns; arrays must be used [S1, unofficial][S2, unofficial].

## Subtopics

### [Pixel Ray Image (PRI)](2467-pixel-ray-image-pri.md)
The Pixel Ray Image (PRI) is a semi-regular data structure for volume rendering of unstructured grids that replaces the irregular mesh with a pixelized projection plane and 1D linear splines defined on sampling rays. It solves the difficulty of mapping irregular unstructured grid data efficiently to GPU hardware by leveraging coherent sample placement and 2D texture storage, avoiding the cell-ordering bottlenecks of direct ray-casting. Unlike sibling methods like [GPU-based Ray Traversal on Tetrahedral Meshes](3165-gpu-based-ray-traversal-on-tetrahedral-meshes.md) which traverse the mesh directly, PRI pre-computes a texture-based representation.

### [GPU-based Ray Traversal on Tetrahedral Meshes](3165-gpu-based-ray-traversal-on-tetrahedral-meshes.md)
A multi-pass hardware-based algorithm for volume rendering on unstructured tetrahedral meshes that traverses rays front-to-back, stopping at intersected cell faces to compute color and opacity for segments, and accumulating the volume integral entirely on graphics hardware to remove memory bottlenecks. It differs from CPU-based traversal by storing mesh and traversal data in GPU textures, enabling concurrent processing for all pixels. Unlike [Pixel Ray Image (PRI)](2467-pixel-ray-image-pri.md), which may use different accumulation strategies, this method strictly relies on iterative render passes to step through the tetrahedral connectivity.

### Hardware-accelerated unstructured volume rendering
A volume rendering technique introduced in EnSight in 2010 that decomposes unstructured geometry into tetrahedra and pushes that representation directly to the graphics card for hardware-accelerated rendering [S3, unofficial]. The method requires exclusive use of local graphics card memory [S3, unofficial]. For large datasets, the memory required on the local graphics card was insufficient, making the method impractical for real-world use [S3, unofficial]. Compared to the structured grid method, this method produces a more precise calculated volume but is significantly slower and less flexible regarding interactive response and memory constraints [S3, unofficial].

## Operating characteristics
*   **Time Complexity:** Not explicitly given in the sources [S1, unofficial][S2, unofficial]. The method achieves up to 36.5 times higher performance for the ray-casting process and 18.1–19.7 times higher performance for the entire volume rendering compared with the Bunyk algorithm using a CPU core [S1, unofficial][S2, unofficial].
*   **Memory Complexity:** The method uses an array-based representation for intersection lists to optimize memory access [S1, unofficial][S2, unofficial]. The on-demand VDFI calculation strategy reduces memory access by up to 1.5 times and L2 cache transactions by up to 4.5 times compared to using thread-local VDFI buffers (e.g., 256 slots) [S1, unofficial].
*   **Measured Performance:**
    *   Hardware: Nvidia GTX 1080 GPU [S1, unofficial].
    *   Comparison: Up to 8.2 times higher performance than a GPU-based cell projection method (HAVS) while generating more accurate rendering results [S1, unofficial][S2, unofficial].
    *   Cache Efficiency: Ray-casting with the image-tile distribution method took 21% less L2 cache transactions than using a naive pixel-order ray distribution approach [S1, unofficial].
    *   VDFI Strategy: On-demand calculation results in up to 3.9 times higher ray-casting performance for small datasets compared to using VDFI buffers, despite allowing duplicate computation [S1, unofficial].
*   **Strengths:**
    *   Guarantees accurate results for non-convex meshes [S1, unofficial][S2, unofficial].
    *   Memory and cache efficient due to on-demand VDFI calculation and image-tile distribution [S1, unofficial].
    *   High ray-casting performance on modern GPUs [S1, unofficial][S2, unofficial].
*   **Limitations:**
    *   Requires a novel construction algorithm for intersection lists which is not detailed [S1, unofficial][S2, unofficial].
    *   On-demand VDFI calculation may result in duplicate computations, though this is outweighed by cache benefits [S1, unofficial][S2, unofficial].
*   **When to Use:** When accurate rendering of non-convex unstructured grids is required and high performance on modern GPUs is needed [S2, unofficial].
*   **When Not to Use:** Not given in the sources.

## Background
The method was introduced by Gibeom Gu and Duksu Kim at KISTI (Korea Institute of Science & Technology Information) and KOREATECH (Korea University of Technology and Education) in the EUROVIS 2019 poster 'Accurate and Memory-Efficient GPU Ray-Casting Algorithm for Volume Rendering Unstructured Grid Data' [S1, unofficial]. It was later published in the ETRI Journal in February 2020 [S2, unofficial]. The method builds on the per-pixel intersection list concept from the Bunyk algorithm [S1, unofficial][S2, unofficial]. It addresses limitations in prior GPU approaches like VF-GPU, which used thread-local buffers that caused warp divergence on modern architectures [S1, unofficial].

## Sources
[S1] Accurate and Memory-Efficient GPU Ray-Casting Algorithm for Volume Rendering Unstructured Grid Data, https://doi.org/10.2312/eurp.20191150, fetched 2026-10-26 (unofficial)
[S2] (PDF) Tetrahedral projection using vertex shaders - ResearchGate, https://www.researchgate.net/publication/221247894_Tetrahedral_projection_using_vertex_shaders, fetched 2026-10-28 (unofficial)
[S3] DTIC ADA579690: EnSight Volume Visualization, https://archive.org/details/DTIC_ADA579690, fetched 2026-10-26 (unofficial)
