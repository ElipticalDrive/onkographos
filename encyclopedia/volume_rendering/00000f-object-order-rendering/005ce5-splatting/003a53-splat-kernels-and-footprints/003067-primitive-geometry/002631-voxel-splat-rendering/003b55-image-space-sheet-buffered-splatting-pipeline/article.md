# Image-Space Sheet-Buffered Splatting Pipeline

Also called: GPU ISBS, GPU-based ISSB Splatting, GPU-based Image-Space Sheet-Buffered Splatting, ISSB Splatting on the GPU, Image-Space Sheet-Buffered Splatting, Image-Space Sheet-Buffered Splatting on the GPU

## Overview
Image-Space Sheet-Buffered Splatting Pipeline (GPU ISBS) is a volume rendering technique that processes voxels in slabs parallel to the image plane, performing bucket construction, depth sorting, and voxel transformation entirely on the GPU to avoid CPU-GPU memory transfer bottlenecks [S1, S2, S3, unofficial]. It differs from CPU-based ISSB implementations by using GPGPU sorting to implicitly define buckets and OpenGL depth testing to manage bucket boundaries, rather than scattering voxels into pre-allocated CPU-side structures [S1, S3, unofficial]. It builds on [Voxel Splat Rendering](3730-voxel-splat-rendering.md) and differs from [Orthographic Voxel Sprite Rendering](16665-orthographic-voxel-sprite-rendering.md) by supporting perspective projection and explicit depth sorting for correct compositing order [S1, S3, unofficial].

## How it works
The pipeline processes selected non-empty voxels through a sequence of GPU-based stages using 2D textures as the primary data structure [S1, S2, S3, unofficial].

### Inputs and Outputs
- **Input**: A set of selected non-empty voxels, each defined by 3D coordinates $(x, y, z)$ and a property value $v$ (e.g., density or opacity) [S2, S3, unofficial].
- **Output**: A composited 2D image buffer.

### Data Structures
All intermediate data is stored in 2D textures attached to Frame Buffer Objects (FBOs) [S2, S3, unofficial]. The format `FP32RGBA` is used, providing 32-bit floating-point precision for each channel [S2, unofficial].

1.  **Voxels Texture**: Stores the initial voxel data [S3, unofficial].
    -   Layout: `<x, y, z, v>`
    -   Channels: RGB store 3D coordinates $(x, y, z)$; Alpha stores the voxel property value $v$.
2.  **View Transformed Voxels Texture**: Stores voxels transformed into the viewing coordinate system [S1, unofficial].
    -   Layout: `<i, j, b, v>`
    -   Channels: R and G store 2D raster projection coordinates $(i, j)$; B stores the depth value $b$ in viewing coordinates; Alpha stores the voxel property value $v$ [S3, unofficial].
3.  **Depth-Sorted Voxels Texture**: Stores the voxels from the View Transformed texture sorted by depth $b$ [S1, unofficial].
    -   Layout: Same as View Transformed Voxels Texture `<i, j, b, v>`.
    -   This texture provides an implicit representation of buckets, where slabs correspond to overlapping sorted subsequences of voxels [S3, unofficial].
4.  **Auxiliary Texture**: Used during bucket boundary detection [S3, unofficial].
    -   Layout: `<bucket\_idx\_x, bucket\_idx\_y, z\_test, voxel\_idx>`
    -   Channels: R and G store the bucket coordinates (for indexing the Buckets Texture); B stores a false $z$ value inside the viewing frustum if the voxel is a bucket boundary, outside otherwise; Alpha stores the index of the voxel in the Depth-Sorted Voxels Texture [S3, unofficial].
5.  **Buckets Texture**: Stores the position (index) of the last voxel of each bucket [S3, unofficial].
    -   Layout: Implicitly indexed by bucket ID.
    -   Content: The index of the boundary voxel for each bucket.
6.  **Kernel Footprints Texture**: Stores pre-computed kernel footprints for splatting [S3, unofficial].

### Parameters
-   **Voxel Kernel Radius ($r$)**: Determines the number of previous and following buckets that affect a single slab. A slab $i$ is affected by buckets $i-r$ to $i+r$ [S3, unofficial].
-   **Texture Memory Limit**: The maximum texture size is $4096 \times 4096$, allowing up to 16 million selected voxels [S3, unofficial].
-   **Sorting Algorithm**: Bitonic Sort (specifically Govindaraju et al.'s implementation) is used for depth sorting [S3, unofficial].

### Steps

1.  **Load Voxels**: Load selected non-empty voxels into the **Voxels Texture** on the GPU [S2, unofficial].
2.  **Viewing Transform**: Compute the **View Transformed Voxels Texture** using a fragment shader [S3, unofficial].
    -   For each texel in the Voxels Texture, transform the voxel coordinates $(x, y, z)$ using the viewing matrix [S3, unofficial].
    -   Store the 2D raster projection coordinates $(i, j)$ in R and G [S3, unofficial].
    -   Store the depth value $b$ in viewing coordinates in B [S3, unofficial].
    -   Store the voxel property value $v$ in Alpha [S3, unofficial].
    -   Resulting layout: `<i, j, b, v>` [S2, S3, unofficial].
3.  **GPGPU Sorting**: Sort the **View Transformed Voxels Texture** by depth to produce the **Depth-Sorted Voxels Texture** [S2, S3, unofficial].
    -   Use a GPU Bitonic Sort [S2, S3, unofficial].
    -   The sorting key is the depth value $b$ (B channel) [S3, unofficial].
    -   Use Multiple Render Targets (MRT) to store keys and values in separate textures [S3, unofficial].
    -   One texture stores keys ($b$), the other stores values (voxel index) [S3, unofficial].
    -   A fragment shader fills the render targets with $b$ as the key and the voxel index as the value [S3, unofficial].
    -   Another fragment shader fills the **Depth-Sorted Voxels Texture** from the sorted render targets [S3, unofficial].
4.  **Bucket Size Computation**: Compute the **Buckets Texture** on the GPU in two steps to avoid inefficient scattering [S1, S3, unofficial].
    -   **Step 4a (Boundary Detection)**: Render the **Depth-Sorted Voxels Texture** into the **Auxiliary Texture** using a fragment shader [S3, unofficial].
        -   A voxel $i$ is a bucket boundary if the center of the next voxel ($i+1$) falls inside the next slab [S3, unofficial].
        -   If voxel $i$ is a boundary, write its bucket coordinates to R/G, a valid $z$ (e.g., 0.5) to B, and its index to Alpha [S3, unofficial].
        -   If not a boundary, write an invalid $z$ (outside frustum) to B [S3, unofficial].
    -   **Step 4b (Bucket Construction)**: Render the **Auxiliary Texture** as `glPoint` primitives of size 1 using a vertex shader [S3, unofficial].
        -   Use OpenGL Depth Test to reject non-boundary voxels (those with invalid $z$) [S3, unofficial].
        -   The vertex shader writes the voxel index (from Alpha) to the **Buckets Texture** at the position indicated by the bucket coordinates (R/G) [S2, unofficial].
        -   This constructs the texture storing the position of the last voxel of each bucket [S3, unofficial].
5.  **Transfer Buckets**: Transfer the small **Buckets Texture** to the CPU to determine bucket distribution [S1, S3, unofficial].
6.  **Render to Vertex Buffer (R2VB)**: Create a Vertex Buffer Object (VBO) containing all depth-sorted voxels using the R2VB technique [S3, unofficial].
    -   Use Pixel Buffer Objects (PBO) to load the **Depth-Sorted Voxels Texture** values into the VBO, keeping data flow inside the GPU [S2, S3, unofficial].
7.  **Rendering (Splatting)**: Process slabs sequentially [S3, unofficial].
    -   For each slab $i$, determine the range of voxels in the VBO using the **Buckets Texture** [S2, unofficial].
    -   Render voxels from buckets $i-r$ to $i+r$, where $r$ is the voxel kernel radius [S1, S3, unofficial].
    -   Use `DrawArrays` with the first voxel's position and the bucket size [S3, unofficial].
    -   Splat voxels using `glPoint` primitives with the Point Sprites extension [S1, S3, unofficial].
    -   Compute correct texture coordinates in a vertex shader to access pre-computed kernel footprints stored in the **Kernel Footprints Texture** [S3, unofficial].
    -   Composite the sheet buffer with the image buffer [S2, unofficial].

### Pseudocode

> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
# Stage 1: Load Voxels
# Upload selected non-empty voxels to a 2D texture in FP32RGBA format
Voxels_Texture = create_texture_from_voxels(voxels, format="FP32RGBA")

# Stage 2: Viewing Transform
# Apply fragment shader to transform coordinates
View_Transformed_Texture = apply_fragment_shader(Voxels_Texture, viewing_matrix)
# Fragment Shader Logic:
#   input: texel <x, y, z, v>
#   output: texel <i, j, b, v>
#   i, j = project_2d(x, y, z, viewing_matrix)
#   b = depth_viewing(x, y, z, viewing_matrix)

# Stage 3: GPGPU Sorting (Bitonic Sort)
# Sort by depth b using Multiple Render Targets (MRT)
Keys_Texture, Values_Texture = bitonic_sort_mrt(View_Transformed_Texture)
# Fragment Shader for Keys: outputs b
# Fragment Shader for Values: outputs index
Depth_Sorted_Texture = apply_fragment_shader_fill(Keys_Texture, Values_Texture)
# Layout: <i, j, b, v> sorted by b

# Stage 4: Bucket Size Computation
# Step 4a: Boundary Detection
Auxiliary_Texture = apply_fragment_shader_boundary(Depth_Sorted_Texture)
# Fragment Shader Logic:
#   input: voxel i, voxel i+1
#   output: texel <bucket_x, bucket_y, z_test, index>
#   if center(i+1) in next_slab:
#       z_test = 0.5 (inside frustum)
#   else:
#       z_test = -1.0 (outside frustum)

# Step 4b: Bucket Construction
Buckets_Texture = apply_vertex_shader_bucket_build(Auxiliary_Texture)
# Vertex Shader Logic:
#   input: texel from Auxiliary_Texture
#   depth_test(z_test) rejects non-boundaries
#   write index to Buckets_Texture[bucket_x, bucket_y]

# Stage 5: Transfer Buckets
Buckets_CPU = read_back_texture(Buckets_Texture)

# Stage 6: R2VB
VBO = create_vbo_from_texture(Depth_Sorted_Texture)

# Stage 7: Rendering
for slab_i in range(num_slabs):
    start_bucket = max(0, slab_i - r)
    end_bucket = min(num_buckets, slab_i + r)
    
    for bucket in range(start_bucket, end_bucket + 1):
        bucket_start_idx = Buckets_Texture[bucket - 1] if bucket > 0 else 0
        bucket_end_idx = Buckets_Texture[bucket]
        count = bucket_end_idx - bucket_start_idx
        
        if count > 0:
            draw_arrays(VBO, first=bucket_start_idx, count=count)
            # Point Sprites Extension:
            # Vertex Shader computes texture coordinates for kernel footprint
            # Fragment Shader composites onto sheet buffer
```

### Edge Cases and Pitfalls
-   **Scattering Inefficiency**: Random writes (scattering) to specified addresses are inefficient on GPUs because fragment shaders cannot change the writing texture position [S2, unofficial]. The method avoids this by using sorting and depth testing [S1, unofficial].
-   **Texture Memory Limit**: If the number of non-empty voxels is large, texture memory may be insufficient (limit 4096x4096) [S3, unofficial].
-   **Bricking Artifacts**: Bricking causes incorrect composition order for overlapping kernels at brick boundaries. Mitigation: Artifacts are not perceivable when the ratio of pixels per voxel is low (kernels do not overlap much) [S3, unofficial].
-   **Vertex Shader Texture Fetches**: Determining bucket boundaries in a vertex shader is expensive because it requires a texture fetch for each voxel to compare the current voxel's bucket with the next voxel's bucket, and vertex shaders do not implement texture fetches efficiently. This is why boundary detection is done in a fragment shader [S2, S3, unofficial].

## Subtopics

### [ISSB Rendering with Point Sprites and Dynamic Footprints](9055-issb-rendering-with-point-sprites-and-dynamic-footprints.md)
This method defines the final rendering stage of the Image-Space Sheet-Buffered (ISSB) splatting pipeline, where depth-sorted voxels are rasterized using `glPoint` primitives and the Point Sprites extension. It distinguishes itself from prior ISSB implementations by computing and storing distinct kernel footprints for each voxel across all intersecting slabs, rather than storing a single footprint modulated by a slab coefficient. This approach provides finer tuning of the splat appearance.

## Operating characteristics
-   **Time Complexity**: The sorting stage uses Bitonic Sort with complexity $O((n \log n) / p)$, where $p$ is the number of stream processor units and $n$ is the number of values to be sorted [S3, unofficial].
-   **Memory Complexity**: Requires 2D textures for each stage. The maximum number of voxels is limited by texture memory (e.g., 16M for 4096x4096 texture) [S3, unofficial].
-   **Measured Performance**: Tested on Pentium Dual Core 3.2 GHz, 3.2 Gb RAM, NVidia GeForce 7900 GTX 512 Mb [S3, unofficial].
    -   Lobster Dataset (324x301x56, 233K voxels): CPU 13.2 FPS, GPU 35.4 FPS [S3, unofficial].
    -   Engine Dataset (256x128, 1.3M voxels): CPU 2.4 FPS, GPU 5.6 FPS [S3, unofficial].
    -   BostonTeapot Dataset (256x178, 4.9M voxels): CPU 0.8 FPS, GPU 1.8 FPS [S3, unofficial].
    -   Aneurism Dataset (256x3, 169K voxels): CPU 18.4 FPS, GPU 43.4 FPS [S3, unofficial].
    -   Bonsai Dataset (256x3, 1.3M voxels): CPU 2.4 FPS, GPU 5.6 FPS [S3, unofficial].
    -   StagBeetle Dataset (832x494, 13.8M voxels): CPU 0.4 FPS, GPU 0.8 FPS [S3, unofficial].
-   **Scaling**: The method accelerates rendering by a factor between 2 and 2.5 compared to a CPU bucket computation implementation [S1, S3, unofficial]. Govindaraju's Bitonic Sort is about twice as fast as the best quick sort CPU implementation on an NVidia GeForce 7800 [S3, unofficial].
-   **Strengths**: Avoids CPU-GPU memory transfer bottlenecks; efficient use of GPU parallelism for sorting and bucket management; supports perspective projection.
-   **Limitations**: Texture memory limits the number of voxels; bricking introduces artifacts at boundaries; sorting is the most expensive stage [S1, S3, unofficial].
-   **When to use**: When high performance is required for large volume datasets and CPU-GPU transfer is a bottleneck.
-   **When not to use**: When texture memory is insufficient and bricking artifacts are unacceptable; when the scene requires dynamic bucket structures that cannot be efficiently sorted.

## Background
-   **Origin**: The method was proposed by Neophitou and Mueller in 2007 [S1, S2, S3, unofficial]. It builds on the Image-Space Sheet-Buffered Splatting technique by Mueller et al. [MSHC99].
-   **History**: Govindaraju et al. [GRHM05] improved Bitonic Sort with cache-efficient memory accesses. Gress and Zachmann [GZ06] designed Adaptive Bitonic Sort (ABisort). The method uses Govindaraju's implementation instead of ABisort because the former's library is fully accessible and easy to adapt, despite ABisort being faster [S3, unofficial].
-   **Usage**: Used in GPU-based volume visualization pipelines for scientific visualization and medical imaging [S3, unofficial].

## Sources
[S1] Image-space sheet-buffered splatting on the GPU, https://openalex.org/W2419486389, fetched 2026-10-27 (unofficial)
[S2] PDF Image-space Sheet-buffered Splatting on The Gpu, https://iadisportal.org/ijcsis/papers/2007110210.pdf, fetched 2026-10-29 (unofficial)
[S3] Image-space Sheet-Buffered Splatting on the GPU, https://upcommons.upc.edu/bitstreams/09476251-5730-4a78-8f3e-55bbd8dc635b/download, fetched 2026-10-29 (unofficial)
