# Image-Space Sheet-Buffered Splatting Pipeline

Also called: GPU ISBS, GPU-based ISSB Splatting, GPU-based Image-Space Sheet-Buffered Splatting, ISSB Splatting on the GPU, Image-Space Sheet-Buffered Splatting, Image-Space Sheet-Buffered Splatting on the GPU

## Overview
Image-Space Sheet-Buffered Splatting Pipeline (GPU ISBS) is a volume rendering technique that processes voxels in slabs parallel to the image plane, performing bucket construction, depth sorting, and voxel transformation entirely on the GPU to avoid CPU-GPU memory transfer bottlenecks [S1, S2, S3, unofficial]. It differs from CPU-based ISSB implementations by using GPGPU sorting to implicitly define buckets and OpenGL depth testing to manage bucket boundaries, rather than scattering voxels into pre-allocated CPU-side structures [S1, S3, unofficial].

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
    -   Channels: R and G store 2D raster projection coordinates $(i, j)$; the G channel also stores the depth value $b$ in viewing coordinates; Alpha stores the voxel property value $v$ [S3, unofficial].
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
-   **Voxel Kernel Radius ($r$)**: Determines the number of previous and following buckets that affect a single slab in addition to its own bucket [S3, unofficial].
-   **Texture Memory Limit**: The maximum texture size is $4096 \times 4096$, allowing up to 16 million selected voxels [S3, unofficial].
-   **Sorting Algorithm**: Bitonic Sort (specifically Govindaraju et al.'s implementation) is used for depth sorting [S3, unofficial].

### Steps

1.  **Load Voxels**: Load selected non-empty voxels into the **Voxels Texture** on the GPU [S2, unofficial].
2.  **Viewing Transform**: Compute the **View Transformed Voxels Texture** using a fragment shader [S3, unofficial].
    -   For each texel in the Voxels Texture, transform the voxel coordinates $(x, y, z)$ using the viewing matrix [S3, unofficial].
    -   Store the 2D raster projection coordinates $(i, j)$ in R and G [S3, unofficial].
    -   Store the depth value $b$ in viewing coordinates in the G channel [S3, unofficial].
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
def project_2d(x, y, z, viewing_matrix):
    # Standard matrix multiplication to get 2D raster coordinates
    return (x * viewing_matrix[0][0] + y * viewing_matrix[1][0] + z * viewing_matrix[2][0] + viewing_matrix[3][0],
            x * viewing_matrix[0][1] + y * viewing_matrix[1][1] + z * viewing_matrix[2][1] + viewing_matrix[3][1])

def depth_viewing(x, y, z, viewing_matrix):
    # Standard matrix multiplication to get depth in viewing coordinates
    return x * viewing_matrix[0][2] + y * viewing_matrix[1][2] + z * viewing_matrix[2][2] + viewing_matrix[3][2]

def bitonic_sort_mrt(texture):
    # GPU Bitonic Sort using Multiple Render Targets.
    # Returns (keys_texture, values_texture) sorted by depth.
    pass

def main_pipeline(voxels, viewing_matrix, kernel_radius):
    # Stage 1: Load Voxels
    voxels_texture = create_2d_texture(voxels, format="FP32RGBA") # Layout: <x, y, z, v>
    
    # Stage 2: Viewing Transform
    view_transformed_texture = create_2d_texture_like(voxels_texture)
    for texel in voxels_texture:
        i, j = project_2d(texel.x, texel.y, texel.z, viewing_matrix)
        b = depth_viewing(texel.x, texel.y, texel.z, viewing_matrix)
        view_transformed_texture[texel.pos] = (i, j, b, texel.v)
        
    # Stage 3: GPGPU Sorting
    keys_texture, values_texture = bitonic_sort_mrt(view_transformed_texture)
    depth_sorted_texture = create_2d_texture_like(view_transformed_texture)
    for idx, val in enumerate(values_texture):
        depth_sorted_texture[idx] = view_transformed_texture[val]
        depth_sorted_texture[idx].b = keys_texture[idx]
        
    # Stage 4: Bucket Size Computation
    auxiliary_texture = create_2d_texture_like(depth_sorted_texture)
    num_voxels = len(depth_sorted_texture)
    for idx in range(num_voxels - 1):
        curr = depth_sorted_texture[idx]
        next_v = depth_sorted_texture[idx + 1]
        # Voxel i is a boundary if center of next voxel falls inside next slab
        is_boundary = check_slab_boundary(curr, next_v) 
        if is_boundary:
            auxiliary_texture[idx] = (get_bucket_coords(curr), 0.5, idx)
        else:
            auxiliary_texture[idx] = (get_bucket_coords(curr), -1.0, idx)
            
    buckets_texture = create_2d_texture(num_slabs)
    for idx in range(num_voxels):
        aux = auxiliary_texture[idx]
        if aux.z_test > 0.0: # Inside frustum, so it's a boundary
            buckets_texture[aux.bucket_coords] = aux.voxel_idx
            
    # Stage 5: Transfer Buckets
    buckets_cpu = read_back_texture(buckets_texture)
    
    # Stage 6: R2VB
    vbo = create_vbo_from_texture(depth_sorted_texture)
    
    # Stage 7: Rendering
    num_buckets = len(buckets_cpu)
    for slab_i in range(num_buckets):
        start_bucket = max(0, slab_i - kernel_radius)
        end_bucket = min(num_buckets - 1, slab_i + kernel_radius)
        
        for bucket in range(start_bucket, end_bucket + 1):
            bucket_start_idx = buckets_cpu[bucket - 1] + 1 if bucket > 0 else 0
            bucket_end_idx = buckets_cpu[bucket]
            count = bucket_end_idx - bucket_start_idx
            
            if count > 0:
                draw_arrays(vbo, first=bucket_start_idx, count=count)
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
    -   Aneurism Dataset (256x3, 169K voxels): CPU 18.4 FPS, GPU 43.4 FPS [S3, unofficial].
    -   Bonsai Dataset (256x3, 1.3M voxels): CPU 2.4 FPS, GPU 5.6 FPS [S3, unofficial].
    -   StagBeetle Dataset (832x494, 13.8M voxels): CPU 0.4 FPS, GPU 0.8 FPS [S3, unofficial].
-   **Scaling**: The method accelerates rendering by a factor between 2 and 2.5 compared to a CPU bucket computation implementation [S1, S3, unofficial]. Govindaraju's Bitonic Sort is about twice as fast as the best quick sort CPU implementation on an NVidia GeForce 7800 [S3, unofficial].
-   **Strengths**: Avoids CPU-GPU memory transfer bottlenecks; efficient use of GPU parallelism for sorting and bucket management [S1, S3, unofficial].
-   **Limitations**: Texture memory limits the number of voxels; bricking introduces artifacts at boundaries; sorting is the most expensive stage [S1, S3, unofficial].

## Background
-   **Origin**: The method was proposed by Neophitou and Mueller in 2007 [S1, S2, S3, unofficial]. It builds on the Image-Space Sheet-Buffered Splatting technique by Mueller et al. [MSHC99].
-   **History**: Govindaraju et al. [GRHM05] improved Bitonic Sort with cache-efficient memory accesses. Gress and Zachmann [GZ06] designed Adaptive Bitonic Sort (ABisort). The method uses Govindaraju's implementation instead of ABisort because the former's library is fully accessible and easy to adapt, despite ABisort being faster [S3, unofficial].
-   **Usage**: Used in GPU-based volume visualization pipelines for scientific visualization and medical imaging [S3, unofficial].

## Sources
[S1] Image-space sheet-buffered splatting on the GPU, https://openalex.org/W2419486389, fetched 2026-10-27 (unofficial)
[S2] PDF Image-space Sheet-buffered Splatting on The Gpu, https://iadisportal.org/ijcsis/papers/2007110210.pdf, fetched 2026-10-29 (unofficial)
[S3] Image-space Sheet-Buffered Splatting on the GPU, https://upcommons.upc.edu/bitstreams/09476251-5730-4a78-8f3e-55bbd8dc635b/download, fetched 2026-10-29 (unofficial)
