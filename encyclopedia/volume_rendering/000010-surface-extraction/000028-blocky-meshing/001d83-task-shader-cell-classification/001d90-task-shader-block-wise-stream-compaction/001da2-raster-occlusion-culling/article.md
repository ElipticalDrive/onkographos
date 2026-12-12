# Raster Occlusion Culling

Also called: Depth Buffer Occlusion Culling, GPU-driven occlusion culling, Hybrid Raster Occlusion Culling, Lightweight Raster Occlusion Culling, Raster Occlusion Culling for Dense Volume Data

## Overview
Raster Occlusion Culling is a GPU-driven technique to determine the visibility of scene objects (specifically voxel blocks) by replacing expensive individual hardware occlusion queries with a single efficient proxy geometry rasterization pass followed by GPU-driven stream compaction to create a dense list of occupied subvolumes [S1][S3]. It solves the problem of high depth complexity in volume rendering by avoiding the extraction and rendering of geometry for blocks that are fully occluded by foreground matter [S3][S4, unofficial]. Unlike its siblings, it operates on a single level of fixed-size blocks using a custom task and mesh shader pipeline to detect occupancy before creating proxy geometry, making it a hybrid between basic raster occlusion culling and hierarchical approaches [S4, unofficial]. It outperforms methods that process depth textures of previously established occluder representations, such as hierarchical occlusion maps [ZMHH97] and iterative depth warping [LKE18] [S1][S3].

## How it works
**Inputs:**
- Volume data with precomputed min-max values for each block, stored in a 2-channel volume texture (min-max grid) [S4, unofficial].
- Resolution of the min-max grid: $X/U \times Y/V \times Z/W$, where $X, Y, Z$ are volume dimensions and $U, V, W$ are block dimensions [S4, unofficial].
- Isovalue for isosurface extraction [S3].
- Camera view and projection matrices [S4, unofficial].

**Outputs:**
- A dense list of indices for the Potentially Visible Set (PVS) of blocks [S3][S4, unofficial].
- Two PVS sets: $PVS_{curr}$ (used in the next frame for best occluders based on temporal coherence) and $PVS_{curr-prev}$ (blocks visible since the last frame) [S4, unofficial].

**Data Structures:**
1. **Min-Max Texture:** A 2-channel volume texture storing the minimum and maximum scalar values for each block [S4, unofficial].
2. **Visibility Buffer:** A preallocated buffer where fragments write visibility flags based on the implicit ID of each block [S3][S4, unofficial].
3. **Task Shader Interface Block:**
   ```glsl
   struct Task {
       uint32_t baseID;
       uint32_t num_occupied_blocks;
       uint8_t block_occupancy_index[256];
   };
   ```
   This structure is passed from the task shader to the mesh shader [S4, unofficial]. No list offset or length buffers are required because mesh shader workgroups operate on lists of fixed lengths (32 blocks, except possibly the final workgroup) [S3][S4, unofficial].

**Numbered Steps:**

1. **Task Shader: Block-wise Stream Compaction**
   - The task shader analyzes a localized group of 256 blocks [S3][S4, unofficial].
   - For each block, sample the min-max texture at the block's location [S3].
   - Determine occupancy: A block is considered occupied if the isovalue lies between the sampled minimum and maximum values ($min \leq isovalue \leq max$) [S3].
   - Generate a dense list of occupied blocks. The task shader creates mesh shader workgroups that process sets of 32 occupied blocks [S3].
   - The final workgroup may operate on between 1 and 32 blocks [S3].
   - Populate the `block_occupancy_index` array with indices of occupied blocks and set `num_occupied_blocks` [S4, unofficial].

2. **Mesh Shader: Proxy Geometry Creation**
   - Each thread in the mesh shader workgroup computes an offset into the `block_occupancy_index` array based on the thread and workgroup indices, ensuring the index is less than `num_occupied_blocks` [S4, unofficial].
   - Each active thread creates proxy geometry for one occupied block [S3].
   - The proxy geometry is a single quad containing the bounding box of the block when projected into screen space, with the minimal z-coordinate of the block's corners [S3][S4, unofficial].
   - This reduces the number of triangles per block from 6 (3 visible cube faces) to 2, and vertices from 224 to 128 for a workgroup of 32 blocks [S4, unofficial].
   - Write vertex and index buffers for the quad proxies [S4, unofficial].

3. **Rasterization**
   - Rasterize the proxy geometry [S4, unofficial].
   - Use `glDepthFunc(GL_LEQUAL)` to discard fragments hidden by closer fragments [S2, unofficial].
   - Leverage the **Representative Fragment Test** extension [KTB*18], which allows the rasterizer to terminate early-depth testing earlier if at least one fragment shader instance was invoked [S3]. Rasterizing fewer primitives (quads instead of cube faces) increases the likelihood of this early termination [S3][S4, unofficial].
   - For multi-view rendering (per-eye), generate one quad per eye to simplify implementation, avoiding the complexity of rendering more than 3 sides if a block is located between the viewer's eyes on any cardinal axis [S3][S4, unofficial].

4. **Fragment Shader: Visibility Buffer Update**
   - Each fragment that passes the early depth test and representative fragment test writes into a preallocated slot of the visibility buffer, based on the implicit ID of each block [S3][S4, unofficial].

5. **Compute Shader: PVS Compactification**
   - Run a bit compactification kernel for the currently created indices $PVS_{curr}$ [S3][S4, unofficial].
   - Build two PVS sets in a final compute shader pass: $PVS_{curr}$ and $PVS_{curr-prev}$ [S4, unofficial].
   - Use a compute shader instead of mesh shaders for this stage to allow larger block sizes and better utilization of streaming multiprocessors [S4, unofficial].

**Parameters:**
- **Block Analysis Size:** 256 blocks per task shader workgroup [S4, unofficial].
- **Mesh Shader Workgroup Size:** 32 blocks [S4, unofficial].
- **Proxy Geometry:** Single quad per block [S3][S4, unofficial].

**Edge Cases and Pitfalls:**
- **Multi-view Rendering:** When using multi-view rendering, generating one quad per eye is straightforward. Using three cube faces would require accounting for rendering more than 3 sides if the block is located between the viewer's eyes on any cardinal axis [S3][S4, unofficial].
- **Conservatism:** The method is conservative, not probabilistic, ensuring no occupied blocks are incorrectly culled [S4, unofficial].
- **Precision:** The min-max texture lookup must be precise enough to determine if the isovalue lies within the block's range [S3].

**Pseudocode:**

> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import math

def task_shader(group_id):
    # Analyze 256 blocks per workgroup [S3][S4, unofficial]
    occupied_indices = []
    for i in range(256):
        block_id = group_id * 256 + i
        min_val, max_val = sample_min_max_texture(block_id)  # [G] Standard texture fetch
        if min_val <= isovalue <= max_val:  # Occupancy test [S3]
            occupied_indices.append(block_id)
    
    num_occupied = len(occupied_indices)
    block_occupancy_index = [0] * 256
    for i, idx in enumerate(occupied_indices):
        block_occupancy_index[i] = idx
    
    # Emit mesh shader workgroups for sets of 32 blocks [S3]
    num_workgroups = math.ceil(num_occupied / 32)
    for wg in range(num_workgroups):
        emit_mesh_shader_workgroup(
            baseID=0,  # [G] Driver-specific launch parameter
            num_occupied_blocks=num_occupied,
            block_occupancy_index=block_occupancy_index
        )

def mesh_shader(group_id):
    # Each thread handles one occupied block [S4, unofficial]
    thread_id = get_thread_id()  # [G] Standard shader intrinsic
    if thread_id < num_occupied_blocks:
        block_idx = block_occupancy_index[thread_id]
        vertices = create_quad_proxy(block_idx)  # [G] Project bounding box to screen space, use minimal z
        emit_vertices(vertices)  # [G] Standard mesh shader output

def fragment_shader():
    # Early depth and representative fragment test [S3][S4, unofficial]
    if passes_early_depth_test() and passes_representative_fragment_test():
        block_id = get_block_id_from_primitive()  # [G] Derived from primitive ID
        visibility_buffer[block_id] = 1  # [S3][S4, unofficial]

def compute_shader():
    # Bit compactification kernel [S3][S4, unofficial]
    pvs_curr = compactify_visibility_buffer()  # [G] Standard bit-packing kernel
    # Build two PVS sets in one pass [S4, unofficial]
    pvs_curr_prev = get_blocks_visible_since_last_frame(pvs_curr)  # [G] Temporal coherence diff
    return pvs_curr, pvs_curr_prev
```

## Subtopics

### [Occlusion Culling Granularity](1671-occlusion-culling-granularity.md)
Occlusion Culling Granularity configures the spatial resolution of occlusion tests to match the leaf-level of a reference ray-marching octree (8×8×8 cells) for fair performance comparison. It also governs the sampling grid resolution used to interpret the occlusion buffer, which directly influences aliasing artifacts and shading quality.

### [Volumetric Occlusion Culling via Occlusion Queries](4594-volumetric-occlusion-culling-via-occlusion-queries.md)
This method determines the visibility of voxel blocks by rasterizing each block's bounding box and checking for fragment depth test passes against a depth buffer modified by a ray marching pass. A block is considered visible if at least one fragment passes the depth test, indicating that at least one voxel is not fully occluded by foreground matter.

### [Hierarchical Raster Occlusion Culling](6061-hierarchical-raster-occlusion-culling.md)
Hierarchical Raster Occlusion Culling is a fully GPU-driven technique that reduces rasterization overhead by performing rasterization on a coarser level for group nodes, and refining visibility results through ray traversal down to the leaf level. It builds on [Raster Occlusion Culling](1562-raster-occlusion-culling.md) by applying spatial coherence exploitation through hierarchical grouping of objects.

### [Cluster Visibility Buffer Culling](9221-cluster-visibility-buffer-culling.md)
Cluster Visibility Buffer Culling is a technique to prune non-visible voxel clusters by storing visibility bits per cluster, avoiding full cell rasterization for occluded or back-facing groups. It differs from hierarchical Z-buffer approaches by using a visibility buffer texture updated via compute shaders and splatting, eliminating the need for pre-computed cluster bounds or normal cones.

### Hierarchical Visibility Mask
A visibility culling technique where triangles are marked as visible and forwarded to graphics hardware rather than being rendered by the CPU, allowing the GPU to determine actual visibility and handle occlusion [S5, book]. It projects the polygon onto the top meta-tile of a hierarchical structure and recursively checks only those subtiles in which the polygon might be visible, leading to a logarithmic search time [S5, book]. If a meta-cell size is approximately the size of a single pixel, it stops recursion and forwards a single point with an associated normal to the graphics hardware [S5, book]. The normal is estimated by calculating the gradient of the field [S5, book]. This differs from Greene's implementation by not rendering the visible portion on the CPU; instead, it relies on the graphics accelerator to determine visible pieces and render them correctly [S5, book].

## Operating characteristics
- **Time Complexity:** The method is conservative, not probabilistic, ensuring no occupied blocks are incorrectly culled [S4, unofficial]. The task shader analyzes 256 blocks per workgroup, and the mesh shader creates proxy geometry for occupied blocks [S4, unofficial]. The rasterization of proxy geometry is efficient due to the use of quads and the representative fragment test [S3][S4, unofficial].
- **Memory Complexity:** Requires storage for the min-max texture (2-channel volume texture) [S4, unofficial]. The task shader interface block is small (struct with uint32_t and uint8_t array) [S4, unofficial].
- **Measured Performance:** Outperforms methods that process the depth texture of a previously established occluder representation, such as hierarchical occlusion maps [ZMHH97] and iterative depth warping [LKE18] [S1][S3]. It is effective for scenes with high depth complexity where the fragment shader is heavy [S2, unofficial].
- **Scaling:** Processes blocks in fixed-size groups (256 per task shader workgroup, 32 per mesh shader workgroup) [S3][S4, unofficial]. Not scalable for high polygon counts in general scenes, but effective for volume rendering where the fragment shader cost dominates [S2, unofficial].
- **Strengths:** Low draw times for volumes with high depth complexity; reduces the number of task shader workgroups launched; conservative visibility determination; efficient use of GPU hardware via task and mesh shaders [S3][S4, unofficial].
- **Limitations:** Requires precomputed min-max values for each block; conservative culling may still process some occluded blocks if the min-max test is not tight; multi-view rendering requires careful handling of proxy geometry [S3][S4, unofficial].
- **When to use:** When rendering dense volume data with high depth complexity and heavy fragment shaders, and when conservative visibility determination is required [S3][S4, unofficial].
- **When not to use:** When probabilistic culling is acceptable and a simpler pipeline is preferred; when the volume data does not have precomputed min-max values [S4, unofficial].

## Background
Raster Occlusion Culling was introduced by Kubisch and Tavenrath [KT14] as the state-of-the-art approach for general scenes [S1][S3]. It replaced the historically involved use of occlusion query objects [CCG*07], which required careful exploitation of spatial and temporal coherence as shown by Bittner et al. [BWPP04] and Mattausch et al. [MBW08] [S1][S3]. Follow-up works include Lee and Lee's [LL20] iterative version on hierarchy levels and Lee et al.'s [LJSL21] fully GPU-driven hierarchical algorithm refining visibility via ray traversal [S1][S3]. The method described here is a lightweight variant that uses a custom task and mesh shader pipeline to efficiently detect occupied blocks before creating proxy geometry [S4, unofficial]. It is a hybrid between basic raster occlusion culling [KT14] and hierarchical raster occlusion culling [LL20] [S4, unofficial].

## Sources
[S1] Efficient Direct Isosurface Rasterization of Scalar Volumes, https://doi.org/10.1111/cgf.14670, fetched 2026-10-27
[S2] Voxel Cone Tracing - GitHub, https://raw.githubusercontent.com/righier/gidemo/master/report.pdf, fetched 2026-10-27 (unofficial)
[S3] Efficient Direct Isosurface Rasterization of Scalar Volumes, https://www.uni-weimar.de/en/media/chairs/computer-science-department/vr/research/real-time-rendering/efficient-direct-isosurface-rasterization-of-scalar-volumes/, fetched 2026-11-01
[S4] Efficient Direct Isosurface Rasterization of Scalar Volumes - EG, https://diglib.eg.org/items/8a65e0f0-c048-4fce-9d0b-5acf07452485, fetched 2026-10-30 (unofficial)
[S5] Fast Isosurface Extraction Methods for Large Image Data sets, https://publications.sci.utah.edu/publications/livnat08/Large-scale-isosurface08.pdf, fetched 2026-10-28 (book)
