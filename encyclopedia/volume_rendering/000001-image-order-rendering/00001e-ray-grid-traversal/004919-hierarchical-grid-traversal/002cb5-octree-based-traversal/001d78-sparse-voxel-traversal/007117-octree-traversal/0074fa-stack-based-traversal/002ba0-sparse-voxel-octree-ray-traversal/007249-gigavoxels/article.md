# GigaVoxels

Also called: GigaVoxels rendering, GigaVoxels rendering engine, Gobbetti et al.'s approach, Ray-Guided Streaming

## Overview
GigaVoxels is a real-time volume rendering method that uses a Sparse Voxel Octree (SVO) where each node points to a "brick" (a small $M^3$ voxel grid) or indicates constant/empty space [S1]. It solves the problem of rendering datasets larger than GPU memory by using ray-guided streaming and an LRU cache to load only visible data at the required resolution [S1][S2, unofficial]. Unlike [Sparse Voxel Octree Ray Traversal](2451-sparse-voxel-octree-ray-traversal.md), which assumes the entire tree fits in memory, GigaVoxels manages out-of-core data by dynamically updating the GPU cache based on ray traversal feedback [S1][S2, unofficial].

## How it works
**Inputs and Outputs:**
- Input: A sparse voxel dataset (implicit or explicit), camera position, and projection.
- Output: A rendered image with color and opacity.

**Data Structures:**
1.  **Sparse Voxel Octree (SVO):** An $N^3$ tree (typically $N=2$, an octree) [S3, unofficial]. Nodes are stored in a "Node Pool" 3D texture [S2, unofficial].
    -   **Node Texel Layout (64 bits):**
        -   3D Pointer (X, Y, Z) to the next level in the tree ($N^3$ child nodes) [S2, unofficial].
        -   Constant Color or Brick Pointer [S2, unofficial].
        -   Flag indicating whether it is a leaf node [S2, unofficial].
        -   Flag indicating the node type (Constant Color or Brick pointer) [S2, unofficial].
2.  **Brick Pool:** A large shared 3D texture storing "bricks" [S1][S2, unofficial].
    -   **Brick:** A voxel grid of size $M^3$ (typically $M=32$) [S1][S2, unofficial].
    -   Bricks are 3D Mip-Mapped [S2, unofficial].
    -   Non-leaf nodes own bricks to allow mip-mapping [S9, unofficial].
3.  **Cache System:** Implements LRU (Least Recently Used) recycling [S1]. Each brick/node has a timestamp reset upon usage [S1].

**Algorithm Steps:**
1.  **Proxy Rendering:** Render proxy geometry (bounding box or approximate surface) to generate view rays [S2, unofficial].
2.  **Ray Traversal & Request Emission:**
    -   Trace rays into the tree using iterative descent (faster than DDA on GPU due to cache coherence) [S2, unofficial].
    -   Traverse up to the needed Level of Detail (LOD) [S2, unofficial].
    -   If a node's brick is missing from the pool or requires subdivision, emit a request [S5].
    -   Record traversed nodes and requested LODs in result textures (MRTs) [S2, unofficial].
3.  **Shading:**
    -   Sample the 3D texture (brick) at the current ray position [S3, unofficial].
    -   Accumulate color and opacity using front-to-back rendering: $C = \text{Color intensity} + \text{Alpha}$ [S6, unofficial].
    -   Stop marching when opaque (e.g., accumulated opacity $\ge 0.98$) [S4, S9, unofficial].
    -   Use density gradient for pseudo-Phong shading [S2, unofficial].
4.  **Tree Updates (CPU-GPU Loop):**
    -   **GPU First Pass:** Trace ray, shade pixel, keep list of accessed nodes/LODs [S2, unofficial].
    -   **GPU Second Pass:** Compress accessed/needed data [S2, unofficial].
        -   *Spatial Coherence:* Group nodes in 2x2 grids [S2, unofficial].
        -   *Temporal Coherence:* Use a FIFO window (e.g., 48 items) shifted per frame [S2, unofficial].
        -   *Compaction:* Use histogram pyramids to remove redundant selections; fit into one RGBA32 texture (4 nodes/pixel) [S2, unofficial].
    -   **CPU Loop:**
        -   Get list of accessed/needed nodes from GPU [S2, unofficial].
        -   Reset timestamps of accessed nodes [S2, unofficial].
        -   Expand (subdivide) or collapse (fuse) nodes based on visibility and resolution needs [S1][S2, unofficial].
        -   Update GPU memory with needed nodes/bricks using LRU eviction [S1][S2, unofficial].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
# GPU Fragment Shader
def render_pixel(ray_origin, ray_direction):
    accumulated_color = vec4(0.0)
    accumulated_opacity = 0.0
    current_pos = ray_origin
    
    while accumulated_opacity < 0.98:
        # Traverse SVO
        node = traverse_svo(current_pos)
        
        if node is empty:
            break
            
        if node is leaf and node.has_brick:
            # Sample brick
            brick_data = sample_brick(node.brick_ptr, current_pos)
            
            # Shading
            color = brick_data.color
            opacity = brick_data.opacity
            
            # Front-to-back accumulation
            alpha = opacity * (1.0 - accumulated_opacity)
            accumulated_color += color * alpha
            accumulated_opacity += alpha
            
            # Advance ray (step size based on LOD/brick size)
            current_pos += ray_direction * step_size
            
        elif node.requires_subdivision:
            # Emit request for subdivision
            emit_subdivision_request(node)
            break # Stop shading, let CPU/GPU update structure
            
        elif node.brick_missing:
            # Emit request for brick loading
            emit_brick_load_request(node)
            break # Stop shading
            
        else:
            # Constant color node or empty space
            accumulated_color += node.constant_color * (1.0 - accumulated_opacity)
            accumulated_opacity = 1.0
            break
            
    return accumulated_color

# CPU Update Loop
def update_structure():
    while True:
        # 1. Render frame on GPU
        image = gpu_render()
        
        # 2. Get access list from GPU (MRTs)
        accessed_nodes = gpu_get_accessed_nodes()
        
        # 3. Reset timestamps for accessed nodes
        for node in accessed_nodes:
            node.timestamp = current_time
            
        # 4. Expand or collapse nodes
        for node in all_nodes:
            if node.timestamp < threshold:
                collapse_node(node)
            elif node.visibility and node.resolution_needed:
                expand_node(node)
                
        # 5. Update GPU memory (LRU)
        gpu_update_cache(accessed_nodes)
```

**Parameters:**
-   Brick size $M$: Typically $M=32$ [S1].
-   CUDA Compute Capability: SM 2.0 or higher [S4, unofficial].
-   Stop Criterion: e.g., `accumulatedColor.w >= 0.98f` [S4, unofficial].
-   Cone Aperture: Adjustable for quality/performance trade-off [S4, unofficial].

**Edge Cases and Pitfalls:**
-   **Aliasing:** Caused by ray accumulation instead of cone integration. Solved by Mip-mapping bricks, which smooths results and allows larger step sizes [S7, unofficial].
-   **Memory Limits:** Large volumes exceed GPU memory. Solved by spatial subdivision (unsubdividing empty parts) and LOD [S1].
-   **Isotropic Scaling:** If objects are scaled isotropically, the ray direction norm must be handled separately to avoid undersampling (aliasing) or redundant accesses [S11, unofficial].

## Subtopics

### [Distributed Multi-Level Out-Of-Core Volume Rendering](6238-distributed-multi-level-out-of-core-volume-rendering.md)
A distributed technique for rendering volumes larger than a single GPU cluster's memory. It combines a multi-level cache (GPU, CPU RAM, distributed shared memory) with display-aware LOD selection. Unlike GigaVoxels which streams to a single GPU, this method distributes bricks across cluster nodes, relocating them based on view transformation to avoid data replication.

### [GigaVoxels CUDA-OpenGL Interop Methods](24291-gigavoxels-cuda-opengl-interop-methods.md)
Methods for transferring data between CUDA kernels and the OpenGL pipeline to mix voxel rendering with triangle scenes. They address synchronization and format requirements for depth/color buffers to enable correct intersection handling and antialiasing when combining GigaVoxels with rasterized geometry.

### Dense 3D Texture Voxelization
An alternative where the entire scene (including empty space) is encoded into a large mip-mapped 3D texture [S10, unofficial]. The octree is implicit in the mipmap levels, and rays traverse the mip-map chain directly [S10, unofficial]. Quadrilinear interpolation is automatic [S10, unofficial]. However, it is impractical for large scenes due to the memory cost of backing empty space [S10, unofficial].

### Isotropic Resizing with Normalized Ray Direction
A technique for handling isotropic scaling of GigaVoxels objects in OpenGL [S11, unofficial]. It separates the ray direction vector from the scaling magnitude, normalizing the direction before use and using the magnitude for resolution selection [S11, unofficial]. If the ray direction norm is $<1$, redundant accesses occur; if $>1$, undersampling and aliasing result [S11, unofficial].

## Operating characteristics
-   **Time Complexity:** Real-time performance (20-90 fps) on current hardware [S7, unofficial]. Performance depends on LOD and mip-mapping; e.g., 20-40 fps for $8192^3$ voxels with mip-mapping, 60 fps without [S2, unofficial].
-   **Memory Complexity:** Out-of-core; limited by GPU brick pool size [S1]. Smaller pools use less memory but store fewer bricks [S9, unofficial].
-   **Strengths:** Handles billions of voxels; inherent anti-aliasing via mip-mapping; efficient handling of transparency; procedural generation support [S7, S3, unofficial].
-   **Limitations:** Requires GPU cache management; complex CPU-GPU synchronization; not suitable for non-isotropic scaling without modification [S11, unofficial].
-   **When to Use:** Large, detailed voxel datasets (e.g., 3D scans, fractals) where memory exceeds GPU capacity [S7, unofficial].
-   **When Not to Use:** Small datasets that fit in memory (overhead of streaming); scenes requiring non-isotropic scaling without adaptation [S11, unofficial].

## Background
GigaVoxels was introduced by Gobbetti et al. [S1] and further developed by Guehl and Neyret [S3, S4, unofficial]. It builds on [Sparse Voxel Octree Ray Traversal](2451-sparse-voxel-octree-ray-traversal.md) by adding out-of-core management. It differs from view-independent structures by continuously adapting resolution [S7, unofficial]. It is used in real-time exploration of large scenes, scientific visualization, and procedural generation (e.g., Mandelbulbs) [S3, S4, unofficial].

## Sources
[S1] GigaVoxels, https://doi.org/10.1145/1507149.1507152, fetched 2026-10-24
[S2] PDF GigaVoxels Ray-Guided Streaming for Efficient and Detailed Voxel Rendering, https://www.cs.cornell.edu/courses/cs6630/2012sp/slides/Joerimann-Robinson-GigaVoxels.pdf, fetched 2026-10-25 (unofficial)
[S3] GigaVoxels, librairie et kit de développement sur GPU pour l'exploration temps-réel et visuellement réaliste d'immenses scènes détaillées à base de SVO, https://hal.science/hal-00766682v1, fetched 2026-10-26 (unofficial)
[S4] GigaVoxels, Real-time Voxel-based Library to Render Large and Detailed Objects, https://inria.hal.science/hal-00808121v1, fetched 2026-10-26 (unofficial)
[S5] Beyond Triangles : GigaVoxels Effects In Video Games, https://doi.org/10.1145/1597990.1598068, fetched 2026-10-26
[S6] GigaVoxels: Voxels Come Into Play, https://inria.hal.science/inria-00526646v1, fetched 2026-10-26 (unofficial)
[S7] [PDF] Ray-Guided Streaming for Efficient and Detailed Voxel Rendering, https://www-sop.inria.fr/reves/Basilic/2009/CNLE09/CNLE09.pdf, fetched 2026-10-26 (unofficial)
[S8] Level-of-Detail Independent Voxel-Based Surface ..., https://studenttheses.uu.nl/items/a8b8233a-d142-43f1-8f6d-c0b0fe43a767, fetched 2026-10-27 (unofficial)
[S9] PDF Real-time Rendering and Construction of Signed Distance Fields, https://jambuttenshaw.github.io/devportfolio/Dissertation.pdf, fetched 2026-10-28 (unofficial)
[S10] http://realtimevoxels.blogspot.fr/2012/09/introduction-to-gigavoxels-and-sparse.html, http://realtimevoxels.blogspot.fr/2012/09/introduction-to-gigavoxels-and-sparse.html, fetched 2026-10-28 (unofficial)
[S11] Outils de génération pour le moteur de rendu GigaVoxels, https://openalex.org/W2797056053, fetched 2026-10-26 (unofficial)
