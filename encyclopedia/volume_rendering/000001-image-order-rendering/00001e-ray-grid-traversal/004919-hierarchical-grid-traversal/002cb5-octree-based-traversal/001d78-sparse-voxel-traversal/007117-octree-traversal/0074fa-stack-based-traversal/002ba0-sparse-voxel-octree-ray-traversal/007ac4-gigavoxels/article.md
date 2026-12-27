# GigaVoxels

Also called: GigaVoxels rendering, GigaVoxels rendering engine, Gobbetti et al.'s approach, Ray-Guided Streaming

## Overview
GigaVoxels is a GPU-based octree volume rendering system with ray-guided streaming targeting entertainment applications [S1]. It solves the problem of rendering datasets larger than GPU memory by organizing data into an octree where each node points to a brick (a small $M^3$ voxel grid) or indicates constant/empty space, managed by a GPU brick pool with LRU replacement [S2]. Unlike [Sparse Voxel Octree Ray Traversal](2451-sparse-voxel-octree-ray-traversal.md), which assumes the entire tree fits in memory, GigaVoxels manages out-of-core data by dynamically updating the GPU cache based on ray traversal feedback [S2].

## How it works
**Inputs and Outputs:**
- Input: A sparse voxel dataset (implicit or explicit), camera position, and projection [S3, unofficial].
- Output: A rendered image [S3, unofficial].

**Data Structures:**
1.  **Sparse Voxel Octree (SVO):** An $N^3$ tree (typically $N=2$, an octree) [S1]. Nodes are stored in a "Node Pool" 3D texture [S3, unofficial].
    -   **Node Texel Layout (64 bits):**
        -   3D Pointer (X, Y, Z) to the next level in the tree ($N^3$ child nodes) [S3, unofficial].
        -   Constant Color or Brick Pointer [S3, unofficial].
        -   Flag indicating whether it is a leaf node [S3, unofficial].
        -   Flag indicating the node type (Constant Color or Brick pointer) [S3, unofficial].
2.  **Brick Pool:** A large shared 3D texture storing "bricks" [S2].
    -   **Brick:** A voxel grid of size $M^3$ (typically $M=32$) [S2].
    -   Bricks are 3D Mip-Mapped [S3, unofficial].
3.  **Cache System:** Implements LRU (Least Recently Used) recycling [S2]. Each brick/node has a timestamp reset upon usage [S2].

**Algorithm Steps:**
1.  **Proxy Rendering:** Render proxy geometry (bounding box or approximate surface) to generate view rays [S3, unofficial].
2.  **Ray Traversal & Request Emission:**
    -   Trace rays into the tree using iterative descent (faster than DDA on GPU due to cache coherence) [S3, unofficial].
    -   Traverse up to the needed Level of Detail (LOD) [S3, unofficial].
    -   If a visited node is not present at the correct resolution, return a subdivision request [S6].
    -   Record traversed nodes and requested LODs in result textures (MRTs) [S3, unofficial].
3.  **Shading:**
    -   Sample the 3D texture (brick) at the current ray position [S4, unofficial].
    -   Accumulate color and opacity using the front-to-back emission/absorption model: $C = \sum_{i} c_i \alpha_i \prod_{j<i} (1-\alpha_j)$ [S7, unofficial].
    -   Stop marching when opaque (e.g., accumulated opacity $\ge 0.98$) [S5, unofficial].
    -   Use density gradient for pseudo-Phong shading [S3, unofficial].
4.  **Tree Updates (CPU-GPU Loop):**
    -   **GPU First Pass:** Trace ray, shade pixel, keep list of accessed nodes/LODs [S3, unofficial].
    -   **GPU Second Pass:** Compress accessed/needed data [S3, unofficial].
        -   *Spatial Coherence:* Group nodes in 2x2 grids [S3, unofficial].
        -   *Temporal Coherence:* Use a FIFO window (e.g., 48 items) shifted per frame [S3, unofficial].
        -   *Compaction:* Use histogram pyramids to remove redundant selections; fit into one RGBA32 texture (4 nodes/pixel) [S3, unofficial].
    -   **CPU Loop:**
        -   Get list of accessed/needed nodes from GPU [S3, unofficial].
        -   Reset timestamps of accessed nodes [S3, unofficial].
        -   Expand (subdivide) or collapse (fuse) nodes based on visibility and resolution needs [S2].
        -   Update GPU memory with needed nodes/bricks using LRU eviction [S2].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def render_pixel(ray_origin, ray_direction, node_pool, brick_pool, brick_size=32):
    accumulated_color = vec4(0.0, 0.0, 0.0, 0.0)
    transmittance = 1.0
    current_pos = ray_origin
    step = brick_size / 2.0
    
    while transmittance > 0.02:
        node = traverse_svo(current_pos, node_pool)
        
        if node.is_empty:
            break
            
        if node.is_leaf and node.has_brick:
            color_rgba = sample_brick(node.brick_ptr, current_pos, node.lod)
            alpha = color_rgba.w * transmittance
            accumulated_color += color_rgba * alpha
            transmittance *= (1.0 - color_rgba.w)
            current_pos += ray_direction * step
            
        elif node.is_leaf and not node.has_brick:
            if node.lod < 3:
                node.lod += 1
                step *= 2.0
            else:
                emit_brick_load_request(node)
                break
                
        elif node.is_internal:
            child_idx = compute_child_index(current_pos, node.bounds)
            current_pos = node.child_ptr + child_idx * node_stride
            step /= 2.0
            
        else:
            accumulated_color += vec4(node.constant_color * transmittance, 0.0)
            transmittance = 0.0
            break
            
    return accumulated_color

def traverse_svo(pos, node_pool):
    current = node_pool.root
    while not current.is_leaf:
        child_idx = 0
        if pos.x >= current.center.x: child_idx |= 1
        if pos.y >= current.center.y: child_idx |= 2
        if pos.z >= current.center.z: child_idx |= 4
        current = node_pool[current.child_ptr + child_idx]
    return current

def sample_brick(brick_ptr, pos, lod):
    scale = 1.0 / (2 ** lod)
    sample_pos = (pos - brick_ptr.origin) * scale
    return texture3d(brick_ptr, sample_pos)

def compute_child_index(pos, bounds):
    idx = 0
    if pos.x >= bounds.center.x: idx |= 1
    if pos.y >= bounds.center.y: idx |= 2
    if pos.z >= bounds.center.z: idx |= 4
    return idx

# Helper definitions
def vec4(r, g, b, a):
    return [r, g, b, a]

def texture3d(tex, uv):
    return tex.sample(uv)

def emit_brick_load_request(node):
    pass

node_stride = 8
```

**Parameters:**
-   Brick size $M$: Typically $M=32$ [S2].
-   CUDA Compute Capability: SM 2.0 or higher [S5, unofficial].
-   Stop Criterion: e.g., `accumulatedColor.w >= 0.98f` [S5, unofficial].
-   Cone Aperture: Adjustable for quality/performance trade-off [S5, unofficial].

**Edge Cases and Pitfalls:**
-   **Aliasing:** Caused by ray accumulation instead of cone integration. Solved by Mip-mapping bricks, which smooths results and allows larger step sizes [S7, unofficial].
-   **Memory Limits:** Large volumes exceed GPU memory. Solved by spatial subdivision (unsubdividing empty parts) and LOD [S2].
-   **Isotropic Scaling:** If objects are scaled isotropically, the ray direction norm must be handled separately to avoid undersampling (aliasing) or redundant accesses [S12, unofficial].

## Subtopics

### [Distributed Multi-Level Out-Of-Core Volume Rendering](6238-distributed-multi-level-out-of-core-volume-rendering.md)
A distributed technique for rendering volumes larger than a single GPU cluster's memory. It combines a multi-level cache (GPU, CPU RAM, distributed shared memory) with display-aware LOD selection. Unlike GigaVoxels which streams to a single GPU, this method distributes bricks across cluster nodes, relocating them based on view transformation to avoid data replication.

### [GigaVoxels CUDA-OpenGL Interop Methods](24291-gigavoxels-cuda-opengl-interop-methods.md)
Methods for transferring data between CUDA kernels and the OpenGL pipeline to mix voxel rendering with triangle scenes. They address synchronization and format requirements for depth/color buffers to enable correct intersection handling and antialiasing when combining GigaVoxels with rasterized geometry.

### Dense 3D Texture Voxelization
An alternative where the entire scene (including empty space) is encoded into a large mip-mapped 3D texture [S11, unofficial]. The octree is implicit in the mipmap levels, and rays traverse the mip-map chain directly [S11, unofficial]. Quadrilinear interpolation is automatic [S11, unofficial]. However, it is impractical for large scenes due to the memory cost of backing empty space [S11, unofficial].

### Isotropic Resizing with Normalized Ray Direction
A technique for handling isotropic scaling of GigaVoxels objects in OpenGL [S12, unofficial]. It separates the ray direction vector from the scaling magnitude, normalizing the direction before use and using the magnitude for resolution selection [S12, unofficial]. If the ray direction norm is $<1$, redundant accesses occur; if $>1$, undersampling and aliasing result [S12, unofficial].

## Operating characteristics
-   **Time Complexity:** Real-time performance (20-90 fps) on current hardware [S8, unofficial]. Performance depends on LOD and mip-mapping; e.g., 20-40 fps for $8192^3$ voxels with mip-mapping, 60 fps without [S3, unofficial].
-   **Memory Complexity:** Out-of-core; limited by GPU brick pool size [S2]. Smaller pools use less memory but store fewer bricks [S9, unofficial].
-   **Strengths:** Handles billions of voxels; inherent anti-aliasing via mip-mapping; efficient handling of transparency; procedural generation support [S7, unofficial].
-   **Limitations:** Does not support dynamic transfer function changes [S1]. Requires careful cache management to avoid frequent CPU-GPU synchronization stalls [S2].
-   **When to Use:** Large, detailed voxel datasets (e.g., 3D scans, fractals) where memory exceeds GPU capacity [S7, unofficial].
-   **When Not to Use:** Scenes requiring non-isotropic scaling without adaptation, as the method relies on isotropic resizing for correct ray direction normalization [S12, unofficial].

## Background
GigaVoxels was introduced by Crassin et al. [S1] and further developed by Guehl and Neyret [S4, unofficial]. It builds on [Sparse Voxel Octree Ray Traversal](2451-sparse-voxel-octree-ray-traversal.md) by adding out-of-core management. It differs from view-independent structures by continuously adapting resolution [S8, unofficial]. It is used in real-time exploration of large scenes, scientific visualization, and procedural generation (e.g., Mandelbulbs) [S3, unofficial].

## Sources
[S1] State-of-the-Art in GPU-Based Large-Scale Volume Visualization, https://vcg.seas.harvard.edu/publications/20150513-stateof-the-art-in-gpu-based-large-scale-volume-visualization/paper, fetched 2026-10-24
[S2] GigaVoxels, https://doi.org/10.1145/1507149.1507152, fetched 2026-10-24
[S3] PDF GigaVoxels Ray-Guided Streaming for Efficient and Detailed Voxel Rendering, https://www.cs.cornell.edu/courses/cs6630/2012sp/slides/Joerimann-Robinson-GigaVoxels.pdf, fetched 2026-10-25 (unofficial)
[S4] GigaVoxels, librairie et kit de développement sur GPU pour l'exploration temps-réel et visuellement réaliste d'immenses scènes détaillées à base de SVO, https://hal.science/hal-00766682v1, fetched 2026-10-26 (unofficial)
[S5] GigaVoxels, Real-time Voxel-based Library to Render Large and Detailed Objects, https://inria.hal.science/hal-00808121v1, fetched 2026-10-26 (unofficial)
[S6] Beyond Triangles : GigaVoxels Effects In Video Games, https://doi.org/10.1145/1597990.1598068, fetched 2026-10-26
[S7] GigaVoxels: Voxels Come Into Play, https://inria.hal.science/inria-00526646v1, fetched 2026-10-26 (unofficial)
[S8] [PDF] Ray-Guided Streaming for Efficient and Detailed Voxel Rendering, https://www-sop.inria.fr/reves/Basilic/2009/CNLE09/CNLE09.pdf, fetched 2026-10-26 (unofficial)
[S9] Level-of-Detail Independent Voxel-Based Surface ..., https://studenttheses.uu.nl/items/a8b8233a-d142-43f1-8f6d-c0b0fe43a767, fetched 2026-10-27 (unofficial)
[S10] PDF Real-time Rendering and Construction of Signed Distance Fields, https://jambuttenshaw.github.io/devportfolio/Dissertation.pdf, fetched 2026-10-28 (unofficial)
[S11] http://realtimevoxels.blogspot.fr/2012/09/introduction-to-gigavoxels-and-sparse.html, fetched 2026-10-28 (unofficial)
[S12] Outils de génération pour le moteur de rendu GigaVoxels, https://openalex.org/W2797056053, fetched 2026-10-26 (unofficial)
