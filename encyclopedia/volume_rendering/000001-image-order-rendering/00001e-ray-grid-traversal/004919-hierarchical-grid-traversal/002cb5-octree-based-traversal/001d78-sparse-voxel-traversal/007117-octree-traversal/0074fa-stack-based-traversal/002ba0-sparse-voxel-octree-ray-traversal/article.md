# Sparse Voxel Octree Ray Traversal

Also called: GPU Voxel Renderer, OctreeSimple Shader, SVO Ray Tracing, SVO Traversal, Sparse Voxel Octree (SVO) Traversal, Sparse Voxel Octree Tracing

## Overview
Sparse Voxel Octree (SVO) Ray Traversal is a GPU-based ray casting technique that renders volumetric data stored in a sparse voxel octree by traversing the tree structure along ray paths to find occupied cells and their bounding boxes [S2, unofficial][S3, unofficial]. It solves the problem of efficiently rendering large, sparse 3D models without the memory overhead of dense voxel grids or the topology complexity of polygon meshes [S3, unofficial][S9]. Unlike sibling methods such as [Hierarchical Traversal](896-hierarchical-traversal.md) which may use fixed-resolution caches, SVO traversal explicitly navigates the hierarchical node structure, skipping empty space to achieve real-time performance on modern GPUs [S1, unofficial][S3, unofficial][S10, unofficial].

## How it works
**Inputs and Outputs:**
* **Input:** A Sparse Voxel Octree stored in a linear buffer (SSBO/Texture3D), camera parameters (position, rotation, FOV, viewport size), and a ray origin/direction per pixel [S3, unofficial][S5, unofficial][S6, unofficial][S10, unofficial].
* **Output:** Color, depth, and optionally normal/position for the first occupied leaf node (voxel) hit by the ray [S3, unofficial][S5, unofficial][S6, unofficial].

**Data Structures:**
The SVO is typically stored in a flat array of 32-bit unsigned integers [S3, unofficial][S6, unofficial][S8, unofficial][S10, unofficial]. Two common layouts exist:
1. **Pointer/Leaf Layout:** Each node is represented by two consecutive entries in the buffer. `data[block_i]` is the child pointer (index of the first child node). `data[block_i + 1]` contains metadata: the upper bits (>> 8) store the leaf pointer (or color data if it is a leaf), and the lower 8 bits (& 0xFF) store validity flags for the 8 children [S3, unofficial][S6, unofficial].
2. **Flag/Color Layout:** A struct `SVONode` where `node[0]` contains flags and child index (bit 31: empty, bit 30: leaf, bits 0-29: child index) and `node[1]` contains the color [S8, unofficial].
3. **Texture Layout:** Nodes stored in a `Texture3D` where `w < 0.9` indicates an internal node and `w > 0.9` indicates a leaf [S2, unofficial].

**Traversal Algorithm:**
The traversal is iterative to avoid recursion limits in shaders [S4, unofficial]. It maintains a stack of visited nodes to handle backtracking when the ray exits a subtree [S3, unofficial][S6, unofficial][S10, unofficial].

1. **Ray Initialization:**
   * Compute ray direction from screen coordinates (`gl_FragCoord`), FOV, and camera rotation [S3, unofficial][S6, unofficial][S10, unofficial].
   * Clamp zero components of the ray direction to a small epsilon (e.g., `1e-4`) to prevent division by zero [S8, unofficial][S10, unofficial].
   * If the camera is outside the root bounding box, compute the intersection with the root box and advance the ray origin to the entry point [S3, unofficial][S6, unofficial].

2. **Root Intersection:**
   * Compute the entry (`t_min`) and exit (`t_max`) distances of the ray with the root bounding box using the slab method [S1, unofficial][S10, unofficial].
   * If `t_min > t_max` or `t_max < 0`, the ray misses the root bounding box; return background color [S1, unofficial][S10, unofficial].

3. **Traversal Loop:**
   * Initialize stack with the root node. Set `boxSize` to the root size (e.g., 2.0) and `corner` to the root corner (-1.0) [S3, unofficial][S6, unofficial]. Other implementations use different initial scales [S8, unofficial][S10, unofficial].
   * Determine the initial octant (child index 0-7) containing the ray origin using `whichOctant` or coordinate comparisons [S3, unofficial][S6, unofficial][S10, unofficial].
   * Loop while stack is not empty:
     * **Check Leaf:** If the current node is a leaf (indicated by flag or data value), sample the color/attribute and terminate [S3, unofficial][S6, unofficial][S10, unofficial].
     * **Check Validity:** If the current octant is invalid (empty space), skip it [S3, unofficial][S6, unofficial].
       * Calculate the intersection distance to the boundary of the current child box [S3, unofficial][S6, unofficial].
       * Advance the ray origin to this boundary [S3, unofficial][S6, unofficial].
       * Pop the stack until a valid ancestor is found that has a sibling in the direction of the ray's exit face [S3, unofficial][S6, unofficial].
       * If stack is empty, the ray has exited the octree; terminate [S6, unofficial].
     * **Descend:** If the current octant is valid and not a leaf:
       * Push the current state (node address, mask, t-values) to the stack [S8, unofficial][S10, unofficial].
       * Update `boxSize` to half its current value [S3, unofficial][S6, unofficial].
       * Update `corner` to the child's corner based on the octant offset [S3, unofficial][S6, unofficial].
       * Determine the new octant for the child node [S3, unofficial][S6, unofficial].
       * Fetch the child node data [S8, unofficial][S10, unofficial].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def trace_ray(ray_origin, ray_direction, svo_data, model_size, viewport_size, cam_rot, fov, x_section):
    EPSILON = 1e-4
    MAX_DEPTH = 32
    
    # 1. Ray Initialization
    inv_dir = 1.0 / ray_direction
    inv_dir = vec3(
        EPSILON if abs(ray_direction.x) < EPSILON else inv_dir.x,
        EPSILON if abs(ray_direction.y) < EPSILON else inv_dir.y,
        EPSILON if abs(ray_direction.z) < EPSILON else inv_dir.z
    )
    
    mask = 0
    if inv_dir.x >= 0: mask ^= 4
    if inv_dir.y >= 0: mask ^= 2
    if inv_dir.z >= 0: mask ^= 1
    mask_vec = oct_vec(mask)
    mirror = vec3(1.0) - mask_vec * 2.0
    
    # 2. Root Intersection & Camera Position
    root_corner = vec3(-1.0)
    root_size = 2.0
    cut_size = root_size * x_section
    
    pos = ray_origin
    if any_less_than(pos, root_corner) or any_greater_than(pos, root_corner + vec3(cut_size)):
        low_corner = root_corner + cut_size * (vec3(1.0) - mask_vec)
        high_corner = root_corner + cut_size * mask_vec
        t_min = (low_corner - pos) * inv_dir
        t_max = (high_corner - pos) * inv_dir
        if any_greater_than(t_min, t_max.zxy) or any_greater_than(t_min, t_max.yzx):
            return vec4(0.0)
        t = max(max(t_min.x, t_min.y), t_min.z)
        if t < 0.0:
            return vec4(0.0)
        pos = pos + ray_direction * t

    # 3. Stack Initialization
    size = 1
    box_size = root_size
    corner = [vec3(0.0)] * MAX_DEPTH
    octant = [0] * MAX_DEPTH
    child = [0] * MAX_DEPTH
    leaf = [0] * MAX_DEPTH
    valid = [0] * MAX_DEPTH
    
    voxel(model_size - 2, child[0], leaf[0], valid[0], svo_data)
    corner[0] = root_corner
    octant[0] = which_octant(pos, vec3(-1.0), box_size)
    
    # 4. Traversal Loop
    while True:
        oct = octant[size - 1]
        
        if (leaf[size - 1] >> oct) & 1:
            color = leaf_color(address_of(child[size - 1], leaf[size - 1], valid[size - 1], oct), svo_data)
            return vec4(color, 1.0)
            
        if (valid[size - 1] >> oct) & 1:
            addr = address_of(child[size - 1], leaf[size - 1], valid[size - 1], oct)
            voxel(addr, child[size], leaf[size], valid[size], svo_data)
            box_size *= 0.5
            corner[size] = corner[size - 1] + box_size * oct_vec(oct)
            octant[size] = which_octant(pos, corner[size], box_size)
            size += 1
        else:
            child_size = box_size * 0.5
            child_corner = corner[size - 1] + child_size * oct_vec(oct)
            adjusted_corner = child_corner - mask_vec * child_size * mirror
            t_vals = (adjusted_corner - pos) * inv_dir
            
            amount = 99999999999.0
            hit_face = 0
            if t_vals.x > 0.0:
                amount = t_vals.x
                hit_face = 4
            if t_vals.y > 0.0 and t_vals.y < amount:
                amount = t_vals.y
                hit_face = 2
            if t_vals.z > 0.0 and t_vals.z < amount:
                amount = t_vals.z
                hit_face = 1
                
            pos = pos + ray_direction * amount
            
            while (hit_face & ~(octant[size - 1] ^ mask)) and size > 0:
                size -= 1
                box_size *= 2.0
                
            if size == 0:
                return vec4(0.0)
                
            octant[size - 1] ^= hit_face

def which_octant(pos, corner, size):
    oct = 0
    half = size / 2.0
    if pos.x > corner.x + half: oct ^= 4
    if pos.y > corner.y + half: oct ^= 2
    if pos.z > corner.z + half: oct ^= 1
    return oct

def oct_vec(oct):
    v = vec3(0.0)
    if oct & 4: v.x = 1.0
    if oct & 2: v.y = 1.0
    if oct & 1: v.z = 1.0
    return v

def address_of(child, leaf, valid, oct):
    mask = ~(~0 << oct)
    return child + bit_count(mask & valid) * 2 - bit_count(mask & leaf)

def voxel(block_i, out_child, out_leaf, out_valid, svo_data):
    out_child = svo_data[block_i]
    out_leaf = svo_data[block_i + 1] >> 8
    out_valid = svo_data[block_i + 1] & 0xFF

def leaf_color(block_i, svo_data):
    rgba = svo_data[block_i]
    return vec3(
        (rgba & 0xFF) / 256.0,
        ((rgba >> 8) & 0xFF) / 256.0,
        ((rgba >> 16) & 0xFF) / 256.0
    )
```

## Subtopics

### [Sparse Voxel DAG Construction with Subtree Caching](1289-sparse-voxel-dag-construction-with-subtree-caching.md)
Sparse Voxel DAG Construction with Subtree Caching is a method for compressing a 3D voxel grid into a Directed Acyclic Graph (DAG) by detecting and merging identical subtrees, thereby reducing storage overhead while maintaining real-time decoding capability[unofficial]. It builds on [Sparse Voxel Octree Ray Traversal](2451-sparse-voxel-octree-ray-traversal.md) by replacing the explicit octree structure with a shared graph structure where identical spatial configurations are represented by a single node instance[unofficial]. This approach significantly reduces memory usage compared to standard Sparse Voxel Octrees (SVOs) by eliminating redundant node allocations for repeated geometric patterns[unofficial].

### [GigaVoxels](3057-gigavoxels.md)
GigaVoxels is a real-time volume rendering method that uses a Sparse Voxel Octree (SVO) where each node points to a "brick" (a small $M^3$ voxel grid) or indicates constant/empty space. It solves the problem of rendering datasets larger than GPU memory by using ray-guided streaming and an LRU cache to load only visible data at the required resolution. Unlike [Sparse Voxel Octree Ray Traversal](2451-sparse-voxel-octree-ray-traversal.md), which assumes the entire tree fits in memory, GigaVoxels manages out-of-core data by dynamically updating the GPU cache based on ray traversal feedback.

### [SVO Node Location](3249-svo-node-location.md)
SVO Node Location traverses a Sparse Voxel Octree to find the specific octree node (internal or leaf) that contains a given ray position within the volume bounds. It solves the problem of mapping a continuous 3D ray coordinate to a discrete sparse tree index, enabling subsequent shading or data retrieval. It differs from [Octree Node Lookup by Voxel](5120-octree-node-lookup-by-voxel.md) by operating on continuous ray positions and bounding box intersections rather than discrete integer voxel coordinates, and from [Sparse Voxel Octree Ray Traversal](2451-sparse-voxel-octree-ray-traversal.md) by focusing solely on the node identification step rather than the full traversal loop or stack management for empty space skipping.

### [Sparse Voxel Octree Ray Traversal (State Machine)](3299-sparse-voxel-octree-ray-traversal-state-machine.md)
A deterministic software ray traversal algorithm for Sparse Voxel Octrees (SVO) implemented as a finite state machine using fixed-point arithmetic, originally designed to emulate an FPGA hardware raycaster. It differs from recursive or stack-based traversals by using explicit goto-based control flow and a circular buffer stack to manage backtracking, ensuring predictable execution paths suitable for hardware synthesis or deterministic software rendering.

### [Animated Sparse Voxel Octrees (ASVO)](3326-animated-sparse-voxel-octrees-asvo.md)
ASVO is a GPU-based raycasting method for rendering animated sparse voxel octrees (SVOs) using X-Toon shading. It solves the problem of efficiently rendering voxel-based characters and models that undergo rigid transformations or skinning by animating rigid octree parts via a keyframed skeleton and placing them in a per-frame top-level bounding volume hierarchy (BVH). Unlike static SVO renderers, ASVO dynamically updates the spatial acceleration structure every frame to account for bone-driven deformation, allowing for real-time animation of complex voxel models.

### [Sparse Voxel Octree Ray Tracing](3451-sparse-voxel-octree-ray-tracing.md)
Sparse Voxel Octree (SVO) Ray Tracing casts rays from the camera into a world represented as a Sparse Voxel Octree to find the first occupied voxel or leaf node[unofficial]. It solves the problem of efficiently rendering large, sparse volumetric datasets without the memory overhead of dense voxel grids[unofficial]. It differs from [GigaVoxels](3057-gigavoxels.md) by not relying on a fixed-resolution texture-based cache, and from [Sparse Voxel Octree Ray Traversal (State Machine)](3299-sparse-voxel-octree-ray-traversal-state-machine.md) by explicitly managing a stack to control visitation order based on eye position, operating directly on the octree structure without an intermediate bounding volume hierarchy in its pure form.

### [Hierarchical Voxel Traversal with Portal Teleportation](6596-hierarchical-voxel-traversal-with-portal-teleportation.md)
A ray traversal algorithm that navigates a hierarchical voxel structure (octree) to find surface intersections, supporting teleportation through portals defined in the voxel data. It extends standard sparse voxel traversal by integrating portal logic directly into the step loop, allowing rays to jump between disconnected spatial regions. Unlike standard traversal which terminates at the first hit or empty space, this method maintains a transformation matrix to track the ray's orientation relative to the portal pair, enabling seamless visual continuity across non-adjacent volumes.

### [Ray Casting with Octrees](11389-ray-casting-with-octrees.md)
Ray Casting with Octrees is a volume rendering technique that casts rays through an octree data structure to sample a 3D dataset, reconstructing data values along the ray for shader application. It solves the problem of high memory costs and computing time associated with projecting Adaptive Mesh Refinement (AMR) or sparse voxel data onto a dense Cartesian grid. Unlike standard mip projection which can be used for simple maximum density projections, this method explicitly traverses the octree structure, allowing for more complex shaders and AMR data handling. It builds on [Sparse Voxel Octree Ray Traversal](2451-sparse-voxel-octree-ray-traversal.md) by performing ray casting directly on the octree structure without projecting to a Cartesian grid, avoiding high memory costs and computing time.

### Naive SVO Traversal
A basic ray traversal algorithm for sparse voxel octrees using simple iteration [S11, unofficial]. Implemented using exactly two simple loops and two conditions [S11, unofficial]. On a TNG300 dataset, it achieves 13.26 Mray/s (6.04 fps); on Snake (cd 70), 143.97 Mray/s (55.46 fps); on Snake (sd 40), 2.33 Mray/s (1.06 fps); and on TNG100 (sd 40), 11.07 Mray/s (4.87 fps) [S11, unofficial]. It performs consistently just slightly better than ESVO despite being theoretically less efficient, as GPU architecture favors its simple loop/condition structure over branch-heavy logic [S11, unofficial].

## Operating characteristics
**Time and Memory Complexity:**
* **Time:** $O(\log N)$ in the best case for sparse data, where $N$ is the number of voxels, as the traversal depth is logarithmic with respect to the resolution [S2, unofficial][S9]. In the worst case (dense scene), it approaches $O(D)$ where $D$ is the maximum depth [S2, unofficial][S9].
* **Memory:** The SVO structure is significantly more compact than a dense grid. The memory usage depends on the branching factor and the sparsity of the data [S9]. DAG variants reduce this further by sharing subtrees [S9].

**Measured Performance:**
* The method is designed for real-time GPU rendering [S3, unofficial][S8, unofficial]. For example, the mxbrt/svo implementation renders the Stanford Dragon (512^3) and 512 tori (128^3 each, >1 billion voxels) at 20 FPS at 720p on an AMD 5700 [S8, unofficial].
* Naive traversal variants show performance variations based on dataset density, ranging from 2.33 Mray/s to 143.97 Mray/s depending on the scene complexity [S11, unofficial].

**Strengths and Limitations:**
* **Strengths:** Efficient handling of large, sparse datasets; implicit Level-of-Detail (LOD) based on traversal depth; no need for polygon mesh topology [S3, unofficial][S4, unofficial][S8, unofficial].
* **Limitations:** Memory constraints at very high resolutions can still be an issue for dense scenes [S9]. Dynamic updates to the voxel data can be inefficient, potentially requiring full regeneration [S4, unofficial]. Precision issues at boundaries require epsilon handling [S1, unofficial][S8, unofficial][S10, unofficial].

**When to Use:**
* Use for rendering large, sparse volumetric datasets (e.g., medical imaging, geological data, voxel art) where memory efficiency and real-time performance are critical [S3, unofficial][S8, unofficial].

## Background
Sparse Voxel Octree Ray Traversal originated from the need to render complex 3D models as volumetric data without the overhead of polygon meshes [S3, unofficial]. It builds on earlier work in octree textures and GPU raycasting, such as the techniques described in GPU Gems Chapter 37 [S2, unofficial]. The method has been implemented in various forms, including Unity shaders [S5, unofficial], Vulkan renderers [S7, unofficial], and LWJGL tutorials [S2, unofficial]. It is often compared to or extended by DAG-based methods to further reduce memory usage [S9].

## Sources
[S1] Onlinerocker/SVO, https://github.com/Onlinerocker/SVO, fetched 2026-10-24 (unofficial)
[S2] RvanderLaan/lwjgl-voxel-raycasting, https://github.com/RvanderLaan/lwjgl-voxel-raycasting, fetched 2026-10-24 (unofficial)
[S3] UNIVERSIDADE FEDERAL DE SANTA CATARINA, https://repositorio.ufsc.br/bitstream/handle/123456789/202673/TCC.pdf?sequence=1&isAllowed=y, fetched 2026-10-24 (unofficial)
[S4] Raycasting-basiertes Voxelrendering, https://serwiss.bib.hs-hannover.de/frontdoor/index/index/docId/2250, fetched 2026-10-25 (unofficial)
[S5] xandergos/unity-sparse-voxel-octrees, https://github.com/xandergos/unity-sparse-voxel-octrees, fetched 2026-10-26 (unofficial)
[S6] gabrielmuller/zazen, https://github.com/gabrielmuller/zazen, fetched 2026-10-26 (unofficial)
[S7] krre/origin, https://github.com/krre/origin, fetched 2026-10-26 (unofficial)
[S8] mxbrt/svo, https://github.com/mxbrt/svo, fetched 2026-10-26 (unofficial)
[S9] (PDF) High resolution sparse voxel DAGs - ResearchGate, https://www.researchgate.net/publication/262367808_High_resolution_sparse_voxel_DAGs, fetched 2026-10-27
[S10] loryruta/voxelizer, https://github.com/loryruta/voxelizer, fetched 2026-10-27 (unofficial)
[S11] Volumetric Ray Tracing with Vulkan, https://theses.liacs.nl/pdf/2018-2019-VoetterRF.pdf, fetched 2026-10-25 (unofficial)
