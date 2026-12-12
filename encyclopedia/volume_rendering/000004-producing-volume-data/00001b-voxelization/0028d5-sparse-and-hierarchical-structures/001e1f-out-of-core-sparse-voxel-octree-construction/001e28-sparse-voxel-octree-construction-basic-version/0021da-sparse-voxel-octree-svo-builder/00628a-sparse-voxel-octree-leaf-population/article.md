# Sparse Voxel Octree Leaf Population

Also called: Leaf Population, Octree Initialization, Variance-based Subdivision, Voxel Fragment to Octree Leaf Writing, WriteLeafs

## Overview
Sparse Voxel Octree Leaf Population populates the leaf nodes of a sparse voxel octree with voxel attributes from a flat fragment list or initializes an octree structure based on data variance [S1][S2, unofficial]. It differs from its siblings by focusing on writing leaf data into pre-allocated brick pools or computing variance-driven subdivision thresholds rather than allocating internal nodes or generating tree topology [S1][S2, unofficial].

## How it works
The method operates in two distinct paradigms depending on the source data: variance-based subdivision for scientific or density fields [S1] and direct fragment mapping for rasterized voxel data [S2, unofficial].

### Inputs and Outputs
**Inputs (Variance-based [S1]):**
*   $D_{gt}$: Ground truth volumetric data (downsampled for efficiency) [S1].
*   $V_{tot}$: Total variance threshold for subdivision [S1].
*   $s$: Custom size threshold for minimum leaf dimension [S1].
*   $\alpha_i$: Weights for physical variables [S1].

**Inputs (Fragment-based [S2, unofficial]):**
*   `voxelFragList_position`: `uimageBuffer` (r32ui), storing packed 30-bit positions (10 bits per axis) [S2, unofficial].
*   `voxelFragTex_color`: `uimage3D` (r32ui), storing packed color values per voxel [S2, unofficial].
*   `voxelFragTex_normal`: `uimage3D` (r32ui), storing packed normal values per voxel [S2, unofficial].
*   `nodePool_color`: `uimageBuffer` (r32ui), storing brick pool indices per octree node [S2, unofficial].
*   `voxelGridResolution`: Resolution of the voxel grid [S2, unofficial].
*   `numLevels`: Number of levels in the octree [S2, unofficial].

**Outputs (Fragment-based [S2, unofficial]):**
*   `brickPool_color`: `image3D` (rgba8), stores color per brick corner [S2, unofficial].
*   `brickPool_normal`: `image3D` (rgba8), stores normal per brick corner [S2, unofficial].
*   `brickPool_irradiance`: `image3D` (rgba8), stores irradiance per brick corner [S2, unofficial].

### Data Structures
The fragment-based approach uses a "brick" model where each leaf node corresponds to a $2 \times 2 \times 2$ block of corners in a texture pool [S2, unofficial].
*   **Packed Position**: 30 bits total, 10 bits per axis ($x, y, z$) [S2, unofficial].
*   **Packed Color/Normal**: 32-bit unsigned integer, converted to `rgba8` (8 bits per channel) during storage [S2, unofficial].
*   **Brick Coordinates**: 10-bit per axis integer indices into the brick pools [S2, unofficial].

### Steps: Variance-Based Subdivision [S1]
This variant initializes an octree to guide importance sampling [S1].

1.  **Initialize Root**: Start with a root node representing the entire volumetric domain (a cuboid) [S1].
2.  **Compute Total Variance**: Calculate $V_{tot}$ for the entire domain using the formula below [S1].
3.  **Subdivide Recursively**:
    *   Divide the current node (cuboid) into 8 equal-sized subblocks [S1].
    *   For each subblock, compute its local variance $V_{sub\_tot}$ using the same method as $V_{tot}$ [S1].
    *   **Check Conditions**: If $V_{sub\_tot} \ge V_{tot}$ AND at least one dimension of the subblock is greater than the threshold $s$:
        *   Determine subdivision direction [S1]:
            *   If all 3 dimensions $> s$: Subdivide in 3 directions (produces 8 new leaves) [S1].
            *   If 2 dimensions $> s$: Subdivide in 2 directions (produces 4 new leaves) [S1].
            *   If 1 dimension $> s$: Subdivide in 1 direction (produces 2 new leaves) [S1].
        *   Recursively call Subdivide on the new children [S1].
    *   If conditions are not met, the subblock becomes a leaf node [S1].
4.  **Termination**: Repeat until no leaf node meets the subdivision conditions [S1].

**Formulas [S1]:**
Mean of the $i$-th physical variable:
$$ E_i = \frac{1}{n} \sum_{j=1}^{n} x_{ij} $$
Variance of the $i$-th physical variable:
$$ V_i = \frac{1}{n} \sum_{j=1}^{n} (x_{ij} - E_i)^2 $$
Total Variance:
$$ V_{tot} = \sum_{i=1}^{c} \alpha_i V_i $$
Where:
*   $n$ is the number of grid points in the subblock ($h \times w \times t$) [S1].
*   $x_{ij}$ is the normalized value of the $i$-th physical variable at the $j$-th grid point [S1].
*   $c$ is the number of physical variables [S1].
*   $\alpha_i$ is the custom weight for variable $i$ ($\sum \alpha_i = c$) [S1].

### Steps: Fragment Mapping [S2, unofficial]
This variant populates leaf nodes with color, normal, and irradiance from a flat voxel fragment list [S2, unofficial].

1.  **Dispatch**: Launch a compute shader where each invocation corresponds to a voxel in `voxelFragList_position`, indexed by `gl_VertexID` [S2, unofficial].
2.  **Load Voxel Data**:
    *   Load packed position from `voxelFragList_position` [S2, unofficial].
    *   Unpack 10-bit per axis position into `uvec3 voxelPos` [S2, unofficial].
    *   Load packed color from `voxelFragTex_color` [S2, unofficial].
    *   Load packed normal from `voxelFragTex_normal` [S2, unofficial].
3.  **Normalize Position**:
    *   Compute texture coordinate: `posTex = vec3(voxelPos) / vec3(voxelGridResolution)` [S2, unofficial].
4.  **Traverse to Leaf**:
    *   Call `traverseOctree_posOut(posTex, onLevel)` to find the leaf node address in the octree [S2, unofficial].
    *   Load `nodeColorU` from `nodePool_color` at `nodeAddress` [S2, unofficial].
5.  **Compute Brick Offset**:
    *   Convert `nodeColorU` to 10-bit brick coordinates: `brickCoords = uintXYZ10ToVec3(nodeColorU)` [S2, unofficial].
    *   Compute corner offset within the $2 \times 2 \times 2$ brick:
        *   `offVec = uvec3(2.0 * posTex)`
        *   `off = offVec.x + 2 * offVec.y + 4 * offVec.z` [S2, unofficial].
    *   Determine the specific corner index using `childOffsets[off]` [S2, unofficial].
6.  **Store Data**:
    *   Store color: `imageStore(brickPool_color, brickCoords + 2 * ivec3(childOffsets[off]), convRGBA8ToVec4(voxelColorU) / 255.0)` [S2, unofficial].
    *   Store normal: `imageStore(brickPool_normal, brickCoords + 2 * ivec3(childOffsets[off]), convRGBA8ToVec4(voxelNormalU) / 255.0)` [S2, unofficial].
    *   Store irradiance: `imageStore(brickPool_irradiance, brickCoords + 2 * ivec3(childOffsets[off]), vec4(0.0, 0.0, 0.0, 1.0))` [S2, unofficial].

**Pseudocode [S2, unofficial]:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
# Pseudocode for a single compute shader invocation
def store_in_leaf(voxel_id, voxelGridResolution, numLevels):
    # 1. Load packed position (30 bits: 10 per axis)
    packed_pos = image_buffer_load(voxelFragList_position, voxel_id)
    # Unpack 10-bit per axis [G]
    voxel_pos = uvec3((packed_pos >> 20) & 0x3FF, (packed_pos >> 10) & 0x3FF, packed_pos & 0x3FF)
    
    # 2. Load packed color and normal
    voxel_color_u = image_3d_load(voxelFragTex_color, voxel_pos)
    voxel_normal_u = image_3d_load(voxelFragTex_normal, voxel_pos)
    
    # 3. Normalize position to [0, 1]
    pos_tex = vec3(voxel_pos) / vec3(voxelGridResolution)
    
    # 4. Traverse octree to find leaf node address [G]
    node_address = traverse_octree_pos_out(pos_tex, numLevels)
    
    # 5. Load node's brick pool base index
    node_color_u = image_buffer_load(nodePool_color, node_address)[0]
    memory_barrier()
    
    # 6. Convert node index to brick coordinates [G]
    brick_coords = uvec3((node_color_u >> 20) & 0x3FF, (node_color_u >> 10) & 0x3FF, node_color_u & 0x3FF)
    
    # 7. Compute corner offset within the 2x2x2 brick
    off_vec = uvec3(2.0 * pos_tex)
    off = off_vec.x + 2 * off_vec.y + 4 * off_vec.z
    
    # childOffsets maps the 3-bit corner index (0-7) to the corresponding brick corner index [G]
    childOffsets = [0, 1, 2, 3, 4, 5, 6, 7]
    corner_idx = 2 * ivec3(childOffsets[off])
    
    # 8. Store data
    color_val = conv_rgba8_to_vec4(voxel_color_u) / 255.0
    normal_val = conv_rgba8_to_vec4(voxel_normal_u) / 255.0
    irradiance_val = vec4(0.0, 0.0, 0.0, 1.0)
    
    image_store(brickPool_color, brick_coords + corner_idx, color_val)
    image_store(brickPool_normal, brick_coords + corner_idx, normal_val)
    image_store(brickPool_irradiance, brick_coords + corner_idx, irradiance_val)

def conv_rgba8_to_vec4(packed_u):
    return vec4(float((packed_u >> 24) & 0xFF), float((packed_u >> 16) & 0xFF), float((packed_u >> 8) & 0xFF), float(packed_u & 0xFF))
```

### Parameters
*   **$s$ (Size Threshold)**: [S1] Custom size threshold for subdivision. Subdivision continues if a dimension is greater than $s$ [S1].
*   **$V_{tot}$ (Variance Threshold)**: [S1] Threshold for total variance. If a subblock's variance exceeds this, it is subdivided [S1].
*   **$\alpha_i$ (Weights)**: [S1] Weights for physical variables in variance calculation. Sum of $\alpha_i$ equals $c$ (number of variables) [S1].
*   **`voxelGridResolution`**: [S2, unofficial] Resolution of the voxel grid.
*   **`numLevels`**: [S2, unofficial] Number of levels in the octree.

### Edge Cases and Pitfalls
*   **Precision**: [S2, unofficial] The 10-bit position packing limits spatial resolution to $1024^3$. Positions must be accurately unpacked [S2, unofficial].
*   **Boundary Conditions**: [S1] If a subblock dimension equals $s$, it is not subdivided in that direction [S1].
*   **Memory Barriers**: [S2, unofficial] `memoryBarrier()` is required after loading `nodeColorU` to ensure visibility before computing brick coordinates [S2, unofficial].
*   **Degenerate Input**: [S1] If $V_{tot}$ is set too low, the tree may become excessively deep. If set too high, it may remain shallow with large leaves [S1].

## Subtopics

### [Sparse Voxel Octree Construction from Density Field](18778-sparse-voxel-octree-construction-from-density-field.md)
This variant converts a 3D density field into a compact SVO using an OpenCL-based pipeline. It identifies active voxels, compacts them into a contiguous node list, and computes leaf node data including quadratic error function (QEF) fits, normals, and materials. It is distinguished by its explicit handling of OpenCL/OpenGL interop limitations, opting for a download-reupload strategy to avoid rendering thread blocking.

### Lossy Split Heuristic
A heuristic used during sparse voxel octree construction to decide whether to split a node [S3, unofficial]. It yields a smaller tree by terminating construction on nodes containing low detail, while preserving subvolumes with high detail [S3, unofficial]. Lower memory consumption may be traded for detail by making the heuristic split less aggressively [S3, unofficial].
*   **Standard Deviation**: Calculates the standard deviation of the voxel emission colors in the subvolume represented by the node [S3, unofficial]. Differences are calculated by the Euclidean distance between the RGB values of two emission colors [S3, unofficial]. A split is decided by comparing the standard deviation to a threshold [S3, unofficial].
*   **Maximum Difference, Channel-wise**: Calculates the largest difference in the subvolume represented by the cube for each of the emission color channels [S3, unofficial]. The largest of these values is compared to a threshold to decide whether a node is split or not [S3, unofficial].

## Operating characteristics
*   **Time Complexity**: Not given in the sources.
*   **Memory Complexity**: Not given in the sources.
*   **Performance**: Not given in the sources.
*   **Strengths**: The variance-based method adapts subdivision to data importance for scientific data [S1]. The fragment-based method efficiently maps rasterized voxel data directly into pre-allocated brick pools [S2, unofficial]. The lossy split heuristic reduces tree size by terminating on low-detail subvolumes [S3, unofficial].
*   **Limitations**: The variance-based method is sensitive to threshold parameters and may produce unbalanced trees [S1]. The fragment-based method requires pre-computed normals and irradiance, often storing zero irradiance [S2, unofficial]. The lossy heuristic trades detail for memory consumption [S3, unofficial].

## Background
*   **Variance-based Subdivision**: Originated in the context of volumetric super-resolution for scientific data, where an octree is initialized to guide importance sampling [S1]. The method uses physical variable variance to determine subdivision [S1].
*   **Fragment Mapping**: Derived from GPU-based voxel cone tracing techniques, where voxel fragments are directly mapped to octree leaves for real-time rendering [S2, unofficial].
*   **Lossy Split Heuristic**: Introduced in the context of volumetric ray tracing with Vulkan to reduce tree size by ignoring low-detail subvolumes [S3, unofficial].

## Sources
[S1] Octree-based hierarchical sampling optimization for the volumetric super-resolution of scientific data, https://doi.org/10.1016/j.jcp.2024.112804, fetched 2026-10-26
[S2] league1991/Voxel-Cone-Tracing, https://github.com/league1991/Voxel-Cone-Tracing, fetched 2026-10-26 (unofficial)
[S3] Volumetric Ray Tracing with Vulkan, https://theses.liacs.nl/pdf/2018-2019-VoetterRF.pdf, fetched 2026-10-25 (unofficial)
