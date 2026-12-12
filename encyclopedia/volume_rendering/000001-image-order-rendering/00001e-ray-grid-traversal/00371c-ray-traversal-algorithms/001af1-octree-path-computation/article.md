# Octree Path Computation


## Overview
Octree Path Computation encompasses algorithms that determine the sequence of octree nodes intersected by a ray, encoding the traversal as compact keys or bit-packed paths [S5]. It enables optimizations such as empty space skipping and isovalue culling by identifying traversed hierarchical cells without explicit node visits [S2, unofficial]. Methods vary between runtime key generation, implicit surface culling, and higher-dimensional visibility precomputation [S4, unofficial]. Builds on [Octree and Tree Traversal](4134-octree-and-tree-traversal.md) [G].

## How it works
### Inputs and Outputs
*   **Inputs:** Ray origin $\mathbf{o}$, ray direction $\mathbf{d}$ (normalized), octree root bounds, maximum depth $L_{max}$, and optionally a target level $lv$ [S3, unofficial][S5].
*   **Outputs:** A sequence of node keys, spatial coordinates, or a path vector representing the nodes traversed by the ray [S3, unofficial][S5].

### Data Structures
*   **OctreeKey:** A compact integer representation of a node's position in the tree, often derived from a Morton (Z-order) curve or bit-packed coordinates [S5].
*   **Path Vector:** A list of integers representing the octant index chosen at each depth level [S1, unofficial].
*   **Voxel Coordinates:** $(i, j, k)$ indices within the leaf grid [S3, unofficial].

### Step-by-Step Method: Ray Key Generation
This method traces a ray and returns the keys of all nodes traversed, as implemented in `computeRayKeys` [S5].
1.  **Initialization:** Define the ray segment from `origin` to `end` (excluding `end`) [S5].
2.  **Ray Tracing:** Determine the sequence of grid cells intersected by the ray using a 3D DDA or supercover algorithm adapted for the octree's resolution at each level [S5].
3.  **Key Computation:** For each intersected cell at a specific depth, compute its unique bit-packed key [S5].
4.  **Validation & Error Handling:** Return the list of keys. The function does **not** verify if these nodes exist in the tree; the caller must verify existence using a search operation [S5]. Return `false` if any coordinate lies outside the octree's defined range [S5].

### Step-by-Step Method: Path Decoding and Voxel Coordinate Calculation
This method decodes a stored bit-packed path integer into voxel coordinates at a specific level $lv$ [S3, unofficial].
1.  **Parameters:** Let $MAX\_NUM\_LEVELS = 16$ [S3, unofficial]. Let $lv$ be the target level.
2.  **Shift:** Right-shift the `octpath` integer by $3 \times (MAX\_NUM\_LEVELS - lv)$ bits to remove higher-level bits irrelevant for the current level's coordinate calculation [S3, unofficial].
3.  **Iteration:** Iterate $l$ from $0$ to $lv-1$:
    *   Extract the lowest 3 bits of the current path value [S3, unofficial].
    *   Decode these 3 bits into $i, j, k$ coordinates using bit masks and shifts. The 3 bits represent the octant index $k \in \{0, \dots, 7\}$ [S3, unofficial].
    *   Shift the path value right by 3 bits to process the next level [S3, unofficial].
4.  **Voxel Size:** The physical voxel size $s$ at level $lv$ is computed as:
    $$
    s = \text{scene\_extent} \times 2^{-lv}
    $$
    where $\text{scene\_extent}$ is the side length of the root bounding box [S3, unofficial].

### Step-by-Step Method: Mapping Macrocells to Octree Nodes
This method maps implicit macrocell coordinates to the deepest corresponding octree child node for isovalue culling [S2, unofficial].
1.  **Path Storage:** Store the path from the octree root to the current node along the $u,v$-minimal ray of the frustum to avoid costly lookups [S2, unofficial].
2.  **Neighbor Traversal:** Use neighbor-finding algorithms to traverse inexpensively from one node to the next adjacent macrocell [S2, unofficial].
3.  **Hierarchical Recursion:** Recursively descend from a parent node to a child with a single lookup step in the octree to find the deepest child mapping to the macrocell [S2, unofficial].
4.  **Culling:** Use the min/max pair in the parent node corresponding to the found child to perform the isovalue culling test [S2, unofficial].

### Step-by-Step Method: 5D Octree Construction
This method constructs an octree over a set of rays (point + direction = 5D object) to precompute visibility [S4, unofficial].
1.  **Mapping:** Construct a bijective mapping between directions and a direction cube $D := [-1, +1]^2 \times \{\pm x, \pm y, \pm z\}$ [S4, unofficial].
2.  **Universe Definition:** Define the universe of rays $R = U \times D$, where $U = [0, 1]^3$ represents spatial positions [S4, unofficial].
3.  **Association:** Associate an object with an octree node if the object intersects the beam represented by that node [S4, unofficial].
4.  **Construction:**
    *   Start with root $U \times [-1, +1]^2$ and the set of all objects [S4, unofficial].
    *   Subdivide a node into 32 children if too many objects are associated with it or the cell is too large [S4, unofficial].
    *   Associate objects with one or more children [S4, unofficial].
5.  **Query:** To test a ray, map the ray to a 5D point, find the leaf in the 5D octree, and intersect the ray with its associated objects [S4, unofficial].

### Pseudocode: Generic Path Computation
The following pseudocode illustrates the generic logic for computing a path vector from ray coordinates [S1, unofficial] and decoding voxel coordinates from a bit-packed path [S3, unofficial].

> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def compute_octree_path(ray_coords, max_depth):
    """
    Computes the octree path vector for a ray given its grid coordinates.
    
    Args:
        ray_coords: Tuple (rx, ry, rz) representing the ray's position in the 
                    grid at the finest resolution.
        max_depth: The maximum depth of the octree.
        
    Returns:
        A list of integers representing the octant index (0-7) at each level.
    """
    rx, ry, rz = ray_coords
    path = []
    scale = 1 << (max_depth - 1)  # 2^(max_depth - 1)
    
    # Iterate from the root level down to the leaf level
    for level in range(max_depth):
        # Determine octant bits by comparing coordinates against the scale
        bit_x = 1 if rx >= scale else 0
        bit_y = 1 if ry >= scale else 0
        bit_z = 1 if rz >= scale else 0
        
        octant_index = (bit_x << 2) | (bit_y << 1) | bit_z
        path.append(octant_index)
        
        # Subtract scale from coordinate if the bit is set
        if bit_x:
            rx -= scale
        if bit_y:
            ry -= scale
        if bit_z:
            rz -= scale
            
        # Right-shift the scale for the next level
        scale >>= 1
        
    return path

def decode_voxel_from_path(octpath, lv, max_num_levels, scene_extent):
    """
    Decodes voxel coordinates from a bit-packed octree path.
    
    Args:
        octpath: Integer representing the full path from root to leaf.
        lv: The target level to decode coordinates for.
        max_num_levels: Maximum depth of the octree (e.g., 16).
        scene_extent: Side length of the root bounding box.
        
    Returns:
        Tuple (i, j, k) voxel coordinates and voxel size s.
    """
    # Shift to remove irrelevant higher-level bits
    shifted_path = octpath >> (3 * (max_num_levels - lv))
    
    i, j, k = 0, 0, 0
    
    # Iterate to extract coordinates for levels 0 to lv-1
    for l in range(lv):
        # Extract lowest 3 bits
        octant = shifted_path & 0x7
        
        # Decode octant to i, j, k coordinates
        i = (octant >> 2) & 1
        j = (octant >> 1) & 1
        k = octant & 1
        
        # Shift path right by 3 bits
        shifted_path >>= 3
        
    # Compute voxel size
    s = scene_extent * (2 ** -lv)
    
    return (i, j, k), s
```

### Edge Cases and Pitfalls
*   **Existence Verification:** Path computation functions do not check if the returned nodes actually exist in the tree. The caller must verify existence using a search operation [S5].
*   **Out-of-Bounds:** Functions return failure if coordinates are outside the octree's range [S5].
*   **Non-Cubic Bounds:** If the bounding box is not cubic, it must be expanded to a cubic volume, potentially generating warnings [S1, unofficial].
*   **Precision:** Bit-shifting operations require careful handling of integer widths to avoid overflow or loss of precision at deep levels [S3, unofficial].

## Subtopics

### [Octree Neighbor Search](7782-octree-neighbor-search.md)
Octree Neighbor Search is an algorithm to find the adjacent cell 'a' sharing a specific face 'f' with a given cell 'c' in a generalized octree, handling cases where the neighbor might be at a different subdivision level. It is chosen when traversing adjacent cells is required without full ray tracing, such as in marching cubes or neighborhood queries. It links to [Octree Neighbor Search](7782-octree-neighbor-search.md).

### [SVO Pathfinder with Lazy Theta* and LOS Recovery](7910-svo-pathfinder-with-lazy-theta-and-los-recovery.md)
This method computes a collision-free path between two points in a 3D environment represented by a Sparse Voxel Octree (SVO) by treating the tree as a graph of free leaf nodes. It employs Lazy Theta* logic where line-of-sight (LOS) checks are performed optimistically during neighbor expansion, with a recovery step if LOS fails. It is chosen for pathfinding in large, sparse 3D environments. It links to [SVO Pathfinder with Lazy Theta* and LOS Recovery](7910-svo-pathfinder-with-lazy-theta-and-los-recovery.md).

### [Access Path Predictor](11650-access-path-predictor.md)
The Access Path Predictor (APP) is a knowledge-based out-of-core data management algorithm designed to predict and pre-cache the next octree node required for sampling. It solves the problem of inefficient random access patterns in large datasets by learning local access traffic, specifically the frequent appearance of predecessor-current-successor node sequences. Unlike the Ray Driven Predictor (RDP), which assumes spatial continuity along a ray, APP does not require nodes to be on the same line or in the same neighborhood, allowing it to accommodate diverse rendering features such as refraction and space leaping. It links to [Access Path Predictor](11650-access-path-predictor.md).

### Mapping Macrocells to Octree Nodes
A method to map implicit macrocell coordinates to the deepest corresponding octree child node to perform isovalue culling using the parent's min/max pair [S2, unofficial]. It is chosen when rendering implicit surfaces where coarse macrocells need to be tested against fine-grained octree data [S2, unofficial]. It links to [Mapping Macrocells to Octree Nodes](#mapping-macrocells-to-octree-nodes) [S2, unofficial].

### Octree Path Decoding & Voxel Coordinate Calculation
A method to decode bit-packed octree paths into voxel coordinates at a specific level [S3, unofficial]. It is chosen when the path is stored compactly and needs to be converted to spatial coordinates for sampling or visualization [S3, unofficial]. It links to [Octree Path Decoding & Voxel Coordinate Calculation](#octree-path-decoding--voxel-coordinate-calculation) [S3, unofficial].

### 5D Octree for Rays
An octree constructed over a set of rays (point + direction = 5D object) to precompute visibility, where each node represents a beam in 3D [S4, unofficial]. It is chosen for scenarios requiring precomputed visibility at the cost of high memory and precomputation time [S4, unofficial]. It links to [5D Octree for Rays](#5d-octree-for-rays) [S4, unofficial].

### Octree Ray Key Computation
Traces a ray from origin to end (excluding end) and returns an OcTreeKey for all nodes traversed by the beam [S5]. It is chosen for efficient ray-node intersection queries in occupancy grids [S5]. It links to [Octree Ray Key Computation](#octree-ray-key-computation) [S5].

## Operating characteristics
*   **Time Complexity:** Path computation is generally $O(L)$ where $L$ is the depth of the octree, as it involves a constant number of bit operations per level [S3, unofficial]. 5D Octree construction is significantly more expensive, involving subdivision into 32 children and object association [S4, unofficial].
*   **Memory Complexity:** Storing full paths for all rays can be memory-intensive [S4, unofficial]. The 5D Octree is described as "very memory intensive" [S4, unofficial].
*   **Performance:** `computeRayKeys()` is faster than `computeRay()` and should be used if possible [S5].
*   **Strengths:** Efficiently skips empty space; compact representation of traversal history; enables precomputed visibility [S2, unofficial][S4, unofficial][S5].
*   **Limitations:** Does not verify node existence automatically; 5D approach has high precomputation cost; requires careful handling of bit shifts and coordinate systems [S3, unofficial][S4, unofficial][S5].

## Background
The concept of using octrees for ray traversal dates back to early computer graphics research [G]. The 5D Octree for Rays was introduced by Arvo and Kirk in 1987 [S4, unofficial]. The use of bit-packed paths for voxel coordinate calculation is seen in modern implementations like SVRaster [S3, unofficial]. Implicit surface rendering techniques utilize macrocell mapping for culling [S2, unofficial]. Octomap provides standard implementations for ray key computation in occupancy grids [S5].

## Sources
[S1] narnia-ai-mason/isomesh, https://github.com/narnia-ai-mason/isomesh, fetched 2026-10-27 (unofficial)
[S2] RAY TRACING IMPLICIT SURFACES FOR INTERACTIVE ..., https://www.sci.utah.edu/~knolla/thesis.pdf, fetched 2026-10-29 (unofficial)
[S3] Gaussian Splatting Alternative: WebGL Implementation of Nvidia's SVRaster, https://github.com/samuelm2/svraster-webgl, fetched 2026-10-26 (unofficial)
[S4] Advanced Computer Graphics, https://cgvr.cs.uni-bremen.de/teaching/cg2_13/folien/03%20-%20Acceleration%20data%20structures.pdf, fetched 2026-10-24 (unofficial)
[S5] octomap: octomap::OcTree Class Reference, https://octomap.github.io/octomap/doc/classoctomap_1_1OcTree.html, fetched 2026-10-24
