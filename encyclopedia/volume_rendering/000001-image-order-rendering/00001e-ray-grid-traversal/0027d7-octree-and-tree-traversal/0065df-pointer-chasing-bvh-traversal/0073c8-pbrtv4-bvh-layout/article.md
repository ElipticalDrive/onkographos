# PBRTv4 BVH Layout

Also called: Decoupled BVH Layout, LinearBVH, LinearBVHNode, Original PBRTv4 layout, PBRTv4 layout, Scion BVH layout

## Overview
The PBRTv4 BVH Layout is a contiguous memory representation of a Bounding Volume Hierarchy used in the PBRTv4 rendering system [S1]. It replaces explicit child pointers with implicit indexing and unifies interior and leaf data into a single node structure, while storing primitives in a separate array [S1]. It sets itself apart from its parent [Pointer Chasing BVH Traversal](19488-pointer-chasing-bvh-traversal.md) by eliminating explicit pointer dereferences for child traversal and packing node metadata into a fixed-size layout [S1].

## How it works
**Inputs and Outputs:**
*   **Input:** A logical BVH tree consisting of `Interior` nodes (bounds, left child, right child) and `Leaf` nodes (bounds, primitive count, primitive array) [S1].
*   **Output:** A `LinearBVH` container holding two contiguous arrays: `nodes` (BVH nodes) and `primitives` (triangles) [S1].

**Data Structures:**
The layout uses two primary C++ structs [S1]:
1.  `LinearBVH`: The container for the entire BVH.
    *   `uint32_t P`: Total number of primitives.
    *   `uint32_t N`: Total number of nodes.
    *   `Triangle* primitives`: Pointer to the contiguous array of triangles.
    *   `LinearBVHNode* nodes`: Pointer to the contiguous array of nodes.
2.  `LinearBVHNode`: The node structure, aligned to 32 bytes.
    *   `AABB bounds`: Axis-Aligned Bounding Box containing `low` (`float3`) and `high` (`float3`) [S1].
    *   `uint16_t nprims`: Discriminator. Value `0` indicates an Interior node; value `> 0` indicates a Leaf node [S1].
    *   `uint8_t S[4]`: A 4-byte union field.
        *   If `nprims > 0` (Leaf): Interpreted as `uint32_t p_o`, the offset into the `primitives` array [S1].
        *   If `nprims == 0` (Interior): Interpreted as `uint32_t c_o`, the offset to the right child relative to the current node index [S1].

**Logical to Physical Mapping:**
*   **Left Child:** Implicitly located at `current_index + 1` [S1].
*   **Right Child:** Located at `current_index + c_o` [S1].
*   **Primitives:** Located at `primitives + p_o` for `nprims` elements [S1].

**Build Process:**
The build process consists of two recursive passes: counting and building [S1].
1.  **Counting (`rec_count`):** Traverses the logical BVH to determine the total number of nodes (`N`) and primitives (`P`) [S1].
2.  **Allocation:** Allocates memory for `primitives` (size `P * sizeof(Triangle)`) and `nodes` (size `N * sizeof(Nodes)`, aligned to 32 bytes) [S1].
3.  **Building (`rec_build`):** Traverses the logical BVH again, filling the physical arrays [S1].
    *   **Interior Node:** Store bounds. Set `nprims = 0`. Recursively build left child. Recursively build right child. Calculate `c_o = right_index - this_index` [S1]. Store `c_o` in `S`. Return `this_index` [S1].
    *   **Leaf Node:** Store bounds. Set `nprims` to the number of primitives [S1]. Store current `primitives_index` as `p_o` in `S` [S1]. Copy primitives from logical node to physical `primitives` array [S1]. Increment `primitives_index` by `nprims` [S1]. Return `this_index` [S1].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
# Data Structures
class AABB:
    low: Vector3  # float3
    high: Vector3 # float3

class Triangle:
    p0: Vector3
    p1: Vector3
    p2: Vector3

class LogicalInterior:
    bounds: AABB
    left: object
    right: object

class LogicalLeaf:
    bounds: AABB
    nprims: int
    data: list[Triangle]

class LinearBVHNode:
    bounds: AABB
    nprims: int  # 0 for Interior, >0 for Leaf
    S: int       # Union: p_o (Leaf) or c_o (Interior)

class LinearBVH:
    P: int       # Primitive count
    N: int       # Node count
    primitives: list[Triangle]
    nodes: list[LinearBVHNode]

# Standard geometric predicates [G]
def intersects_ray_aabb(ray, aabb): pass
def distmin_ray_aabb(ray, aabb): pass
def intersects_ray_triangle(ray, tri): pass
def distmin_ray_triangle(ray, tri): pass

# Build Phase 1: Count Nodes and Primitives
def rec_count(logical_node, bvh):
    if isinstance(logical_node, LogicalInterior):
        rec_count(logical_node.left, bvh)
        rec_count(logical_node.right, bvh)
        bvh.N += 1
    elif isinstance(logical_node, LogicalLeaf):
        bvh.P += logical_node.nprims

# Build Phase 2: Construct Physical Layout
def rec_build(logical_node, bvh, nodes_idx, prim_idx):
    this_idx = nodes_idx[0]
    nodes_idx[0] += 1
    
    if isinstance(logical_node, LogicalInterior):
        bvh.nodes[this_idx].bounds = logical_node.bounds
        bvh.nodes[this_idx].nprims = 0
        rec_build(logical_node.left, bvh, nodes_idx, prim_idx)
        right_idx = rec_build(logical_node.right, bvh, nodes_idx, prim_idx)
        bvh.nodes[this_idx].S = right_idx - this_idx
        return this_idx
        
    elif isinstance(logical_node, LogicalLeaf):
        bvh.nodes[this_idx].bounds = logical_node.bounds
        bvh.nodes[this_idx].nprims = logical_node.nprims
        bvh.nodes[this_idx].S = prim_idx[0]
        for i in range(logical_node.nprims):
            bvh.primitives[prim_idx[0] + i] = logical_node.data[i]
        prim_idx[0] += logical_node.nprims
        return this_idx

def build_bvh(logical_bvh):
    bvh = LinearBVH()
    bvh.P = 0
    bvh.N = 0
    rec_count(logical_bvh, bvh)
    bvh.primitives = [Triangle() for _ in range(bvh.P)]
    bvh.nodes = [LinearBVHNode() for _ in range(bvh.N)]
    nodes_idx = [0]
    prim_idx = [0]
    rec_build(logical_bvh, bvh, nodes_idx, prim_idx)
    return bvh

# Traversal Phase: Closest Hit
def closest_hit(ray, bvh, best):
    # best is a mutable list [distance, triangle]
    if best[0] == float('inf'):
        best = [float('inf'), None]
        
    def traverse(i):
        node = bvh.nodes[i]
        if intersects_ray_aabb(ray, node.bounds) and distmin_ray_aabb(ray, node.bounds) < best[0]:
            if node.nprims > 0:
                start_prim_idx = node.S
                for k in range(node.nprims):
                    prim = bvh.primitives[start_prim_idx + k]
                    if intersects_ray_triangle(ray, prim) and distmin_ray_triangle(ray, prim) < best[0]:
                        best[0] = distmin_ray_triangle(ray, prim)
                        best[1] = prim
            else:
                traverse(i + 1)
                traverse(i + node.S)
                
    traverse(0)
    return best
```

**Parameters:**
*   Node alignment: 32 bytes [S1].
*   Primitive storage: Separate contiguous array [S1].

**Edge Cases and Pitfalls:**
*   **Precision:** The `S` field uses `uint32_t`, limiting the maximum node count to $2^{32}-1$ [S1].
*   **Boundary Conditions:** The left child is always `i+1` [S1]. The layout assumes a valid BVH structure where implicit indexing never exceeds array bounds [S1].
*   **Degenerate Input:** Empty BVHs or BVHs with no primitives are not explicitly handled in the sources [S1].

## Subtopics

### Compressed-Leaf BVH
A variant layout that quantizes leaf bounds to `q16x3` to reduce memory usage [S1].

### Pointer Chasing BVH Traversal
The parent method that uses explicit pointers for child references [S1].

## Operating characteristics
*   **Time Complexity:** Not given in the sources [S1].
*   **Memory Complexity:** $O(N + P)$ where $N$ is the node count and $P$ is the primitive count, with nodes occupying 32 bytes each [S1].
*   **Measured Performance:** Not given in the sources [S1].
*   **Scaling:** Not given in the sources.
*   **Strengths:** Contiguous node array and separate primitive storage [S1].
*   **Limitations:** Requires a two-pass build process (count then build) [S1].
*   **When to use:** Not given in the sources [S1].
*   **When not to use:** Not given in the sources [S1].

## Background
The PBRTv4 BVH Layout was introduced in the PBRTv4 rendering system [S1]. It is described in the paper "Decoupling Data Layouts from Bounding Volume Hierarchies" (2026) by Christophe Gyurgyik et al. [S1]. The layout is designed to combine the clarity of Abstract Data Types (ADTs) with the performance of specialized memory layouts [S1]. It is implemented in C++ and is also described using the Scion declarative layout language [S1].

## Sources
[S1] Decoupling Data Layouts from Bounding Volume Hierarchies, https://arxiv.org/pdf/2511.15028, fetched 2026-10-29
