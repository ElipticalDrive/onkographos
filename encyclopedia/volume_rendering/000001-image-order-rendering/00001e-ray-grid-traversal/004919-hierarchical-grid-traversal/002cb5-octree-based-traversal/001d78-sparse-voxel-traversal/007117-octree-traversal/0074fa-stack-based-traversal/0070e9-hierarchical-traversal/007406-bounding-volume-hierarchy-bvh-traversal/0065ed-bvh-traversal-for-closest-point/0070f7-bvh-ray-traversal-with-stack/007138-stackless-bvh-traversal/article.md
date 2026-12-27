# Stackless BVH Traversal

Also called: GPU BVH traversal without stack, Linear pointer-based BVH traversal

## Overview
Stackless BVH Traversal is a ray traversal algorithm for Axis-Aligned Bounding Box (AABB) hierarchies that avoids explicit stack allocation by using a linear pointer-based approach, suitable for GPU execution where stack depth is limited or unavailable [S1, unofficial]. It differs from [BVH Ray Traversal with Stack](22168-bvh-ray-traversal-with-stack.md) by encoding traversal order directly in the node structure's `Max.w` field, eliminating the need for dynamic memory allocation or fixed-size stack buffers [S1, unofficial].

## How it works
**Inputs and Outputs:**
*   **Input:** A linear array of `BVHNodes`, a ray defined by origin and direction, `TMin` (near clip), `TMax` (far clip/current closest hit), and `NodeStartIndex` (offset for leaf node pointers) [S1, unofficial].
*   **Output:** The closest intersection distance `ClosestTraversal`, the associated `Mesh` ID, and the `TriangleIndex` [S1, unofficial].

**Data Structures:**
The BVH is stored in a flat array of nodes [S1, unofficial]. Each node is 32 bytes, packed into two `vec4` (or equivalent 128-bit) structures: `Min` and `Max` [S1, unofficial].
*   `Min.xyz`: AABB minimum bounds [S1, unofficial].
*   `Min.w`: For leaves, a packed integer containing the triangle count and starting index; for internal nodes, unused [S1, unofficial].
*   `Max.xyz`: AABB maximum bounds [S1, unofficial].
*   `Max.w`: Packed integer containing the index of the next node to visit in the linear array, or -1 (bit pattern `0xFFFFFFFF` interpreted as a signed int) if it is a leaf or the end of a traversal branch [S1, unofficial].
*   Leaf packing in `Min.w`: Lower 4 bits (`& 0xF`) store the triangle count (`Length`); upper bits (`>> 4`) store the starting index into the `BVHTris` array [S1, unofficial].

**Algorithm Steps:**
1. Initialize `Pointer` to `NodeStartIndex` and `ClosestTraversal` to `-1.0f` [S1, unofficial].
2. Loop while `Pointer >= 0` and `Iterations < MaxIterations` (1024) [S1, unofficial].
3. Fetch `CurrentNode = BVHNodes[Pointer]` [S1, unofficial].
4. Compute `BoxTraversal` using `RayBounds` with `t_min=0.0001f` and `t_max=TMax` [S1, unofficial]. If `BoxTraversal > 0.0f` and `< TMax`, proceed; else jump to next node [S1, unofficial].
5. If `IsLeafNode(CurrentNode)` (checked by `floatBitsToInt(node.Min.w) != -1`), iterate triangles from `Packed >> 4` to `(Packed >> 4) + Length` [S1, unofficial]. For each triangle, compute ray-triangle intersection [S1, unofficial]. If hit `t < TMax`, update `TMax`, `ClosestTraversal`, `Mesh`, and `TriangleIndex` [S1, unofficial].
6. After processing a leaf, set `Pointer = floatBitsToInt(CurrentNode.Max.w)` [S1, unofficial]. If `Pointer < 0`, break [S1, unofficial]. Else `Pointer += NodeStartIndex` and continue [S1, unofficial].
7. If not a leaf, increment `Pointer` by 1 (`Pointer++`) and continue to the next node in the linear array [S1, unofficial].
8. If the current node did not intersect (`BoxTraversal <= 0` or `>= TMax`), set `Pointer = floatBitsToInt(CurrentNode.Max.w)` [S1, unofficial]. If `Pointer < 0`, break [S1, unofficial]. Else `Pointer += NodeStartIndex` and continue [S1, unofficial].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import struct
import math

def float_bits_to_int(f):
    return struct.unpack('i', struct.pack('f', f))[0]

def ray_bounds_intersect(origin, direction, min_b, max_b, t_min, t_max):
    t0 = (min_b - origin) / direction
    t1 = (max_b - origin) / direction
    t_enter = max(min(t0), min(t1))
    t_exit = min(max(t0), max(t1))
    if t_enter > t_exit:
        return 0.0
    if t_exit < t_min or t_enter > t_max:
        return 0.0
    return max(t_enter, t_min)

def ray_triangle_intersect(origin, direction, tri):
    v0, v1, v2 = tri.v0, tri.v1, tri.v2
    e1 = v1 - v0
    e2 = v2 - v0
    h = math.cross(direction, e2)
    a = math.dot(e1, h)
    if a < 0.0001:
        return None
    f = 1.0 / a
    s = origin - v0
    u = f * math.dot(s, h)
    if u < 0.0 or u > 1.0:
        return None
    q = math.cross(s, e1)
    v = f * math.dot(direction, q)
    if v < 0.0 or u + v > 1.0:
        return None
    t = f * math.dot(e2, q)
    if t > 0.0001:
        return t
    return None

def stackless_bvh_traverse(BVHNodes, ray_origin, ray_dir, TMin, TMax, NodeStartIndex, BVHTris):
    Pointer = NodeStartIndex
    ClosestTraversal = -1.0
    Mesh = -1
    TriangleIndex = -1
    MaxIterations = 1024
    Iterations = 0
    ray_t_min = 0.0001

    while Pointer >= 0 and Iterations < MaxIterations:
        Iterations += 1
        CurrentNode = BVHNodes[Pointer]

        BoxTraversal = ray_bounds_intersect(ray_origin, ray_dir, CurrentNode.Min.xyz, CurrentNode.Max.xyz, ray_t_min, TMax)

        if BoxTraversal > 0.0 and BoxTraversal < TMax:
            is_leaf = (float_bits_to_int(CurrentNode.Min.w) != -1)

            if is_leaf:
                Packed = float_bits_to_int(CurrentNode.Min.w)
                StartIndex = Packed >> 4
                Length = Packed & 0xF

                for i in range(StartIndex, StartIndex + Length):
                    tri = BVHTris[i]
                    t_hit = ray_triangle_intersect(ray_origin, ray_dir, tri)

                    if t_hit is not None and t_hit < TMax:
                        TMax = t_hit
                        ClosestTraversal = t_hit
                        Mesh = tri.mesh_id
                        TriangleIndex = tri.index

                NextPointer = float_bits_to_int(CurrentNode.Max.w)
                if NextPointer < 0:
                    break
                else:
                    Pointer = NextPointer + NodeStartIndex
            else:
                Pointer += 1
        else:
            NextPointer = float_bits_to_int(CurrentNode.Max.w)
            if NextPointer < 0:
                break
            else:
                Pointer = NextPointer + NodeStartIndex

    return ClosestTraversal, Mesh, TriangleIndex
```

**Parameters:**
*   `MaxIterations`: 1024. Prevents infinite loops in malformed BVHs [S1, unofficial].
*   `TMin`: 0.0001f. Used in `RayBounds` to avoid self-intersection or precision errors at the ray origin [S1, unofficial].

**Edge Cases and Pitfalls:**
*   The traversal assumes a linearized BVH where children are stored sequentially [S1, unofficial].
*   Non-leaf nodes simply advance to the next index (`Pointer++`), implying the BVH is built in a specific depth-first or breadth-first order that allows linear traversal without explicit left/right child pointers for internal nodes [S1, unofficial].
*   If the BVH is not built in the expected linear order, the traversal will fail to visit all nodes or visit incorrect nodes [S1, unofficial].

## Subtopics

### Stackless BVH Traversal with Transparency Filtering
This variant skips entities marked as transparent during traversal [S1, unofficial]. It checks the entity's alpha value and ignores entities with alpha < 0.99 [S1, unofficial]. For opaque entities, it calls the standard `IntersectBVHStackless` function [S1, unofficial]. If a hit `T > 0` and `T < TMax` is found, it updates `TMax`, `ClosestT`, `Mesh`, `TriangleIdx`, and `Entity_` [S1, unofficial].

### [Stackless BVH Ray Traversal for Occlusion](22324-stackless-bvh-ray-traversal-for-occlusion.md)
This method performs global scene intersection for occlusion culling by iterating over all scene entities and traversing each entity's Bounding Volume Hierarchy (BVH) to find the closest hit within a maximum distance [22324-stackless-bvh-ray-traversal-for-occlusion.md]. It differs from standard closest-point intersection by returning the first valid hit encountered across the entity list, making it suitable for shadow casting or visibility checks where any obstruction blocks the ray [22324-stackless-bvh-ray-traversal-for-occlusion.md]. It builds on [Stackless BVH Traversal](22227-stackless-bvh-traversal.md) by incorporating per-entity coordinate space transformations and a global iteration loop [22324-stackless-bvh-ray-traversal-for-occlusion.md].

## Operating characteristics
*   **Time Complexity:** Not given in the sources.
*   **Memory Complexity:** $O(1)$ auxiliary space, as no stack is required [S1, unofficial].
*   **Performance:** Suitable for GPU execution where stack depth is limited or unavailable [S1, unofficial]. It avoids the overhead of stack allocation and management [S1, unofficial].
*   **Strengths:** No stack overflow risk, simple implementation, low memory footprint [S1, unofficial].
*   **Limitations:** Requires a specific BVH build order (linearized) [S1, unofficial].

## Background
Not given in the sources.

## Sources
[S1] swr06/VolumetricDisplay, https://github.com/swr06/VolumetricDisplay, fetched 2026-10-26 (unofficial)
