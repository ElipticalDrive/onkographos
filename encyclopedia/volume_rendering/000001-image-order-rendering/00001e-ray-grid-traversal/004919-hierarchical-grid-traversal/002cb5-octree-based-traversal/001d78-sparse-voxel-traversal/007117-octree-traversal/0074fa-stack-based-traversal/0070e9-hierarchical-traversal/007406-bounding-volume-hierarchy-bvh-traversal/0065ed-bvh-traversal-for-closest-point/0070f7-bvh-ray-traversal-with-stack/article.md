# BVH Ray Traversal with Stack

Also called: BVH Ray Traversal for Occlusion, IntersectBVHStack, IntersectBVHStackOcclusion, Iterative BVH traversal, Stack-based iterative BVH traversal

## Overview
BVH Ray Traversal with Stack is an iterative algorithm for traversing a Bounding Volume Hierarchy (BVH) to find the closest ray-triangle intersection [S1, unofficial]. It efficiently determines the first surface a ray hits within a scene composed of multiple entities, each with its own local BVH [S1, unofficial]. It differs from [Stackless BVH Traversal](22227-stackless-bvh-traversal.md) by relying on a fixed-size explicit stack buffer rather than encoding traversal order in the node structure [S1, unofficial].

## How it works
**Inputs:**
*   `RayOrigin`: `vec3` ray origin in world space [S1, unofficial].
*   `RayDirection`: `vec3` ray direction in world space [S1, unofficial].
*   `NodeStartIndex`: `int` starting index in `BVHNodes` for the current entity [S1, unofficial].
*   `NodeCount`: `int` number of nodes in the current entity's BVH [S1, unofficial].
*   `InverseMatrix`: `mat4` inverse model matrix of the entity [S1, unofficial].
*   `TMax`: `float` maximum traversal distance [S1, unofficial].
*   `BVHNodes`: Array of `Node` structures [S1, unofficial].
*   `BVHTris`: Array of `Triangle` structures [S1, unofficial].
*   `BVHVertices`: Array of `Vertex` structures [S1, unofficial].
*   `u_TotalNodes`: `int` total number of nodes in the global BVH array [S1, unofficial].
*   `IntersectTriangles`: `bool` flag to enable triangle intersection testing [S1, unofficial].
*   `MeshIndex`: `int` index of the current mesh/entity [S1, unofficial].

**Outputs:**
*   `ClosestTraversal`: `float` distance to the closest intersection, or `-1.0f` if none [S1, unofficial].
*   `oMesh`: `int` index of the intersected mesh [S1, unofficial].
*   `oTriangleIndex`: `int` index of the intersected triangle [S1, unofficial].
*   `iters`: `int` number of iterations performed [S1, unofficial].

**Data Structures:**
*   `Bounds`: Struct with `vec4 Min` and `vec4 Max` [S1, unofficial]. For leaf nodes, `Min.w` contains packed data: `StartIdx` in the upper 4 bits and `Length` in the lower 4 bits [S1, unofficial].
*   `Node`: Struct with `Bounds LeftChildData` and `Bounds RightChildData` [S1, unofficial].
*   `Triangle`: Struct with `int PackedData[4]` [S1, unofficial].
*   `Vertex`: Struct with `vec4 Position` and `uvec4 PackedData` [S1, unofficial].
*   `Stack`: Fixed-size array of `int` with size 64 [S1, unofficial].

**Steps:**
1.  Transform `RayOrigin` and `RayDirection` into the entity's local space using `InverseMatrix` [S1, unofficial]. `RayOrigin` is treated as a point ($w=1.0$), and `RayDirection` as a vector ($w=0.0$) [S1, unofficial].
2.  Compute `InverseDirection` as $1.0 / \text{RayDirection}$ [S1, unofficial].
3.  Initialize `StackPointer = 0`, `ClosestTraversal = -1.0f`, `Iterations = 0`, and `CurrentNodeIndex = NodeStartIndex` [S1, unofficial].
4.  Loop while `Iterations < 1024` [S1, unofficial].
    a.  Check bounds: If `StackPointer >= 64` or `StackPointer < 0` or `CurrentNodeIndex < NodeStartIndex` or `CurrentNodeIndex > NodeStartIndex + NodeCount` or `CurrentNodeIndex < 0` or `CurrentNodeIndex > u_TotalNodes`, break [S1, unofficial].
    b.  Fetch `CurrentNode = BVHNodes[CurrentNodeIndex]` [S1, unofficial].
    c.  Determine if children are leaves: `LeftLeaf = IsLeaf(CurrentNode.LeftChildData)` and `RightLeaf = IsLeaf(CurrentNode.RightChildData)` [S1, unofficial].
    d.  Calculate traversal distances: If `LeftLeaf`, `LeftTraversal = -1.0f`; otherwise, `LeftTraversal = RayBounds(RayOrigin, InverseDirection, CurrentNode.LeftChildData, TMax)` [S1, unofficial]. Apply the same logic for `RightTraversal` [S1, unofficial].
    e.  If `LeftLeaf` and `IntersectTriangles` is true, iterate through the triangles in the left leaf [S1, unofficial]. Extract `Packed = CurrentNode.LeftChildData.Min.w` [S1, unofficial]. Compute `StartIdx = Packed >> 4` and `Length = Packed & 0xF` [S1, unofficial]. Loop `Idx` from 0 to `Length - 1` [S1, unofficial]. Fetch `Tri = BVHTris[Idx + StartIdx]` [S1, unofficial]. Get vertices `A, B, C` from `BVHVertices` using `Tri.PackedData` [S1, unofficial]. Compute `Intersect = RayTriangle(RayOrigin, RayDirection, A, B, C)` [S1, unofficial]. If `Intersect.x > 0.0f` and `Intersect.x < TMax`, update `TMax = Intersect.x`, `ClosestTraversal = Intersect.x`, and return `Intersect.x` [S1, unofficial].
    f.  If `RightLeaf` and `IntersectTriangles` is true, perform the identical triangle intersection loop for the right child using `CurrentNode.RightChildData` [S1, unofficial].
    g.  If `LeftTraversal > 0.0f` and `RightTraversal > 0.0f`, push the farther node to the stack and traverse the closer one first [S1, unofficial]. Set `CurrentNodeIndex` to the left child's `Max.w + NodeStartIndex` and `Postponed` to the right child's `Max.w + NodeStartIndex` [S1, unofficial]. If `RightTraversal < LeftTraversal`, swap `CurrentNodeIndex` and `Postponed` [S1, unofficial]. If `StackPointer >= 63`, break [S1, unofficial]. Otherwise, push `Postponed` to `Stack[StackPointer++]` and continue [S1, unofficial].
    h.  Else if `LeftTraversal > 0.0f`, set `CurrentNodeIndex` to the left child's index [S1, unofficial].
    i.  Else if `RightTraversal > 0.0f`, set `CurrentNodeIndex` to the right child's index [S1, unofficial].
    j.  Else (neither child was traversed), check the stack [S1, unofficial]. If `StackPointer <= 0`, break [S1, unofficial]. Otherwise, pop a node from the stack via `CurrentNodeIndex = Stack[--StackPointer]` and continue [S1, unofficial].
    k.  Increment `Iterations` by 1 [S1, unofficial].
5.  After the loop, set `iters = Iterations` and return `ClosestTraversal` [S1, unofficial].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def IsLeaf(bounds):
    # IsLeaf implementation not given in sources [G].

def RayTriangle(origin, direction, v0, v1, v2):
    edge1 = v1 - v0
    edge2 = v2 - v0
    h = cross(direction, edge2)
    a = dot(edge1, h)
    if a > -0.0000001 and a < 0.0000001:
        return vec4(-1.0, 0.0, 0.0, 0.0)
    f = 1.0 / a
    s = origin - v0
    u = f * dot(s, h)
    if u < 0.0 or u > 1.0:
        return vec4(-1.0, 0.0, 0.0, 0.0)
    q = cross(s, edge1)
    v = f * dot(direction, q)
    if v < 0.0 or u + v > 1.0:
        return vec4(-1.0, 0.0, 0.0, 0.0)
    t = f * dot(edge2, q)
    if t > 0.0000001:
        return vec4(t, u, v, 1.0)
    return vec4(-1.0, 0.0, 0.0, 0.0)

def RayBounds(origin, inv_dir, bounds_min, bounds_max, t_max):
    t1 = (bounds_min.x - origin.x) * inv_dir.x
    t2 = (bounds_max.x - origin.x) * inv_dir.x
    tmin = min(t1, t2)
    slab_tmax = max(t1, t2)
    t1 = (bounds_min.y - origin.y) * inv_dir.y
    t2 = (bounds_max.y - origin.y) * inv_dir.y
    tmin = max(tmin, min(t1, t2))
    slab_tmax = min(slab_tmax, max(t1, t2))
    t1 = (bounds_min.z - origin.z) * inv_dir.z
    t2 = (bounds_max.z - origin.z) * inv_dir.z
    tmin = max(tmin, min(t1, t2))
    slab_tmax = min(slab_tmax, max(t1, t2))
    if slab_tmax < tmin or slab_tmax < 0.0 or tmin > t_max:
        return -1.0
    return tmin

def IntersectBVHStack(RayOrigin, RayDirection, NodeStartIndex, NodeCount, InverseMatrix, TMax, BVHNodes, BVHTris, BVHVertices, u_TotalNodes, MeshIndex, IntersectTriangles):
    ray_origin_local = vec3(InverseMatrix * vec4(RayOrigin, 1.0))
    ray_dir_local = vec3(InverseMatrix * vec4(RayDirection, 0.0))
    inv_dir = 1.0 / ray_dir_local
    stack = [0] * 64
    stack_pointer = 0
    closest_traversal = -1.0
    iterations = 0
    current_node_index = NodeStartIndex
    while iterations < 1024:
        if stack_pointer >= 64 or stack_pointer < 0:
            break
        if current_node_index < NodeStartIndex or current_node_index > NodeStartIndex + NodeCount:
            break
        if current_node_index < 0 or current_node_index > u_TotalNodes:
            break
        current_node = BVHNodes[current_node_index]
        left_leaf = IsLeaf(current_node.left_child_data)
        right_leaf = IsLeaf(current_node.right_child_data)
        if left_leaf:
            left_traversal = -1.0
        else:
            left_traversal = RayBounds(ray_origin_local, inv_dir, current_node.left_child_data.min, current_node.left_child_data.max, TMax)
        if right_leaf:
            right_traversal = -1.0
        else:
            right_traversal = RayBounds(ray_origin_local, inv_dir, current_node.right_child_data.min, current_node.right_child_data.max, TMax)
        if left_leaf and IntersectTriangles:
            packed = current_node.left_child_data.min.w
            start_idx = packed >> 4
            length = packed & 0xF
            for idx in range(length):
                tri = BVHTris[idx + start_idx]
                v0 = BVHVertices[tri.packed_data[0]]
                v1 = BVHVertices[tri.packed_data[1]]
                v2 = BVHVertices[tri.packed_data[2]]
                intersect = RayTriangle(ray_origin_local, ray_dir_local, v0.position, v1.position, v2.position)
                if intersect.x > 0.0 and intersect.x < TMax:
                    TMax = intersect.x
                    closest_traversal = intersect.x
                    return intersect.x
        if right_leaf and IntersectTriangles:
            packed = current_node.right_child_data.min.w
            start_idx = packed >> 4
            length = packed & 0xF
            for idx in range(length):
                tri = BVHTris[idx + start_idx]
                v0 = BVHVertices[tri.packed_data[0]]
                v1 = BVHVertices[tri.packed_data[1]]
                v2 = BVHVertices[tri.packed_data[2]]
                intersect = RayTriangle(ray_origin_local, ray_dir_local, v0.position, v1.position, v2.position)
                if intersect.x > 0.0 and intersect.x < TMax:
                    TMax = intersect.x
                    closest_traversal = intersect.x
                    return intersect.x
        if left_traversal > 0.0 and right_traversal > 0.0:
            left_idx = current_node.left_child_data.max.w + NodeStartIndex
            right_idx = current_node.right_child_data.max.w + NodeStartIndex
            if right_traversal < left_traversal:
                current_node_index = right_idx
                postponed = left_idx
            else:
                current_node_index = left_idx
                postponed = right_idx
            if stack_pointer >= 63:
                break
            stack[stack_pointer] = postponed
            stack_pointer += 1
        elif left_traversal > 0.0:
            current_node_index = current_node.left_child_data.max.w + NodeStartIndex
        elif right_traversal > 0.0:
            current_node_index = current_node.right_child_data.max.w + NodeStartIndex
        else:
            if stack_pointer <= 0:
                break
            stack_pointer -= 1
            current_node_index = stack[stack_pointer]
        iterations += 1
    iters = iterations
    return closest_traversal
```

**Parameters:**
*   `RayOrigin`: World space ray origin [S1, unofficial].
*   `RayDirection`: World space ray direction [S1, unofficial].
*   `NodeStartIndex`: Start index in `BVHNodes` for the entity [S1, unofficial].
*   `NodeCount`: Number of nodes in the entity's BVH [S1, unofficial].
*   `InverseMatrix`: Inverse model matrix of the entity [S1, unofficial].
*   `TMax`: Maximum traversal distance [S1, unofficial].
*   `oMesh`: Output mesh index [S1, unofficial].
*   `oTriangleIndex`: Output triangle index [S1, unofficial].
*   `iters`: Output iteration count [S1, unofficial].

**Edge Cases and Pitfalls:**
*   Stack overflow: The stack size is fixed at 64 [S1, unofficial]. If `StackPointer` reaches 63 during a push, the traversal breaks to prevent out-of-bounds access [S1, unofficial].
*   Infinite loops: The traversal is limited to 1024 iterations to prevent excessive computation on degenerate cases [S1, unofficial].
*   Invalid node index: Checks ensure `CurrentNodeIndex` is within `NodeStartIndex` to `NodeStartIndex + NodeCount` and `0` to `u_TotalNodes` [S1, unofficial].
*   Leaf node handling: Leaf nodes have a traversal distance of `-1.0f` and are intersected directly [S1, unofficial].
*   Packed data extraction: `StartIdx` and `Length` are extracted from `Min.w` using bit shifting and masking [S1, unofficial].

## Subtopics

### BVH Ray Traversal for Closest Hit
A high-level wrapper that combines BVH traversal and data retrieval into a single call, returning `TUVW`, `Mesh`, `TriangleIdx`, `Albedo`, and `Normal` [S1, unofficial]. It populates material properties such as `Normal`, `Albedo`, and `Alpha` using the intersection results [S1, unofficial].

## Operating characteristics
The algorithm uses a fixed stack size of 64 integers and an iteration limit of 1024 to prevent stack overflows and infinite loops [S1, unofficial]. It handles multiple entities by iterating through them and traversing each entity's BVH [S1, unofficial]. The method is optimized for binary occlusion queries and closest hit queries [S1, unofficial]. The fixed constraints guarantee predictable memory usage but may cause early termination on very deep BVHs or degenerate cases [S1, unofficial].

## Background
The algorithm is described in the source code of the `swr06/VolumetricDisplay` repository [S1, unofficial]. It is an iterative implementation of BVH traversal, optimized for binary occlusion queries and closest hit queries [S1, unofficial]. The specific implementation details, such as the fixed stack size and iteration limit, are derived from the source code [S1, unofficial].

## Sources
[S1] swr06/VolumetricDisplay, https://github.com/swr06/VolumetricDisplay, fetched 2026-10-26 (unofficial)
