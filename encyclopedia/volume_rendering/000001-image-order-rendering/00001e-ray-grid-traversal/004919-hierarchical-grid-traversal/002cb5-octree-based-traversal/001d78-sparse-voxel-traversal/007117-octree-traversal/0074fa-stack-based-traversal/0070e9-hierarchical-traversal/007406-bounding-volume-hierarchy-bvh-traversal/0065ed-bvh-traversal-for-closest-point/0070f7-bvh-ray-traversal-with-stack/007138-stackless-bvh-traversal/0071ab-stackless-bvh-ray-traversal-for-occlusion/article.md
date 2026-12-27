# Stackless BVH Ray Traversal for Occlusion

Also called: IntersectBVHStacklessOcclusion, IntersectScene, Scene Intersection for Occlusion, IntersectSceneOcclusion, Scene Intersection with Occlusion Culling

## Overview
This method performs global scene intersection for occlusion culling by iterating over all scene entities and traversing each entity's Bounding Volume Hierarchy (BVH) to find the closest hit within a maximum distance [S1, unofficial]. It differs from standard closest-point intersection by returning the first valid hit encountered across the entity list, making it suitable for shadow casting or visibility checks where any obstruction blocks the ray [S1, unofficial]. It builds on [Stackless BVH Traversal](22227-stackless-bvh-traversal.md) by incorporating per-entity coordinate space transformations and a global iteration loop [G].

## How it works
### Inputs and Outputs
**Inputs:**
- `RayOrigin`: The starting point of the ray in world space [S1, unofficial].
- `RayDirection`: The direction of the ray in world space [S1, unofficial].
- `u_EntityCount`: The total number of entities in the scene [S1, unofficial].
- `BVHEntities`: An array of entity descriptors, each containing:
  - `NodeOffset`: The starting index of the entity's BVH nodes in the global `BVHNodes` array [S1, unofficial].
  - `NodeCount`: The number of nodes in the entity's BVH subtree [S1, unofficial].
  - `InverseMatrix`: The inverse model matrix of the entity, used to transform the ray into local space [S1, unofficial].
- `BVHNodes`: An array of BVH nodes. Each node contains:
  - `Min`: `vec3` representing the minimum corner of the AABB [S1, unofficial].
  - `Max`: `vec3` representing the maximum corner of the AABB [S1, unofficial].
  - `Min.w`: Packed data for leaf nodes (see Layout) [S1, unofficial].
  - `Max.w`: Packed pointer to the next node in the stackless traversal sequence [S1, unofficial].
- `BVHTris`: An array of triangle descriptors. Each triangle contains:
  - `PackedData`: Indices or packed data to locate vertices [S1, unofficial].
- `BVHVertices`: An array of vertices. Each vertex contains:
  - `PackedData`: `vec4` (normals in xy, UV in w) [S1, unofficial].
  - `Position`: `vec3` [S1, unofficial].
- `TMax`: The maximum distance to consider for intersection (default: $1,000,000.0$) [S1, unofficial].

**Output:**
- `float`: The distance to the closest intersection hit across all entities. Returns $-1.0$ if no hit is found [S1, unofficial].

### Data Structures
**BVH Node Layout:**
- `Min.xyz`: AABB minimum bounds [S1, unofficial].
- `Min.w`: For leaf nodes, packed integer bits: lower 4 bits store triangle count, upper bits store triangle start index [S1, unofficial].
- `Max.xyz`: AABB maximum bounds [S1, unofficial].
- `Max.w`: Packed integer bits representing the pointer to the next node to traverse. If negative, traversal ends [S1, unofficial].

**BVH Triangle Layout:**
- `PackedData`: Used to index into `BVHVertices` [S1, unofficial].

**BVH Vertex Layout:**
- `PackedData.xy`: Normal components [S1, unofficial].
- `PackedData.w`: UV coordinates [S1, unofficial].
- `Position`: Vertex position [S1, unofficial].

### Algorithm Steps
1. **Global Iteration:** Loop through each entity $i$ from $0$ to $u\_EntityCount - 1$ [S1, unofficial].
2. **Ray Transformation:** Transform the ray origin and direction into the local space of the current entity using the entity's `InverseMatrix` [S1, unofficial].
   - $RayOrigin_{local} = \text{vec3}(InverseMatrix \cdot \text{vec4}(RayOrigin_{world}, 1.0))$ [S1, unofficial].
   - $RayDirection_{local} = \text{vec3}(InverseMatrix \cdot \text{vec4}(RayDirection_{world}, 0.0))$ [S1, unofficial].
3. **Local Traversal:** Call the stackless traversal routine for the current entity's BVH subtree using the transformed ray and the entity's `NodeOffset` and `NodeCount` [S1, unofficial].
4. **Hit Check:** If the local traversal returns a distance $T > 0$, return $T$ immediately [S1, unofficial]. This ensures the first entity hit in the iteration order is the result [S1, unofficial].
5. **Completion:** If the loop completes without a hit, return $-1.0$ [S1, unofficial].

### Local Traversal Routine (Stackless)
Given a transformed ray, `NodeStartIndex`, `NodeCount`, and `TMax`:
1. **Initialization:**
   - $Pointer = NodeStartIndex$ [S1, unofficial].
   - $Iterations = 0$ [S1, unofficial].
   - $MaxIterations = 1024$ [S1, unofficial].
   - $ClosestTraversal = -1.0$ [S1, unofficial].
2. **Traversal Loop:** While $Pointer \ge 0$ and $Iterations < MaxIterations$:
   - **Bounds Check:** If $Pointer < NodeStartIndex$ or $Pointer > NodeStartIndex + NodeCount$ or $Pointer < 0$ or $Pointer > u\_TotalNodes$, break [S1, unofficial].
   - **Increment:** $Iterations = Iterations + 1$ [S1, unofficial].
   - **Load Node:** $CurrentNode = BVHNodes[Pointer]$ [S1, unofficial].
   - **AABB Intersection:** Compute $BoxTraversal = \text{RayAABB}(CurrentNode.Min.xyz, CurrentNode.Max.xyz, RayOrigin_{local}, RayDirection_{local}, 0.0001, TMax)$ [S1, unofficial].
     - If $BoxTraversal > 0$ and $BoxTraversal < TMax$:
       - **Leaf Check:** If $CurrentNode$ is a leaf:
         - Extract $Packed = \text{floatBitsToInt}(CurrentNode.Min.w)$ [S1, unofficial].
         - $Length = Packed \ \& \ 0xF$ [S1, unofficial].
         - $StartIdx = Packed \gg 4$ [S1, unofficial].
         - For $Idx$ from $StartIdx$ to $StartIdx + Length - 1$:
           - $Triangle = BVHTris[Idx]$ [S1, unofficial].
           - Extract vertices $A, B, C$ from $BVHVertices$ using $Triangle.PackedData$ and offset $0$ [S1, unofficial].
           - $Intersect = \text{RayTriangle}(RayOrigin_{local}, RayDirection_{local}, A, B, C)$ [S1, unofficial].
           - If $Intersect.x > 0$ and $Intersect.x < TMax$:
             - $TMax = Intersect.x$ [S1, unofficial].
             - $ClosestTraversal = Intersect.x$ [S1, unofficial].
             - Return $ClosestTraversal$ [S1, unofficial].
       - **Internal Node:** If not a leaf, proceed to next node logic [S1, unofficial].
     - **Else:** Skip to next node logic [S1, unofficial].
   - **Next Node:**
     - $NextPointer = \text{floatBitsToInt}(CurrentNode.Max.w)$ [S1, unofficial].
     - If $NextPointer < 0$, break [S1, unofficial].
     - $Pointer = NextPointer + NodeStartIndex$ [S1, unofficial].
3. **Return:** If loop completes without hit, return $-1.0$ [S1, unofficial].

### Pseudocode
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import struct

def float_bits_to_int(val):
    """Converts a float's bit representation to a signed 32-bit integer."""
    return struct.unpack('i', struct.pack('f', val))[0]

def is_leaf_node(node):
    """Checks if a BVH node is a leaf. Assumes a boolean field `is_leaf` exists [G]."""
    return node.is_leaf

def get_vertex(vertices, packed_data, offset):
    """Retrieves a vertex from the vertex array using packed data and an offset [G]."""
    return vertices[packed_data + offset]

def ray_bounds(min_val, max_val, ray_origin, inv_direction, epsilon, t_max):
    """Standard slab-based AABB intersection test."""
    t_min = (min_val - ray_origin) * inv_direction
    t_max_val = (max_val - ray_origin) * inv_direction
    
    t_enter = max(max(t_min.x, t_min.y, t_min.z), epsilon)
    t_exit = min(min(t_max_val.x, t_max_val.y, t_max_val.z), t_max)
    
    if t_enter > t_exit:
        return -1.0
    return t_enter

def ray_triangle(ray_origin, ray_direction, v0, v1, v2):
    """Möller–Trumbore intersection algorithm. Returns vec3(t, u, v) where t is distance, u,v are barycentric coords."""
    edge1 = v1 - v0
    edge2 = v2 - v0
    h = cross(ray_direction, edge2)
    a = dot(edge1, h)
    
    if a > -0.00001 and a < 0.00001:
        return vec3(-1.0, 0.0, 0.0) # Parallel
        
    f = 1.0 / a
    s = ray_origin - v0
    u = f * dot(s, h)
    
    if u < 0.0 or u > 1.0:
        return vec3(-1.0, 0.0, 0.0)
        
    q = cross(s, edge1)
    v = f * dot(ray_direction, q)
    
    if v < 0.0 or u + v > 1.0:
        return vec3(-1.0, 0.0, 0.0)
        
    t = f * dot(edge2, q)
    
    if t > 0.00001:
        return vec3(t, u, v)
        
    return vec3(-1.0, 0.0, 0.0)

def intersect_bvh_stackless_occlusion(ray_origin_world, ray_direction_world, entities, bvh_nodes, bvh_tris, bvh_vertices, t_max):
    """
    Iterates over all entities to find the closest occlusion hit.
    """
    for entity in entities:
        # Transform ray to local space
        inv_matrix = entity.inverse_matrix
        ray_origin_local = vec3(inv_matrix * vec4(ray_origin_world, 1.0))
        ray_direction_local = vec3(inv_matrix * vec4(ray_direction_world, 0.0))
        
        # Perform local traversal
        hit_dist = traverse_bvh_stackless(ray_origin_local, ray_direction_local, entity.node_offset, entity.node_count, bvh_nodes, bvh_tris, bvh_vertices, t_max)
        
        if hit_dist > 0.0:
            return hit_dist
            
    return -1.0

def traverse_bvh_stackless(ray_origin, ray_direction, node_start_index, node_count, bvh_nodes, bvh_tris, bvh_vertices, t_max):
    """
    Stackless traversal of a BVH subtree.
    """
    pointer = node_start_index
    iterations = 0
    max_iterations = 1024
    closest_traversal = -1.0
    
    # Precompute inverse direction for slab test
    inv_direction = vec3(1.0 / ray_direction)
    
    while pointer >= 0 and iterations < max_iterations:
        # Bounds check
        if pointer < node_start_index or pointer > node_start_index + node_count or pointer < 0 or pointer > len(bvh_nodes):
            break
            
        iterations += 1
        current_node = bvh_nodes[pointer]
        
        # Ray-AABB intersection
        box_traversal = ray_bounds(current_node.min.xyz, current_node.max.xyz, ray_origin, inv_direction, 0.0001, t_max)
        
        if box_traversal > 0.0 and box_traversal < t_max:
            # Check if leaf
            if is_leaf_node(current_node):
                packed = float_bits_to_int(current_node.min.w)
                length = packed & 0xF
                start_idx = packed >> 4
                
                for idx in range(start_idx, start_idx + length):
                    triangle = bvh_tris[idx]
                    # Extract vertices A, B, C from bvh_vertices using triangle.packed_data
                    a = get_vertex(bvh_vertices, triangle.packed_data, 0)
                    b = get_vertex(bvh_vertices, triangle.packed_data, 1)
                    c = get_vertex(bvh_vertices, triangle.packed_data, 2)
                    
                    intersect = ray_triangle(ray_origin, ray_direction, a, b, c)
                    
                    if intersect.x > 0.0 and intersect.x < t_max:
                        t_max = intersect.x
                        closest_traversal = intersect.x
                        return closest_traversal
            else:
                # Internal node, continue traversal
                pass
        else:
            # AABB miss, continue traversal
            pass
            
        # Move to next node
        next_pointer = float_bits_to_int(current_node.max.w)
        if next_pointer < 0:
            break
        pointer = next_pointer + node_start_index
        
    return closest_traversal
```

### Parameters
- `MaxIterations`: Maximum number of traversal steps to prevent infinite loops. Value: $1024$ [S1, unofficial].
- `NodeStartIndex`: Base index in `BVHNodes` for the entity's subtree [S1, unofficial].
- `NodeCount`: Number of nodes in the entity's BVH subtree [S1, unofficial].
- `InverseMatrix`: Inverse model matrix of the entity [S1, unofficial].
- `TMax`: Maximum intersection distance. Default: $1,000,000.0$ [S1, unofficial].

### Edge Cases and Pitfalls
- **Invalid Pointer:** The traversal checks if `Pointer` is out of bounds (`NodeStartIndex`, `NodeStartIndex + NodeCount`, or global `u_TotalNodes`) to prevent accessing invalid memory or entering infinite loops [S1, unofficial].
- **Infinite Loop Prevention:** A hard limit of `MaxIterations` ($1024$) is enforced to prevent infinite traversal in case of malformed BVH or logic errors [S1, unofficial].
- **Precision:** A small epsilon ($0.0001$) is used in ray-AABB intersection to avoid self-intersection artifacts [S1, unofficial].
- **Zero Direction Component:** Division by zero in `inv_direction` yields infinity; the slab test correctly handles infinite `t_min`/`t_max` values, but clamping or explicit guards may be required on hardware without robust IEEE-754 support [G].

## Operating characteristics
- **Time Complexity:** $O(N \cdot H)$, where $N$ is the number of entities and $H$ is the average height of the BVH. In the worst case (no culling), it checks all entities [S1, unofficial].
- **Memory Complexity:** $O(1)$ auxiliary space, as it uses a stackless approach [S1, unofficial].
- **Strengths:** No stack allocation required, making it suitable for GPU execution where stack depth is limited. Simple implementation [S1, unofficial].
- **Limitations:** Order-dependent results (first hit wins). Not optimized for finding the *global* closest hit across all entities simultaneously, which may require sorting or parallel reduction [S1, unofficial].
- **When to use:** Occlusion culling, shadow ray casting where any hit is sufficient [S1, unofficial].
- **When not to use:** When the global closest hit is required regardless of entity order, or for high-performance global illumination where all hits are needed [S1, unofficial].

## Background
This method is derived from the `IntersectBVHStacklessOcclusion` implementation found in the `VolumetricDisplay` project [S1, unofficial]. It adapts the stackless BVH traversal technique for scene-level occlusion queries [S1, unofficial].

## Sources
[S1] swr06/VolumetricDisplay, https://github.com/swr06/VolumetricDisplay, fetched 2026-10-26 (unofficial)
