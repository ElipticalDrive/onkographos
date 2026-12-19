# GPU Octree Raycasting with Brick Storage

Also called: Goxels Raycasting, Octree Voxel Rendering

## Overview
A raycasting method that traverses an octree structure stored in a GPU buffer to render voxels, handling both solid nodes and leaf nodes containing 8x8x8 voxel bricks using a 3D texture for brick data storage [S1, unofficial]. It differs from standard sparse voxel octree traversal by packing leaf node data into a 3D texture and encoding brick coordinates within the node's color data, allowing for efficient brick-level raymarching [S1, unofficial].

## How it works
**Inputs and Outputs**
*   **Input:** Ray origin $O$, ray direction $D$ (normalized), world bounds, octree node buffer, 3D texture `voxelBlocks` containing 8x8x8 voxel bricks [S1, unofficial].
*   **Output:** Accumulated color and opacity for the pixel [S1, unofficial].

**Data Structures**
The octree is stored as a flat array of `octreeNode` structs in a GPU buffer [S1, unofficial].
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```glsl
struct octreeNode {
    uint childData; // Encodes leaf/solid flags and child offset
    uint colorData; // Encodes color for solids or brick coordinates for leaves
};
```

**Bit Packing in `childData`**
*   `LEAF_MASK` (0x80000000): Indicates leaf node [S1, unofficial].
*   `SOLID_MASK` (0x40000000): Indicates solid node [S1, unofficial].
*   `FINAL_MASK` (0xA0000000): `LEAF_MASK | SOLID_MASK`. If `(childData & FINAL_MASK) == FINAL_MASK`, the node is a leaf or solid [S1, unofficial].
*   `CHILD_MASK` (0x3FFFFFFF): Stores the index of the first child node if not a leaf [S1, unofficial].

**Bit Packing in `colorData` (Leaf Nodes)**
For leaf nodes, `colorData` stores the brick coordinates packed as a `uint` [S1, unofficial].
*   `COORD_MASK` (0x000003FF): Extracts 10-bit coordinates [S1, unofficial].
*   Brick X: Bits 20-29. Calculated as `(loc >> 20) & COORD_MASK` [S1, unofficial].
*   Brick Y: Bits 10-19. Calculated as `(loc >> 10) & COORD_MASK` [S1, unofficial].
*   Brick Z: Bits 0-9. Calculated as `loc & COORD_MASK` [S1, unofficial].

**Voxel Data Storage**
Voxel data is stored in a uniform 3D texture `voxelBlocks` (sampler3D) [S1, unofficial]. Each voxel is a `vec4` (RGBA) [S1, unofficial].

**Parameters**
*   `MAX_DEPTH`: Maximum octree depth allowed, set to 10. If depth exceeds this, treat as leaf/solid [S1, unofficial].
*   `BRICK_SIZE`: Size of voxel bricks, defined as 8 [S1, unofficial].
*   `MAX_STEPS`: Maximum traversal steps, set to 200 [S1, unofficial].

**Algorithm Steps**

1.  **Initialize Ray Traversal:**
    *   Normalize direction $D$.
    *   Compute inverse direction $D_{inv} = 1/D$ [S1, unofficial].
    *   Compute delta $T = |D_{inv}|$.
    *   Determine entry/exit parameters $s_{min}, s_{max}$ based on world bounds and ray origin [S1, unofficial].

2.  **Traverse Octree:**
    *   Initialize current node index to root (0), depth to 0, and bounds ($x_{min}, dim$) to world bounds [S1, unofficial].
    *   Loop with `maxSteps = 200`.
    *   Check if current node is leaf/solid: `if ((nodes[node].childData & FINAL_MASK) == FINAL_MASK)` [S1, unofficial].
        *   If true, process leaf/solid logic (Step 3) [S1, unofficial].
        *   If false, descend to child node (Step 4) [S1, unofficial].

3.  **Leaf/Solid Processing:**
    *   **Solid Node:** If `SOLID_MASK` is set, the node is solid [S1, unofficial]. Add its color to the accumulated color with alpha blending [S1, unofficial].
    *   **Leaf Node:**
        *   Extract brick location from `colorData` [S1, unofficial].
        *   Compute line position in brick coordinates [S1, unofficial].
        *   Raymarch through the 8x8x8 brick using DDA-like stepping [S1, unofficial].
        *   Loop through voxels in the brick using `stepTmax` comparisons to determine which axis to step next [S1, unofficial].
        *   Check voxel alpha; if non-zero, blend color and accumulate alpha [S1, unofficial].
        *   Break if line position goes out of $[0, 8)$ bounds [S1, unofficial].

4.  **Node Descent:**
    *   If not leaf/solid, compute sub-node location: `subNodeLoc = ivec3(floor((pos - xMin) / dim))` [S1, unofficial].
    *   **Edge Case:** If `subNodeLoc` is out of $[0, 1]$, the ray has exited the current node's domain [S1, unofficial].
        *   If `depth == 0`, return accumulated color [S1, unofficial].
        *   Otherwise, reset traversal to root [S1, unofficial].
    *   Compute next node index: `(nodes[node].childData & CHILD_MASK) + (subNodeLoc.x << 2) + (subNodeLoc.y << 1) + subNodeLoc.z` [S1, unofficial].
    *   Increment depth, halve `dim`, update `xMin` [S1, unofficial].

**Pseudocode**

> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def raycast_gpu_octree_brick(ray_origin, ray_dir, world_min, world_max, nodes, voxel_blocks):
    """
    Raycasting algorithm for GPU Octree with Brick Storage.
    """
    MAX_DEPTH = 10
    BRICK_SIZE = 8
    MAX_STEPS = 200
    LEAF_MASK = 0x80000000
    SOLID_MASK = 0x40000000
    FINAL_MASK = 0xA0000000
    CHILD_MASK = 0x3FFFFFFF
    COORD_MASK = 0x000003FF

    dir = normalize(ray_dir)
    d_inv = 1.0 / dir
    delta_t = abs(d_inv)

    t_min = (world_min - ray_origin) * d_inv
    t_max = (world_max - ray_origin) * d_inv
    if t_min.x > t_max.x: t_min.x, t_max.x = t_max.x, t_min.x
    if t_min.y > t_max.y: t_min.y, t_max.y = t_max.y, t_min.y
    if t_min.z > t_max.z: t_min.z, t_max.z = t_max.z, t_min.z

    s_min = max(t_min.x, t_min.y, t_min.z)
    s_max = min(t_max.x, t_max.y, t_max.z)
    if s_min > s_max: return vec4(0.0, 0.0, 0.0, 0.0)

    node_idx = 0
    depth = 0
    x_min = world_min
    dim = world_max - world_min
    t = s_min
    acc_color = vec4(0.0, 0.0, 0.0, 0.0)
    acc_alpha = 0.0

    for step in range(MAX_STEPS):
        if t > s_max: break

        current_node = nodes[node_idx]

        if (current_node.childData & FINAL_MASK) == FINAL_MASK:
            if (current_node.childData & SOLID_MASK) != 0:
                # Solid node: add color with alpha blending
                c = current_node.colorData
                r = ((c >> 24) & 0xFF) / 255.0
                g = ((c >> 16) & 0xFF) / 255.0
                b = ((c >> 8) & 0xFF) / 255.0
                a = ((c >> 0) & 0xFF) / 255.0
                solid_color = vec4(r, g, b, a)
                if solid_color.a > 0.0:
                    acc_color = acc_color + solid_color * (1.0 - acc_alpha)
                    acc_alpha += solid_color.a * (1.0 - acc_alpha)
                if acc_alpha >= 1.0: break
            else:
                # Leaf node: raymarch brick
                brick_x = (current_node.colorData >> 20) & COORD_MASK
                brick_y = (current_node.colorData >> 10) & COORD_MASK
                brick_z = current_node.colorData & COORD_MASK

                brick_origin = vec3(brick_x * BRICK_SIZE, brick_y * BRICK_SIZE, brick_z * BRICK_SIZE)
                brick_ray_origin = ray_origin - brick_origin
                brick_ray_dir = dir

                # DDA inside brick
                brick_pos = vec3(0.0, 0.0, 0.0)
                brick_step = vec3(1.0, 1.0, 1.0)
                brick_tmax = vec3(0.0, 0.0, 0.0)
                brick_delta_t = vec3(1.0 / BRICK_SIZE) * delta_t

                for axis in range(3):
                    if brick_ray_dir[axis] > 0.0:
                        brick_step[axis] = 1.0
                        brick_tmax[axis] = (1.0 - brick_pos[axis]) * brick_delta_t[axis]
                    else:
                        brick_step[axis] = -1.0
                        brick_tmax[axis] = (0.0 - brick_pos[axis]) * brick_delta_t[axis]

                while 0.0 <= brick_pos.x < BRICK_SIZE and \
                      0.0 <= brick_pos.y < BRICK_SIZE and \
                      0.0 <= brick_pos.z < BRICK_SIZE:
                    idx = ivec3(int(brick_pos.x), int(brick_pos.y), int(brick_pos.z))
                    if 0 <= idx.x < BRICK_SIZE and 0 <= idx.y < BRICK_SIZE and 0 <= idx.z < BRICK_SIZE:
                        voxel = texture(voxel_blocks, brick_pos / BRICK_SIZE)
                        if voxel.a > 0.0:
                            acc_color = acc_color + voxel * (1.0 - acc_alpha)
                            acc_alpha += voxel.a * (1.0 - acc_alpha)
                        if acc_alpha >= 1.0: break

                    if brick_tmax.x < brick_tmax.y:
                        if brick_tmax.x < brick_tmax.z:
                            brick_tmax.x += brick_delta_t.x
                            brick_pos.x += brick_step.x
                        else:
                            brick_tmax.z += brick_delta_t.z
                            brick_pos.z += brick_step.z
                    else:
                        if brick_tmax.y < brick_tmax.z:
                            brick_tmax.y += brick_delta_t.y
                            brick_pos.y += brick_step.y
                        else:
                            brick_tmax.z += brick_delta_t.z
                            brick_pos.z += brick_step.z
                if acc_alpha >= 1.0: break
        else:
            # Descent
            pos = ray_origin + t * dir
            subNodeLoc = ivec3(floor((pos - x_min) / dim))

            if subNodeLoc.x < 0 or subNodeLoc.x > 1 or subNodeLoc.y < 0 or subNodeLoc.y > 1 or subNodeLoc.z < 0 or subNodeLoc.z > 1:
                if depth == 0:
                    break
                else:
                    node_idx = 0
                    depth = 0
                    x_min = world_min
                    dim = world_max - world_min
                    continue

            child_offset = current_node.childData & CHILD_MASK
            nextNode = child_offset + (subNodeLoc.x << 2) + (subNodeLoc.y << 1) + subNodeLoc.z

            node_idx = nextNode
            depth += 1
            dim /= 2.0
            x_min = x_min + subNodeLoc * dim
            t = max(t, s_min)

    return vec4(acc_color, acc_alpha)
```

## Operating characteristics
*   **Time Complexity:** Depends on the depth of the octree and the number of non-empty bricks traversed. The traversal is stackless, reducing overhead [S1, unofficial].
*   **Memory Complexity:** The octree is stored in a flat array, and voxel data is in a 3D texture. The memory usage is proportional to the number of nodes and the size of the voxel texture [S1, unofficial].
*   **Strengths:** Efficient traversal without a stack, efficient storage of leaf node data in a 3D texture [S1, unofficial].
*   **Limitations:** The method relies on a specific bit-packing scheme and assumes a fixed brick size. The handling of solid nodes and color extraction is not fully detailed in the sources [S1, unofficial].

## Background
The method is described in the "goxels" project by Dylan Swiggett [S1, unofficial]. It is an implementation of GPU-based octree raycasting with brick storage [S1, unofficial].

## Sources
[S1] dylanswiggett/goxels, https://github.com/dylanswiggett/goxels, fetched 2026-10-26 (unofficial)
