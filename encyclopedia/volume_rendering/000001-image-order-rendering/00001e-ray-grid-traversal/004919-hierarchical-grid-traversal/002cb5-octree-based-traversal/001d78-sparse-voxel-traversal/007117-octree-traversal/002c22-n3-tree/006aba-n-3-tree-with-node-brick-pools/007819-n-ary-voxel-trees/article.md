# N-ary Voxel Trees
## Overview
N-ary Voxel Trees are an acceleration structure for volume rendering that combines the storage efficiency of sparse voxel octrees with the traversal efficiency of uniform grids [S1, unofficial]. Unlike standard sparse voxel octrees that traverse every node individually via ray-box intersection, this method traverses leaf nodes (and optionally internal nodes) using a DDA algorithm, reducing traversal overhead for dense regions [S1, unofficial].
## How it works
### Inputs and Outputs
**Inputs:** ray origin $\mathbf{o}$, ray direction $\mathbf{d}$, and the N-ary voxel tree structure [G].
**Outputs:** accumulated color and opacity for the ray [G].

### Data Structures
The tree uses a hierarchical format where node branching factors vary by level [S1, unofficial]. A common configuration is the $<5,4,3>$ format [S1, unofficial]:
- **Root node:** a uniform grid of pointers to nodes of the highest level [S1, unofficial].
- **Highest level nodes:** each node has $(2^5)^3 = 32^3$ children [S1, unofficial].
- **Intermediate level nodes:** each node has $(2^4)^3 = 16^3$ children [S1, unofficial].
- **Leaf nodes:** each leaf stores a brick of $(2^3)^3 = 8^3$ voxels [S1, unofficial].

Internal nodes may alternatively be stored as bricks of $N^3$ instead of the standard $2^3$ octree structure [S1, unofficial].

### Algorithm Steps
1. **Initialize Traversal:** Start at the root uniform grid [S1, unofficial].
2. **Root Traversal:** Use a DDA algorithm to traverse the root uniform grid to find the first non-empty node at the highest level [S1, unofficial].
3. **Internal Traversal:** If internal nodes are standard octree nodes, use a standard sparse voxel traversal algorithm; if internal nodes are stored as $N^3$ bricks, use DDA to traverse nodes at every level [S1, unofficial].
4. **Leaf Traversal:** Once a leaf brick is reached, use DDA to step through the voxels within that brick [S1, unofficial].
5. **Sampling:** Sample voxel data within the brick and accumulate color/opacity according to the volume rendering equation [G].
6. **Continue:** Proceed to the next leaf or node as determined by the traversal logic until the ray exits the volume or is fully opaque [G].

### Pseudocode
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def traverse_nary_voxel_tree(ray_origin, ray_direction, root_grid, leaf_brick):
    """
    ray_origin: list of 3 floats
    ray_direction: list of 3 floats
    root_grid: dict with 'size' (list of 3 ints), 'cell_size' (float), 'world_origin' (list of 3 floats)
    leaf_brick: dict with 'size' (list of 3 ints), 'cell_size' (float), 'world_origin' (list of 3 floats)
    """
    def dda_uniform_grid(origin, direction, grid_size, cell_size):
        inv_dir = [1.0 / d if d != 0.0 else float('inf') for d in direction]
        start = [origin[i] / cell_size for i in range(3)]
        current = [int(start[i]) for i in range(3)]
        if not all(0 <= current[i] < grid_size[i] for i in range(3)):
            return []
        t_max = [0.0, 0.0, 0.0]
        step = [0, 0, 0]
        for i in range(3):
            if direction[i] > 0:
                t_max[i] = (current[i] + 1.0 - start[i]) * cell_size / direction[i]
                step[i] = 1
            elif direction[i] < 0:
                t_max[i] = (current[i] - start[i]) * cell_size / direction[i]
                step[i] = -1
            else:
                t_max[i] = float('inf')
                step[i] = 0
        visited = []
        t = 0.0
        while t <= float('inf'):
            visited.append(tuple(current))
            if t_max[0] < t_max[1]:
                if t_max[0] < t_max[2]:
                    t = t_max[0]; current[0] += step[0]
                else:
                    t = t_max[2]; current[2] += step[2]
            else:
                if t_max[1] < t_max[2]:
                    t = t_max[1]; current[1] += step[1]
                else:
                    t = t_max[2]; current[2] += step[2]
            if not all(0 <= current[i] < grid_size[i] for i in range(3)):
                break
        return visited

    # 1. Traverse root uniform grid
    root_cells = dda_uniform_grid(ray_origin, ray_direction, root_grid['size'], root_grid['cell_size'])
    if not root_cells:
        return [0.0, 0.0, 0.0, 0.0]

    # 2. Traverse leaf brick using DDA
    local_origin = [(ray_origin[i] - leaf_brick['world_origin'][i]) / leaf_brick['cell_size'] for i in range(3)]
    leaf_cells = dda_uniform_grid(local_origin, ray_direction, leaf_brick['size'], leaf_brick['cell_size'])
    
    # 3. Sample and accumulate
    color = [0.0, 0.0, 0.0]
    alpha = 0.0
    for idx in leaf_cells:
        # Sample voxel data at idx within leaf_brick
        # Accumulate color/opacity according to volume rendering equation [G]
        pass
    return color + [alpha]
```

### Parameters and Edge Cases
- **$N$:** The branching factor varies by level ($2^5, 2^4, 2^3$ in the $<5,4,3>$ format) [S1, unofficial].
- **Precision:** DDA traversal requires careful handling of floating-point precision to avoid missing voxels or double-sampling at brick boundaries [G].
- **Degenerate Directions:** Zero direction components are handled by setting the corresponding $t_{\text{max}}$ to infinity and step to zero, preventing infinite loops while correctly advancing along non-zero axes [G].

## Operating characteristics
- **Time Complexity:** Traversal time is proportional to the number of cells visited, which is reduced compared to per-node traversal due to DDA batching [G].
- **Memory Complexity:** More compact than a full octree for dense regions because leaf nodes store voxel bricks rather than individual pointers to children [S1, unofficial].
- **Strengths:** Faster traversal for dense volumes due to DDA on leaves; reduced pointer overhead [S1, unofficial].
- **Limitations:** Fixed brick size at leaves may waste space in extremely sparse regions [G].

## Background
The concept is discussed in the context of improving acceleration structures for volumetric ray tracing [S1, unofficial]. It references Gigavoxels [Cra+09] for the leaf brick storage and VDB/GVDB [Mus13, Hoe16] for the hierarchical $<5,4,3>$ format [S1, unofficial].
## Sources
[S1] Volumetric Ray Tracing with Vulkan, https://theses.liacs.nl/pdf/2018-2019-VoetterRF.pdf, fetched 2026-10-25 (unofficial)
