# N^3 Tree with Node/Brick Pools

Also called: Crassin et al. method, Engel/Reichl method

## Overview
This method accelerates sparse voxel traversal by decoupling the tree structure from the voxel data, storing them in separate memory pools [S1]. Unlike [N^3 Tree](5193-n3-tree.md), which discusses the general N^3 structure, this method specifically implements the node/brick pool architecture introduced by Crassin et al. [S1].

## How it works
**Inputs:** Ray origin $\mathbf{o}$, ray direction $\mathbf{d}$, N^3 tree root pointer, node pool, brick pool [S1].
**Outputs:** Transmittance and color accumulation along the ray [G].

**Data Structures:**
1. **Node Pool:** An array of node entries [S1]. Each entry contains:
   * `child_ptr`: A single pointer to a contiguous block of $N^3$ child node indices (or null if leaf) [S1].
   * `brick_ptr`: A pointer to the voxel data (brick) in the Brick Pool [S1].
2. **Brick Pool:** An array of voxel data blocks [S1]. Each block stores the volumetric data for a leaf node [S1].
3. **Ray State:** Current position, step size, accumulated transmittance/color [G].

**Algorithm:**
The traversal uses an adapted kd-restart algorithm [S1]. The key optimization is that all $N^3$ children are stored contiguously, allowing a single pointer dereference to access the child block [S1].

1. **Initialize:** Start at the root node. Compute ray direction length $\|\mathbf{d}\|$ and step size $\Delta t = \text{brick\_size} / \|\mathbf{d}\|$ to ensure uniform traversal distance in world units [G].
2. **Traverse:**
   a. Compute current position $\mathbf{p}(t) = \mathbf{o} + t \cdot \mathbf{d}$.
   b. If the current node is a leaf (`child_ptr` is null):
      i. Sample the voxel data at `brick_ptr` using $\mathbf{p}(t)$ [G].
      ii. Compute local alpha $\alpha_{\text{local}} = 1 - e^{-\rho \cdot \Delta t}$ and update accumulation using front-to-back compositing [G].
      iii. Advance ray parameter $t \leftarrow t + \Delta t$.
   c. If the current node is internal:
      i. Dereference `child_ptr` to get the block of $N^3$ child indices [S1].
      ii. Determine which child contains $\mathbf{p}(t)$ by computing local brick coordinates and mapping them to a child index [G].
      iii. Update current node to the selected child.
3. **Terminate:** When ray exits the volume ($t \ge t_{\text{max}}$) or accumulated alpha reaches 1.0 [G].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import math

def traverse_ray(ray_origin, ray_direction, root_node_idx, node_pool, brick_pool, brick_size, t_max):
    # Fix unit bug: step must be in parameter space, normalized by direction length
    d_len = math.sqrt(ray_direction[0]**2 + ray_direction[1]**2 + ray_direction[2]**2)
    step = brick_size / d_len

    t = 0.0
    alpha = 0.0
    color = (0.0, 0.0, 0.0)
    current_node_idx = root_node_idx

    while t < t_max and alpha < 1.0:
        pos = (ray_origin[0] + ray_direction[0] * t,
               ray_origin[1] + ray_direction[1] * t,
               ray_origin[2] + ray_direction[2] * t)

        node = node_pool[current_node_idx]

        if node.child_ptr is None:
            # Leaf node: sample brick
            brick_data = brick_pool[node.brick_ptr]
            density = sample_voxel(brick_data, pos)
            alpha_local = 1.0 - math.exp(-density * step)

            # Front-to-back compositing [G]
            color = (color[0] + (1.0 - alpha) * alpha_local * sample_color(brick_data, pos)[0],
                     color[1] + (1.0 - alpha) * alpha_local * sample_color(brick_data, pos)[1],
                     color[2] + (1.0 - alpha) * alpha_local * sample_color(brick_data, pos)[2])
            alpha += (1.0 - alpha) * alpha_local

            if alpha >= 1.0:
                break
            t += step
        else:
            # Internal node: find child
            child_block = node_pool[node.child_ptr]
            child_idx = find_child_index(child_block, pos, brick_size)
            current_node_idx = child_block[child_idx]

    return color, alpha

def find_child_index(child_block, pos, brick_size):
    # Compute local coordinates within the brick [G]
    local_x = math.fmod(pos[0], brick_size) / brick_size
    local_y = math.fmod(pos[1], brick_size) / brick_size
    local_z = math.fmod(pos[2], brick_size) / brick_size
    # Map to child index for N=2 (octree) [G]
    return int(local_x < 0.5) + 2 * int(local_y < 0.5) + 4 * int(local_z < 0.5)

def sample_voxel(brick_data, pos):
    # Standard trilinear interpolation or density extraction [G]
    return brick_data[0]

def sample_color(brick_data, pos):
    # Standard trilinear interpolation [G]
    return (brick_data[1], brick_data[2], brick_data[3])
```

**Edge Cases:**
* **Precision:** Floating-point errors in ray position calculation can cause incorrect child selection; use epsilon guards [G].
* **Boundaries:** Ensure ray exit detection is robust to avoid out-of-bounds memory access [G].

## Subtopics

### [N^3-Tree with Mipmapped Bricks](22989-n-3-tree-with-mipmapped-bricks.md)
This method renders large volumetric datasets by combining an adaptive $N^3$-tree (a generalized octree) with mipmapped 3D texture bricks, enabling high-quality filtering and efficient GPU traversal.

## Operating characteristics
* **Memory:** Significantly reduced compared to storing 8 child pointers and 6 neighbor pointers per node, as only one child pointer and one brick pointer are stored [S1].
* **Performance:** Efficient for sparse data where many nodes are leaves, with low traversal overhead due to simple pointer chasing [S1].

## Background
Introduced by Crassin et al. in [CN09, CNLE09], this method was designed to handle large-scale volumetric datasets on GPUs [S1]. Engel [Eng11] and Reichl et al. [RTW13] adopted and refined this structure [S1].

## Sources
[S1] State-of-the-Art in GPU-Based Large-Scale Volume Visualization, https://vcg.seas.harvard.edu/publications/20150513-stateof-the-art-in-gpu-based-large-scale-volume-visualization/paper, fetched 2026-10-24
