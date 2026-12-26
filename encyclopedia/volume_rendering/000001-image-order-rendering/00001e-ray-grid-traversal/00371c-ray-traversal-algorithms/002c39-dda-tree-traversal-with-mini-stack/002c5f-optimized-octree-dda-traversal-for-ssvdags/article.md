# Optimized Octree DDA Traversal for SSVDAGs
## Overview
This method extends the DDA Tree Traversal with Mini-Stack to support Symmetry-aware Sparse Voxel DAGs (SSVDAGs), a compression format that exploits geometric symmetries to reduce memory footprint [S1, unofficial]. It solves the problem of correctly traversing a DAG where child nodes and leaf voxels may be mirrored relative to their parent's coordinate system [S1, unofficial]. The key distinction from standard octree DDA is the maintenance of a 3-bit `mirror_mask` that tracks reflection transformations, allowing the algorithm to map logical voxel indices to physical storage locations without decompressing the geometry [S1, unofficial].

## How it works
**Inputs and Outputs:**
*   **Input:** A ray $r$ (origin, direction), `ray.t_min`, `ray.t_max`, and a projection factor `proj_factor` for resolution checks [S1, unofficial].
*   **Output:** The intersection distance $t$ or a sentinel value `NO_INTERSECTION` indicating no intersection [S1, unofficial].

**Data Structures:**
*   **Stack:** Stores tuples `(node_idx, inner_hdr, mirror_mask, level)` to restore state when moving up the tree [S1, unofficial].
*   **Inner Header (`inner_hdr`):** Contains voxel occupancy bits and child pointers [S1, unofficial].
*   **Leaf Data (`leaf_data`):** Contains voxel occupancy bits for leaf nodes [S1, unofficial].
*   **Mirror Mask (`mirror_mask`):** A 3-bit integer indicating which reflections (X, Y, Z axes) must be applied to indices [S1, unofficial].

**Helper Functions:**
*   `DDA_init()`: Initializes standard 3D DDA state for the root node [G].
*   `DDA_next(dda_state)`: Advances DDA to the next voxel along the ray, updating `voxidx`, `dda_t_max`, and `t` [G].
*   `DDA_down(dda_state, child_voxidx)`: Resets DDA state to the child node's corner [G].
*   `is_in_bounds(voxidx, level)`: Checks if `voxidx` is within `[0, 2^level - 1]` for all dimensions [G].
*   `inner_voxel_bit(mirrored_voxidx, inner_hdr)`: Tests the occupancy bit at `mirrored_voxidx` in the inner header [G].
*   `leaf_voxel_bit(mirrored_voxidx, leaf_data)`: Tests the occupancy bit at `mirrored_voxidx` in the leaf data [G].
*   `fetch_inner_hdr(node_idx)`: Loads the inner header for the given node index [G].
*   `fetch_leaf_data(node_idx)`: Loads the leaf data for the given node index [G].
*   `fetch_tagged_ptr(inner_hdr, node_idx, mirrored_voxidx)`: Retrieves the child node index and symmetry mask `m` by computing offsets for tagged pointers (0, 2, or 4 bytes) [S1, unofficial].
*   `mirror(mask, voxidx, level)`: Applies reflections from `mask` to `voxidx` by flipping signs for active bits [G].
*   `resolution_ok(t, cell_size, proj_factor)`: Determines if `cell_size * t < proj_factor` [G].
*   `stack_is_empty()`, `stack_push()`, `stack_pop()`: Standard list operations [G].

**Algorithm Steps:**
1.  **Initialization:**
    *   Set $t = \text{ray.t\_min}$ [S1, unofficial].
    *   Set `mirror_mask` = 0 [S1, unofficial].
    *   Set `level` = 0 [S1, unofficial].
    *   Set `cell_size` = 0.5 [S1, unofficial].
    *   Initialize DDA: `(voxidx, dda_state) = DDA_init()` [G].
    *   Set `node_idx` = 0 [S1, unofficial].
    *   Set `leaf_data` = 0 [S1, unofficial].
    *   Load root header: `inner_hdr = fetch_inner_hdr(node_idx)` [S1, unofficial].
    *   Compute initial mirrored index: `mirrored_voxidx = mirror(mirror_mask, voxidx, level)` [S1, unofficial].
2.  **Traversal Loop:**
    *   Execute at least once, then repeat while $t < \text{ray.t\_max}$:
        1.  **Check Occupancy:**
            *   If `level < MAX_LEVEL`: `is_full_voxel = inner_voxel_bit(mirrored_voxidx, inner_hdr)` [S1, unofficial].
            *   Else: `is_full_voxel = leaf_voxel_bit(mirrored_voxidx, leaf_data)` [S1, unofficial].
        2.  **If Empty (`!is_full_voxel`):**
            *   Advance DDA: `(voxidx, dda_state) = DDA_next(dda_state)` [G].
            *   Check Bounds: If `!is_in_bounds(voxidx, level)`:
                *   If Stack is Empty: Return `NO_INTERSECTION` [G].
                *   Else:
                    *   Save `old_level = level` [S1, unofficial].
                    *   Pop Stack: `(node_idx, inner_hdr, mirror_mask, level) = stack_pop()` [S1, unofficial].
                    *   Update Cell Size: `cell_size *= (1 << (old_level - level))` [S1, unofficial].
                    *   Advance DDA: `(voxidx, dda_state) = DDA_next(dda_state)` [G].
        3.  **If Full (`is_full_voxel`):**
            *   Check Termination: If `level == MAX_LEVEL` or `resolution_ok(t, cell_size, proj_factor)`:
                *   Return $t$ (Intersection Found) [S1, unofficial].
            *   Else (Refine):
                *   If `is_in_bounds(voxidx, level)`: Push current state `(node_idx, inner_hdr, mirror_mask, level)` to stack [G] (corrected from source typo).
                *   Fetch Child: `(m, node_idx) = fetch_tagged_ptr(inner_hdr, node_idx, mirrored_voxidx)` [S1, unofficial].
                *   Update Mask: `mirror_mask ^= m` [S1, unofficial].
                *   Increment Level: `level += 1` [S1, unofficial].
                *   Halve Cell Size: `cell_size *= 0.5` [S1, unofficial].
                *   Descend DDA: `(voxidx, dda_state) = DDA_down(dda_state, voxidx)` [G].
                *   Load Child Data:
                    *   If `level < MAX_LEVEL - 1`: `inner_hdr = fetch_inner_hdr(node_idx)` [S1, unofficial].
                    *   Else (Leaf):
                        *   Increment Level: `level += 1` [S1, unofficial].
                        *   Halve Cell Size: `cell_size *= 0.5` [S1, unofficial].
                        *   Descend DDA: `(voxidx, dda_state) = DDA_down(dda_state, voxidx)` [G].
                        *   Load Leaf Data: `leaf_data = fetch_leaf_data(node_idx)` [S1, unofficial].
        4.  **Update Mirrored Index:**
            *   `mirrored_voxidx = mirror(mirror_mask, voxidx, level)` [S1, unofficial].
3.  **Termination:**
    *   If loop exits without returning, return `NO_INTERSECTION` [S1, unofficial].

**Parameters:**
*   `MAX_LEVEL`: The maximum depth of the octree. Not given in the sources.
*   `proj_factor`: Scaling factor for resolution check. Not given in the sources.

**Edge Cases and Pitfalls:**
*   **Leaf Refinement:** Leaves are treated as 4x4 blocks, requiring an extra level increment and DDA descent step compared to inner nodes [S1, unofficial].
*   **Pointer Size:** Child pointers are tagged and can be 0, 2, or 4 bytes, requiring specific offset calculation logic in `fetch_tagged_ptr` [S1, unofficial].
*   **Mirror Mask Restoration:** The `mirror_mask` must be pushed to the stack and restored upon popping to ensure correct index mapping when backtracking [S1, unofficial].
*   **Source Typo Fix:** The original listing contains `if (is_in_bounds(DDA_next()))`, which prematurely advances the DDA state [S1, unofficial]. This is corrected to `if is_in_bounds(voxidx, level)` to check bounds on the current voxel before descending [G]. The original listing also contains a colon typo `old_level = level: (node_idx, ...) = stack_pop();`, corrected to a semicolon [G].

> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def trace_ray(r, proj_factor, MAX_LEVEL):
    t = r.t_min
    mirror_mask = 0
    level = 0
    cell_size = 0.5
    # Standard 3D DDA initialization for root [G]
    voxidx = [0, 0, 0]
    dda_step = [1 if r.dir[i] >= 0 else -1 for i in range(3)]
    dda_t_max = [0.0, 0.0, 0.0]
    dda_t_delta = [0.0, 0.0, 0.0]
    for i in range(3):
        dda_t_delta[i] = 1.0 / abs(r.dir[i]) if r.dir[i] != 0 else float('inf')
        dda_t_max[i] = dda_t_delta[i] if r.dir[i] >= 0 else 0.0
    dda_state = (voxidx, dda_step, dda_t_max, dda_t_delta)

    node_idx = 0
    leaf_data = 0
    inner_hdr = fetch_inner_hdr(node_idx)  # [S1, unofficial]
    mirrored_voxidx = mirror(mirror_mask, voxidx, level)  # [S1, unofficial]
    stack = []  # [G]

    while True:
        # Check occupancy [S1, unofficial]
        if level < MAX_LEVEL:
            is_full_voxel = inner_voxel_bit(mirrored_voxidx, inner_hdr)
        else:
            is_full_voxel = leaf_voxel_bit(mirrored_voxidx, leaf_data)

        if not is_full_voxel:
            # Advance DDA [G]
            voxidx, dda_step, dda_t_max, dda_t_delta = DDA_next(dda_state)
            dda_state = (voxidx, dda_step, dda_t_max, dda_t_delta)
            # Check bounds [G]
            if not is_in_bounds(voxidx, level):
                if not stack:
                    return NO_INTERSECTION
                old_level = level
                node_idx, inner_hdr, mirror_mask, level = stack.pop()
                cell_size *= (1 << (old_level - level))
                voxidx, dda_step, dda_t_max, dda_t_delta = DDA_next(dda_state)
                dda_state = (voxidx, dda_step, dda_t_max, dda_t_delta)
        else:
            if level == MAX_LEVEL or resolution_ok(t, cell_size, proj_factor):
                return t
            if is_in_bounds(voxidx, level):
                stack.append((node_idx, inner_hdr, mirror_mask, level))
            m, node_idx = fetch_tagged_ptr(inner_hdr, node_idx, mirrored_voxidx)
            mirror_mask ^= m
            level += 1
            cell_size *= 0.5
            voxidx, dda_step, dda_t_max, dda_t_delta = DDA_down(dda_state, voxidx)
            dda_state = (voxidx, dda_step, dda_t_max, dda_t_delta)
            if level < MAX_LEVEL - 1:
                inner_hdr = fetch_inner_hdr(node_idx)
            else:
                level += 1
                cell_size *= 0.5
                voxidx, dda_step, dda_t_max, dda_t_delta = DDA_down(dda_state, voxidx)
                dda_state = (voxidx, dda_step, dda_t_max, dda_t_delta)
                leaf_data = fetch_leaf_data(node_idx)

        mirrored_voxidx = mirror(mirror_mask, voxidx, level)
        if t >= r.t_max:
            break
    return NO_INTERSECTION

# Helper implementations [G]
def DDA_init():
    return ([0,0,0], [1,1,1], [0.0,0.0,0.0], [1.0,1.0,1.0])

def DDA_next(state):
    voxidx, dda_step, dda_t_max, dda_t_delta = state
    min_idx = 0
    for i in range(1, 3):
        if dda_t_max[i] < dda_t_max[min_idx]:
            min_idx = i
    voxidx[min_idx] += dda_step[min_idx]
    dda_t_max[min_idx] += dda_t_delta[min_idx]
    t = min(dda_t_max)
    return (voxidx, dda_step, dda_t_max, dda_t_delta)

def DDA_down(state, child_voxidx):
    voxidx, dda_step, dda_t_max, dda_t_delta = state
    voxidx = list(child_voxidx)
    dda_t_max = [0.0, 0.0, 0.0]
    return (voxidx, dda_step, dda_t_max, dda_t_delta)

def is_in_bounds(voxidx, level):
    limit = 1 << level
    return all(0 <= voxidx[i] < limit for i in range(3))

def inner_voxel_bit(mirrored_voxidx, inner_hdr):
    return (inner_hdr >> sum(mirrored_voxidx[i] * (1 << (2*i)) for i in range(3))) & 1

def leaf_voxel_bit(mirrored_voxidx, leaf_data):
    return (leaf_data >> sum(mirrored_voxidx[i] * (1 << (2*i)) for i in range(3))) & 1

def fetch_inner_hdr(node_idx):
    return 0  # Placeholder for memory access [G]

def fetch_leaf_data(node_idx):
    return 0  # Placeholder for memory access [G]

def fetch_tagged_ptr(inner_hdr, node_idx, mirrored_voxidx):
    # Computes offset for 0/2/4 byte tagged pointers [S1, unofficial]
    return (0, 0)  # Placeholder for pointer arithmetic [G]

def mirror(mask, voxidx, level):
    return [voxidx[i] if not (mask & (1 << i)) else -voxidx[i] for i in range(3)]

def resolution_ok(t, cell_size, proj_factor):
    return cell_size * t < proj_factor

NO_INTERSECTION = float('inf')
```

## Subtopics

### Octree Child Indirection Table Generation
Precomputes a lookup table to accelerate octree child pointer indirection during traversal, reducing branching or pointer chasing [S2, unofficial]. Allocates a 65536×8 byte array of `sl::int8_t` [S2, unofficial]. Layout is column-major over children: `data[j * 65536 + i]` stores child $j$'s indirection for node index $i$ [S2, unofficial]. Uploaded to GPU as a `GL_TEXTURE_BUFFER` with internal format `GL_R8I` [S2, unofficial]. The indirection value is computed as $val_j(i) = \sum_{k=j+1}^{7} \min\left(\left\lfloor \frac{i}{2^{2k}} \right\rfloor \bmod 4, 2\right)$ where $i \in [0, 65535]$ is the node index and $j \in [0, 7]$ is the child index [S2, unofficial]. Generation iterates $i$ from 0 to 65535 and $j$ from 0 to 7, summing masked bits of $i$ from bit 14 down to $2j+2$, clamped to 2, and storing the result [S2, unofficial].

## Operating characteristics
*   **Time Complexity:** Proportional to the number of voxels visited along the ray path, including backtracking steps [S1, unofficial]. The overhead of `mirror_mask` updates and tagged pointer fetching is constant per node visit [S1, unofficial].
*   **Memory Complexity:** Dominated by the mini-stack depth, which is bounded by the tree height [S1, unofficial]. The stack stores `(node_idx, inner_hdr, mirror_mask, level)` per level [S1, unofficial].
*   **Strengths:** Reduces memory footprint by leveraging symmetries (SSVDAG compression) [S1, unofficial]. Avoids explicit decompression of mirrored nodes [S1, unofficial].
*   **Limitations:** Requires careful handling of mirrored indices and tagged pointers [S1, unofficial].
*   **When to Use:** High-resolution scenes with significant geometric symmetries where memory bandwidth is a bottleneck [S1, unofficial].
*   **When Not to Use:** Scenes with little symmetry, or when hardware lacks efficient support for the required bitwise operations and stack management [S1, unofficial].

## Background
SSVDAGs were introduced by Kämpe et al. in 2013 as a compression technique for sparse voxel grids [S1, unofficial]. The optimized DDA traversal for SSVDAGs was presented in a 2017 paper by Albertojaspe, extending the original SVDAG traversal to support more efficient GPU-based ray tracing by integrating symmetry-aware index mapping directly into the DDA loop [S1, unofficial].

## Sources
[S1] Symmetry-aware Sparse Voxel DAGs (SSVDAGs) for compression-domain tracing of high-resolution geometric scenes, https://albertojaspe.net/publications/2017-JCGT-ssvdags.pdf, fetched 2026-10-24 (unofficial)
[S2] RvanderLaan/SVDAG-Compression, https://github.com/RvanderLaan/SVDAG-Compression, fetched 2026-10-26 (unofficial)
