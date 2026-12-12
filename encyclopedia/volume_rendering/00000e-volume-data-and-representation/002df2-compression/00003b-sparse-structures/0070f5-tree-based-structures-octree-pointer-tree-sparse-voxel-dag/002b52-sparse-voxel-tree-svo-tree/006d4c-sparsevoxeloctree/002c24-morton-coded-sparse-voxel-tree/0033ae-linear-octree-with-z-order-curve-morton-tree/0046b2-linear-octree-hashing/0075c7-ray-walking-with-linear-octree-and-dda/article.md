# Ray-walking with Linear-Octree and DDA

Also called: AMR ray-walking, Morton Code DDA

## Overview
This method performs ray traversal on an Adaptive Mesh Refinement (AMR) grid stored in a linear-octree structure, combining DDA stepping with Morton code indexing to locate leaf cells [S1, unofficial]. It solves the problem of efficiently sampling sparse, multi-resolution volumetric data by restricting traversal only to cells actually intersected by the ray, avoiding the overhead of pointer-based tree traversal or uniform grid sampling [S1, unofficial].

## How it works
**Inputs:**
- Ray origin $\mathbf{o}$ and direction $\mathbf{d}$ (normalized).
- Contribution chunk bounding box.
- Linear-octree leaf arrays: three parallel arrays sorted by Morton code containing `morton_code`, `level`, and `value` for each leaf cell [S1, unofficial].

**Outputs:**
- Sequence of intersected leaf cells with their respective path lengths within the ray [S1, unofficial].

**Data Structures:**
The linear-octree stores only leaf cells in compact arrays containing the Morton Code, refinement level, and cell value, sorted by Morton Code to enable array lookup [S1, unofficial]. The Morton Code maps the three-dimensional logical position of each leaf cell onto a one-dimensional key while preserving spatial locality [S1, unofficial].

**Formulas:**
The sources do not provide closed-form equations for Morton encoding, decoding, or cell size derivation [S1, unofficial]. The logical relationships are:
1. **Morton Encoding:** The 3D logical position of a leaf cell is mapped to a 1D Morton code key [S1, unofficial].
2. **Cell Size:** The physical size of a cell is determined by its refinement level [S1, unofficial].
3. **Extent Reconstruction:** The spatial extent of a cell is reconstructed from its Morton Code and refinement level [S1, unofficial].

**Algorithm Steps:**
1. **Chunk Intersection Test:** Confirm that the ray intersects the contribution chunk bounding box [S1, unofficial].
2. **Initialize DDA:** Compute the initial entry point into the chunk and initialize the DDA state [S1, unofficial].
3. **Ray Walking Loop:**
   a. **Position Encoding:** Encode the advanced ray position into a Morton Code [S1, unofficial].
   b. **Leaf Lookup:** Locate the corresponding leaf cell through array lookup (binary search) on the sorted Morton codes [S1, unofficial].
   c. **Extent Reconstruction:** Reconstruct the spatial extent of the cell from its Morton Code and refinement level [S1, unofficial].
   d. **Path Length Calculation:** Compute the intersection segment of the ray within this cell [S1, unofficial].
   e. **Sample Data:** Accumulate the contribution using the cell's value and the computed path length [S1, unofficial].
   f. **Advance Ray:** Advance the ray to the next cell boundary [S1, unofficial].
   g. **Termination:** Repeat until the ray exits the contribution chunk [S1, unofficial].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def interleave_bits(x, y, z):
    # Standard 10-bit Morton code interleaving (supports up to 1024^3 domain)
    m = 0
    for i in range(10):
        m |= ((x >> i) & 1) << (3 * i)
        m |= ((y >> i) & 1) << (3 * i + 1)
        m |= ((z >> i) & 1) << (3 * i + 2)
    return m

def decode_morton(m, max_res):
    x, y, z = 0, 0, 0
    for i in range(10):
        x |= ((m >> (3 * i)) & 1) << i
        y |= ((m >> (3 * i + 1)) & 1) << i
        z |= ((m >> (3 * i + 2)) & 1) << i
    scale = max_res / 1024.0
    return x * scale, y * scale, z * scale

def intersect_bounding_box(origin, direction, bounds):
    t_min, t_max = -float('inf'), float('inf')
    for i in range(3):
        if direction[i] == 0:
            if origin[i] < bounds[i][0] or origin[i] > bounds[i][1]:
                return None
        else:
            t1 = (bounds[i][0] - origin[i]) / direction[i]
            t2 = (bounds[i][1] - origin[i]) / direction[i]
            t_min = max(t_min, min(t1, t2))
            t_max = min(t_max, max(t1, t2))
    if t_min > t_max:
        return None
    return t_min, t_max

def intersect_ray_cell(origin, direction, cell_min, cell_max):
    t_exit = -float('inf')
    for i in range(3):
        if direction[i] == 0:
            continue
        t = (cell_max[i] - origin[i]) / direction[i]
        if direction[i] > 0:
            t_exit = max(t_exit, t)
        else:
            t_exit = min(t_exit, t)
    return t_exit

def binary_search(arr, target):
    lo, hi = 0, len(arr) - 1
    while lo <= hi:
        mid = (lo + hi) // 2
        if arr[mid] == target:
            return mid
        elif arr[mid] < target:
            lo = mid + 1
        else:
            hi = mid - 1
    return -1

def ray_walk_linear_octree(ray_origin, ray_dir, chunk_bounds, leaf_mortons, leaf_levels, leaf_values, max_res=1024):
    bounds = intersect_bounding_box(ray_origin, ray_dir, chunk_bounds)
    if bounds is None:
        return []
    t_min, t_max = bounds
    t = t_min
    results = []
    
    while t <= t_max:
        pos = [ray_origin[i] + ray_dir[i] * t for i in range(3)]
        pos = [max(0.0, min(p, max_res)) for p in pos]
        morton = interleave_bits(int(pos[0]), int(pos[1]), int(pos[2]))
        
        idx = binary_search(leaf_mortons, morton)
        if idx != -1 and leaf_mortons[idx] == morton:
            level = leaf_levels[idx]
            value = leaf_values[idx]
            cell_size = max_res / (2 ** level)
            lx, ly, lz = decode_morton(morton, max_res)
            step = max_res / (2 ** level)
            base_x = (int(lx / step) * step)
            base_y = (int(ly / step) * step)
            base_z = (int(lz / step) * step)
            cell_min = [base_x, base_y, base_z]
            cell_max = [base_x + cell_size, base_y + cell_size, base_z + cell_size]
            
            t_exit = intersect_ray_cell(pos, ray_dir, cell_min, cell_max)
            if t_exit is not None and t_exit > t:
                path_length = (t_exit - t)
                results.append((value, path_length))
                t = t_exit
            else:
                break
        else:
            # Empty region: advance to next potential leaf boundary [G]
            t += max_res / (2 ** 10)
            if t > t_max:
                break
                
    return results
```

**Edge Cases and Pitfalls:**
- **Precision:** Morton code generation and decoding must handle floating-point to integer conversion carefully to avoid off-by-one errors at cell boundaries [G].
- **Empty Regions:** If the ray passes through a region with no leaf nodes, the binary search fails; the algorithm must efficiently skip these regions by advancing to the next known leaf boundary [G].
- **Boundary Conditions:** Rays exactly on cell boundaries may be assigned to multiple cells or none; a consistent tie-breaking rule is required [G].

## Operating characteristics
- **Time Complexity:** $O(k \log n)$ per ray, where $k$ is the number of intersected cells and $n$ is the number of leaf nodes, due to the required binary search for each step [S1, unofficial].
- **Memory Complexity:** $O(n)$, storing only leaf nodes in compact arrays, which significantly reduces memory overhead compared with a fully refined grid or a pointer-based octree [S1, unofficial].
- **Performance:** The traversal automatically takes large steps in coarse regions and small steps in refined regions, improving efficiency in domains with large low-density regions and localized dense structures [S1, unofficial].
- **Strengths:** Low memory overhead, cache-friendly linear storage, and adaptive step sizes that restrict traversal to AMR cells actually intersected by the ray [S1, unofficial].
- **Limitations:** Binary search overhead per step and Morton code computation cost if not optimized [G].

## Background
The method is used in the RAYTHEIA library for high-performance ray-tracing in astronomical simulations [S1, unofficial]. It builds on linear-octree structures introduced by Gargantini (1982) and Frisken & Perry (2002), Morton code indexing by Karras (2012), and the DDA method attributed to Amanatides et al. (1987) [S1, unofficial].

## Sources
[S1] RAYTHEIA: A high-performance ray-tracing algorithm for three-dimensional direction-dependent equations in astronomical simulations, https://arxiv.org/pdf/2605.09882, fetched 2026-10-24 (unofficial)
