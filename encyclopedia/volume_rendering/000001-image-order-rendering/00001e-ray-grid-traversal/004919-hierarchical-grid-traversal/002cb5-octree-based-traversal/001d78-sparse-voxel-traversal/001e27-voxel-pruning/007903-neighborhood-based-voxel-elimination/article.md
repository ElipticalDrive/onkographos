# Neighborhood-based Voxel Elimination

Also called: Direct neighbor elimination, Local neighborhood elimination

## Overview
Neighborhood-based Voxel Elimination is a preprocessing technique that identifies and discards voxels that do not contribute to the Maximum Intensity Projection (MIP) by examining their direct 26 neighbors [S1, unofficial]. It distinguishes itself from sibling methods by relying solely on local spatial relationships and scalar data values rather than importance scores or compression metrics, effectively removing voxels that are geometrically occluded by higher-valued neighbors from all viewing directions [S1, unofficial].

## How it works
**Inputs and Outputs:**
- Input: A 3D volume grid where each voxel $V$ has a scalar data value $d(V)$ [S1, unofficial].
- Output: A set of voxel coordinates marked for removal [S1, unofficial].

**Data Structures:**
- The volume is stored as a 3D array [S1, unofficial].
- Each voxel $V$ is identified by coordinates $(x, y, z)$ [G].
- The 26 direct neighbors $W_i$ of $V$ are the voxels sharing a face, edge, or corner with $V$ (excluding $V$ itself) [S1, unofficial].

**Algorithm Steps:**
1. **Tolerance Application:** For each voxel $V$, compute an effective threshold $T(V) = d(V) - \varepsilon$, where $\varepsilon$ is a user-specified tolerance [S1, unofficial]. This artificially lowers the value of $V$ to compensate for noise in the data and increase the number of rejected voxels [S1, unofficial].
2. **Neighbor Inspection:** For each voxel $V$, iterate through all 26 direct neighbors $W_i$ [S1, unofficial].
3. **Primary Occlusion Test:** Check if all neighbors $W_i$ satisfy $d(W_i) \geq T(V)$ [S1, unofficial]. If true, $V$ is discarded because all rays passing through $V$ and any neighbor $W_i$ will encounter a value at least $d(W_i)$ either before or after $V$, meaning $V$ cannot be the maximum [S1, unofficial].
4. **Secondary Occlusion Test:** If there exists at least one neighbor $W_k$ such that $d(W_k) < T(V)$, $V$ might still be irrelevant if all rays through $W_k$ and $V$ are blocked by another neighbor $W_j$ with $d(W_j) \geq T(V)$ [S1, unofficial]. Specifically, if for every neighbor $W_i$ with $d(W_i) < T(V)$, there exists a neighbor $W_j$ ($j \neq i$) with $d(W_j) \geq T(V)$, then $V$ has no influence on rays through $W_i$ [S1, unofficial].
5. **Recursive Propagation (Full Optimization):** To handle deeper occlusions, values of voxels scheduled for removal are replaced by the minimum of their obscuring values (which is $\geq$ their original value) to avoid unnecessary recursive checks [S1, unofficial]. This allows tracking ray bundles from direct neighbors outward [S1, unofficial]. If a ray bundle hits a voxel $U$ with $d(U) \geq T(V)$, tracking stops for that bundle as $V$ is irrelevant [S1, unofficial]. If $d(U) < T(V)$, the bundle is split and tracked in a subset of the neighbors of $U$ [S1, unofficial].
6. **Removal:** Voxels satisfying the conditions are removed from the grid [S1, unofficial].

**Parameters:**
- $\varepsilon$: Tolerance value. Typical values are not explicitly given as a range, but $\varepsilon=0\%$ (relative) is mentioned as a baseline [S1, unofficial].

**Edge Cases and Pitfalls:**
- **Recursive Inefficiency:** Full recursive checks can be computationally expensive [S1, unofficial]. Replacing removed voxel values with obscuring values mitigates this by preventing redundant checks [S1, unofficial].
- **Boundary Conditions:** Voxels on the volume boundary have fewer than 26 neighbors [G]. The logic must account for missing neighbors by treating them as outside the volume [G].
- **Precision:** Floating-point comparisons use the tolerance $\varepsilon$ to compensate for noise in the data and increase rejection rates [S1, unofficial].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def neighborhood_based_elimination(volume, epsilon=0.0, max_recursion_depth=10):
    """
    volume: 3D array of voxel values d(V)
    epsilon: tolerance value
    max_recursion_depth: maximum depth for recursive checks (0 for fast, non-recursive)
    """
    dims = volume.shape
    to_remove = set()
    grid = volume.copy()

    def get_neighbors(x, y, z):
        neighbors = []
        for dx in (-1, 0, 1):
            for dy in (-1, 0, 1):
                for dz in (-1, 0, 1):
                    if dx == 0 and dy == 0 and dz == 0:
                        continue
                    nx, ny, nz = x + dx, y + dy, z + dz
                    if 0 <= nx < dims[0] and 0 <= ny < dims[1] and 0 <= nz < dims[2]:
                        neighbors.append((nx, ny, nz))
        return neighbors

    # Pass 1: Fast optimization (direct neighbors only)
    for x in range(dims[0]):
        for y in range(dims[1]):
            for z in range(dims[2]):
                v_val = grid[x, y, z]
                threshold = v_val - epsilon
                neighbors = get_neighbors(x, y, z)
                if not neighbors:
                    continue

                # Test 1: All neighbors >= threshold
                if all(grid[nx, ny, nz] >= threshold for nx, ny, nz in neighbors):
                    to_remove.add((x, y, z))
                    continue

                # Test 2: Some neighbors < threshold, but all rays blocked by other neighbors
                all_blocked = True
                for nx, ny, nz in neighbors:
                    if grid[nx, ny, nz] < threshold:
                        if not any(grid[n2x, n2y, n2z] >= threshold for n2x, n2y, n2z in neighbors if (n2x, n2y, n2z) != (nx, ny, nz)):
                            all_blocked = False
                            break
                if all_blocked:
                    to_remove.add((x, y, z))

    # Pass 2: Recursive propagation (Full optimization)
    if max_recursion_depth > 0:
        queue = list(to_remove)
        for depth in range(max_recursion_depth):
            next_queue = []
            for x, y, z in queue:
                v_val = grid[x, y, z]
                threshold = v_val - epsilon
                neighbors = get_neighbors(x, y, z)
                obscuring = [grid[nx, ny, nz] for nx, ny, nz in neighbors if grid[nx, ny, nz] >= threshold]
                if obscuring:
                    grid[x, y, z] = min(obscuring)
                    for nx, ny, nz in neighbors:
                        if (nx, ny, nz) not in to_remove:
                            n_val = grid[nx, ny, nz]
                            n_threshold = n_val - epsilon
                            n_neighbors = get_neighbors(nx, ny, nz)
                            if all(grid[ox, oy, oz] >= n_threshold for ox, oy, oz in n_neighbors if (ox, oy, oz) != (nx, ny, nz)):
                                to_remove.add((nx, ny, nz))
                                next_queue.append((nx, ny, nz))
            queue = next_queue
            if not queue:
                break

    return to_remove
```

## Subtopics

### [Shadow Sweep Elimination](24117-shadow-sweep-elimination.md)
Shadow Sweep Elimination is a view-dependent preprocessing technique that subdivides viewing directions into disjoint view-sets to minimize voxel dependencies and remove voxels hidden by local maxima for specific viewing angles. It sets itself apart from its sibling [Neighborhood-based Voxel Elimination](1693-neighborhood-based-voxel-elimination.md) by trading increased memory usage (storing multiple view-dependent subsets) for significantly higher voxel removal rates, discarding approximately three-quarters of voxels per view-set.

## Operating characteristics
- **Time Complexity:** The fast optimization (direct neighbors only) is $O(N)$ where $N$ is the number of voxels, as it checks 26 neighbors per voxel [S1, unofficial]. The full optimization with recursion up to 10 voxels is significantly slower [S1, unofficial].
- **Memory Complexity:** $O(N)$ for storing the volume and the set of voxels to remove [G]. Shadow Sweep Elimination uses more memory for view-dependent subsets [S1, unofficial].
- **Measured Performance:** On a PII/450 PC, Fast optimization with $\varepsilon=0\%$ removes 25-33% of voxels in 5-10 seconds [S1, unofficial]. Full optimization removes 46-58% in 208-562 seconds [S1, unofficial].
- **Strengths:** Simple to implement, effective at removing non-contributing voxels without complex importance scoring, reduces rendering time by eliminating unnecessary ray steps [S1, unofficial].
- **Limitations:** Recursive checks are expensive, view-independent (may not remove as many voxels as view-dependent methods like Shadow Sweep), sensitive to noise (mitigated by $\varepsilon$) [S1, unofficial].
- **When to use:** When preparing data for low-end hardware or network viewing, where preprocessing time is acceptable for rendering speed gains [S1, unofficial].
- **When not to use:** When real-time preprocessing is required, or when view-dependent optimization is needed for maximum reduction [S1, unofficial].

## Background
Developed for preprocessing volumes to enable real-time rendering on low-end hardware, as described in [S1, unofficial]. The method exploits the observation that a significant portion of voxels in medical and scientific datasets do not contribute to the MIP image due to occlusion by higher-valued neighbors [S1, unofficial].

## Sources
[S1] Real-Time Volume Visualization on Low-End Hardware, https://doi.org/10.2312/diss.20018143, fetched 2026-10-26 (unofficial)
