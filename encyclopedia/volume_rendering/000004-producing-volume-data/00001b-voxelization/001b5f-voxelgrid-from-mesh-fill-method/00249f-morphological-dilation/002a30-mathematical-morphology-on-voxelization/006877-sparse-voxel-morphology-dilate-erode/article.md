# Sparse Voxel Morphology (Dilate/Erode)
Also called: Sparse Voxel Erosion, sparse-cubes binary operations, sparse-cubes erode

## Overview
Sparse Voxel Morphology performs topological dilation and erosion on voxel sets represented as sparse integer coordinate arrays, avoiding dense grid allocation [S1, unofficial]. It solves the problem of efficiently modifying voxel geometry (expanding or shrinking boundaries) for applications like pathfinding, visibility culling, or noise reduction, where memory usage must scale with object size rather than bounding box volume [S1, unofficial]. Unlike dense morphological operations which require allocating memory for the entire bounding box, this method uses sorted-array lookups on packed keys to operate only on occupied voxels [S1, unofficial].

## How it works
**Inputs and Outputs:**
- Input: `voxels`, an $(N, 3)$ integer array of voxel coordinates [S1, unofficial].
- Input: `connectivity`, integer defining neighbor definition (6, 18, or 26) [S1, unofficial].
- Input: `iterations`, integer number of steps ($\ge 0$) [S1, unofficial].
- Output: `result`, an $(M, 3)$ integer array of modified voxel coordinates [S1, unofficial].

**Data Structures:**
- **Packed Key:** A single `int64` value representing a 3D coordinate [S1, unofficial]. The `to_keys` function packs $(x, y, z)$ into a sortable integer, typically by shifting coordinates into distinct bit ranges [G]. The `from_keys` function reverses this [S1, unofficial].
- **Sorted Keys Array:** A 1D array of packed keys, sorted in ascending order, used for efficient binary search (hit testing) [S1, unofficial].

**Connectivity Deltas:**
The set of neighbor offsets $\Delta$ depends on `connectivity` [S1, unofficial]:
- 6-connectivity (faces): $\{(1,0,0), (-1,0,0), (0,1,0), (0,-1,0), (0,0,1), (0,0,-1)\}$ [S1, unofficial].
- 18-connectivity (faces + edges): 6-face deltas + 12 edge deltas (e.g., $(1,1,0)$) [S1, unofficial].
- 26-connectivity (faces + edges + corners): 18-delta + 8 corner deltas (e.g., $(1,1,1)$) [S1, unofficial].

**Algorithm Steps:**

### Dilation
Dilation expands the voxel set by including all neighbors of existing voxels [S1, unofficial].

1. **Key Conversion:** Convert input `voxels` to packed keys. To support multiple iterations, the margin for key generation must account for the maximum displacement [S1, unofficial].
   $$ \text{margin} = \max(1, \text{iterations}) $$
   $$ K_{orig} = \text{to\_keys}(\text{voxels}, \text{margin}) $$
2. **Delta Generation:** Compute the set of connectivity deltas $\Delta$ [S1, unofficial].
3. **Iteration Loop:** For $i$ from 1 to `iterations`:
   a. Initialize $K_{new} = K_{orig}$.
   b. For each delta $d \in \Delta$:
      i. Compute shifted keys: $K_{shifted} = K_{orig} + \text{key\_offset}(d)$ [S1, unofficial].
      ii. Concatenate: $K_{new} = \text{concat}(K_{new}, K_{shifted})$ [S1, unofficial].
   c. Deduplicate and sort: $K_{orig} = \text{unique}(\text{sort}(K_{new}))$ [S1, unofficial].
4. **Result Conversion:** Convert final $K_{orig}$ back to coordinates [S1, unofficial].
   $$ \text{result} = \text{from\_keys}(K_{orig}, \text{shift}, \text{voxels.dtype}) $$

*Formula:*
$$ V_{new} = V_{old} \cup \bigcup_{d \in \Delta} (V_{old} + d) $$

### Erosion
Erosion shrinks the voxel set by removing voxels that have any neighbor in the background [S1, unofficial]. A voxel survives only if all its connectivity neighbors are present in the set [S1, unofficial].

1. **Key Conversion:** Convert input `voxels` to packed keys with a margin of 1 (since erosion checks immediate neighbors) [S1, unofficial].
   $$ K_{orig} = \text{to\_keys}(\text{voxels}, \text{margin}=1) $$
2. **Delta Generation:** Compute connectivity deltas $\Delta$ [S1, unofficial].
3. **Iteration Loop:** For $i$ from 1 to `iterations`:
   a. Initialize boolean mask `keep` of length $|K_{orig}|$ to all `True` [S1, unofficial].
   b. For each delta $d \in \Delta$:
      i. Compute shifted keys: $K_{shifted} = K_{orig} + \text{key\_offset}(d)$ [S1, unofficial].
      ii. Check existence: For each key $k$ in $K_{orig}$, check if $k + \text{key\_offset}(d)$ exists in $K_{orig}$ [S1, unofficial]. This is done via binary search on the sorted $K_{orig}$ array [S1, unofficial].
      iii. Update mask: `keep` = `keep` AND `hit_mask`, where `hit_mask` is true if the neighbor exists [S1, unofficial].
   c. Filter keys: $K_{orig} = K_{orig}[\text{keep}]$ [S1, unofficial].
   d. If $K_{orig}$ is empty, break loop [S1, unofficial].
4. **Result Conversion:** Convert final $K_{orig}$ back to coordinates [S1, unofficial].
   $$ \text{result} = \text{from\_keys}(K_{orig}, \text{shift}, \text{voxels.dtype}) $$

**Pseudocode:**

> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import numpy as np

def to_keys(voxels, margin=1):
    """Pack (N, 3) integer coordinates into sorted int64 keys.
    margin is accepted for API compatibility but does not alter packing."""
    # [G] Standard packing shifts coordinates into 21-bit slots.
    # Assumes coordinates fit in signed 21-bit range after offset.
    offset = 1 << 20
    x = (voxels[:, 0] + offset).astype(np.int64)
    y = (voxels[:, 1] + offset).astype(np.int64)
    z = (voxels[:, 2] + offset).astype(np.int64)
    keys = (x << 42) | (y << 21) | z
    return np.sort(keys)

def from_keys(keys, shift=0, dtype=np.int32):
    """Unpack int64 keys back to (M, 3) coordinates."""
    offset = 1 << 20
    z = (keys & 0x1FFFFF) - offset
    y = ((keys >> 21) & 0x1FFFFF) - offset
    x = ((keys >> 42) & 0x1FFFFF) - offset
    coords = np.empty((len(keys), 3), dtype=dtype)
    coords[:, 0] = x
    coords[:, 1] = y
    coords[:, 2] = z
    return coords

def key_deltas(connectivity):
    """Return list of (dx, dy, dz) tuples for the given connectivity."""
    if connectivity == 6:
        return [(1,0,0), (-1,0,0), (0,1,0), (0,-1,0), (0,0,1), (0,0,-1)]
    elif connectivity == 18:
        base = key_deltas(6)
        edges = [(1,1,0), (1,-1,0), (-1,1,0), (-1,-1,0),
                 (1,0,1), (1,0,-1), (-1,0,1), (-1,0,-1),
                 (0,1,1), (0,1,-1), (0,-1,1), (0,-1,-1)]
        return base + edges
    elif connectivity == 26:
        base = key_deltas(18)
        corners = [(1,1,1), (1,1,-1), (1,-1,1), (1,-1,-1),
                   (-1,1,1), (-1,1,-1), (-1,-1,1), (-1,-1,-1)]
        return base + corners
    else:
        raise ValueError("Connectivity must be 6, 18, or 26")

def key_offset(delta):
    """Convert a (dx, dy, dz) delta to an int64 offset matching to_keys packing."""
    dx, dy, dz = delta
    offset = 1 << 20
    x = (dx + offset).astype(np.int64)
    y = (dy + offset).astype(np.int64)
    z = (dz + offset).astype(np.int64)
    return (x << 42) | (y << 21) | z

def sorted_hit(queries, sorted_array):
    """Check which elements in queries exist in sorted_array. Returns boolean array."""
    idx = np.searchsorted(sorted_array, queries)
    hits = np.zeros(len(queries), dtype=bool)
    valid = (idx < len(sorted_array))
    hits[valid] = sorted_array[idx[valid]] == queries[valid]
    return hits

def sparse_dilate(voxels, connectivity=6, iterations=1):
    if iterations == 0:
        return voxels
    margin = max(1, iterations)
    keys = to_keys(voxels, margin)
    deltas = key_deltas(connectivity)
    for _ in range(iterations):
        new_keys = keys.copy()
        for d in deltas:
            offset = key_offset(d)
            shifted = keys + offset
            new_keys = np.concatenate([new_keys, shifted])
        keys = np.unique(new_keys)
    return from_keys(keys)

def sparse_erode(voxels, connectivity=6, iterations=1):
    if iterations == 0:
        return voxels
    keys = to_keys(voxels, margin=1)
    deltas = key_deltas(connectivity)
    for _ in range(iterations):
        if len(keys) == 0:
            break
        keep = np.ones(len(keys), dtype=bool)
        for d in deltas:
            offset = key_offset(d)
            shifted = keys + offset
            hit = sorted_hit(shifted, keys)
            keep = keep & hit
        keys = keys[keep]
    return from_keys(keys)
```

**Parameters:**
- `connectivity`: 6 (default), 18, or 26 [S1, unofficial].
- `iterations`: Default 1. Must be $\ge 0$ [S1, unofficial].

**Pitfalls:**
- Iterating a 6-connected step $N$ times grows a diamond shape (Manhattan distance), not a Euclidean ball of radius $N$ [S1, unofficial].
- Erosion can consume a thin object entirely, resulting in an empty set [S1, unofficial]. Use `thin` for topology-preserving medial curves [S1, unofficial].

## Subtopics

### [Sparse Filtering (Smooth, Correlate, Morphology)](20129-sparse-filtering-smooth-correlate-morphology.md)
Sparse filtering applies spatial filters—such as Gaussian smoothing, correlation, and morphological max/min operations—to sparse voxel sets with associated scalar values. It solves the problem of efficiently computing neighborhood aggregations on sparse data without allocating dense memory for the entire bounding box. Unlike [Sparse Voxel Morphology (Dilate/Erode)](20127-sparse-voxel-morphology-dilate-erode.md), which modifies the geometry of the voxel set, sparse filtering computes new values for voxels while potentially expanding the support set. It mimics the behavior of `scipy.ndimage` with `mode='constant'` and `cval=0`, treating absent voxels as zero.

### Sparse Voxel Opening/Closing
- **Opening:** Erode then dilate. Removes specks and thin spurs while keeping bulk shape [S1, unofficial]. Inverse of closing [S1, unofficial].
- **Closing:** Dilate then erode. Bridges narrow gaps and fills small pits [S1, unofficial]. Can fuse distinct structures within $2 \times \text{iterations}$ distance [S1, unofficial].
- **Comparison:** Closing can fuse distinct structures; use `fill_cavities(mode='exact')` for topology-safe enclosed void filling [S1, unofficial].

## Operating characteristics
- **Time Complexity:** Depends on the number of voxels $N$ and connectivity $C$ [S1, unofficial]. Dilation involves concatenating $C+1$ arrays of size $N$ per iteration, followed by sorting and unique operations ($O(N \log N)$) [S1, unofficial]. Erosion involves $C$ binary searches per voxel per iteration ($O(C \cdot N \log N)$) [S1, unofficial].
- **Memory Complexity:** Peak memory is $(C + 1) \cdot N$ int64 keys for one dilation step [S1, unofficial]. 26-connectivity is the most expensive case [S1, unofficial].
- **Strengths:** Memory usage scales with object size, not bounding box [S1, unofficial]. Handles large, sparse objects (e.g., neurons) that would be wasteful to densify [S1, unofficial].
- **Limitations:** 6-connected dilation does not produce Euclidean distance shapes [S1, unofficial]. Erosion may destroy thin structures [S1, unofficial].

## Background
Sparse voxel morphology is part of the `sparse-cubes` library ecosystem, designed for efficient voxel operations on large, sparse datasets without dense grid allocation [S1, unofficial]. It builds on the sparse voxel representation introduced in [VoxelGrid from Mesh (Fill Method)](52-name.md) and [Mathematical Morphology on Voxelization](4702-mathematical-morphology-on-voxelization.md) [S1, unofficial].

## Sources
[S1] navis-org/sparse-cubes, https://github.com/navis-org/sparse-cubes, fetched 2026-10-26 (unofficial)
