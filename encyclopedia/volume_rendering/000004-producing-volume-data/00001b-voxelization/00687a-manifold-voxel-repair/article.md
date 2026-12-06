# Manifold Voxel Repair

Also called: Manifold Voxelization Repair

## Overview
Manifold Voxel Repair is a post-processing step for voxelized meshes that resolves non-manifold contacts by filling empty cells between touching voxels, ensuring the resulting structure is watertight [S1, unofficial]. It specifically targets edge-only and corner-only contacts where voxels share an edge or vertex but no face [S1, unofficial]. Unlike sibling methods that focus on generation or carving, this method operates on an existing voxel set to enforce topological validity, growing the set only to fill gaps [S1, unofficial].

## How it works
**Inputs and Outputs:**
- Input: A set of occupied voxel coordinates (or keys) representing a voxelized object [S1, unofficial].
- Output: A modified set of voxel coordinates where all non-manifold contacts are resolved [S1, unofficial].

**Data Structures:**
- `keys`: Array of voxel coordinates (e.g., integer indices or `(x, y, z)` tuples) representing the current voxel set [S1, unofficial].
- `shift`: Integer offset applied during coordinate conversion to handle negative indices or grid alignment [G].
- `present(offset)`: Boolean mask function returning `True` for voxels in `keys` that have a neighbor at `offset` [G].
- `_CONTACTS`: Predefined list of tuples `(delta, first, between)` defining geometric patterns of non-manifold contacts [S1, unofficial]. `delta` is the offset to check for existing voxels, `first` is the offset of the voxel to add, and `between` is a list of offsets representing gap cells that must be empty for the contact to be considered non-manifold [S1, unofficial].

**Parameters:**
- `max_iter`: Integer, optional safety cap on repair rounds. Default is 8 [S1, unofficial]. Iteration is required because sealing one contact can create another [S1, unofficial].

**Algorithm Steps:**
1. **Margin Expansion:** Convert input voxels to keys with a 1-voxel margin: `keys, shift = to_keys(voxels, margin=1)` [S1, unofficial].
2. **Empty Check:** If `keys` is empty, return `from_keys(keys, shift, voxels.dtype)` [S1, unofficial].
3. **Initialization:** Set `rounds = 0` and `add = _contact_fixes(keys)` if `max_iter != 0`, else `add = []` [S1, unofficial].
4. **Iterative Repair:** While `add` is not empty and `rounds < max_iter`: update `keys` by concatenating and deduplicating `add`, recompute `add = _contact_fixes(keys)`, and increment `rounds` [S1, unofficial].
5. **Termination:** If `add` is not empty after the loop, emit a warning [S1, unofficial]. Return `from_keys(keys, shift, voxels.dtype)` [S1, unofficial].
6. **Helper `_contact_fixes(keys)`:** Initialize `add_list = []` [S1, unofficial]. Iterate through `_CONTACTS` tuples `(delta, first, between)` [S1, unofficial]. Select voxels at `delta`: `sel = present(delta)` [S1, unofficial]. For each gap in `between`, if `sel` is not empty, update `sel = sel & ~present(gap)` [S1, unofficial]. If `sel` has elements, add `keys[sel] + first` to `add_list` [S1, unofficial]. Return unique concatenated additions, or empty array if none [S1, unofficial].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import numpy as np
import warnings

def manifold_voxel_repair(voxels, max_iter=8):
    # Convert voxel coordinates to integer keys with a 1-voxel margin
    keys, shift = to_keys(voxels, margin=1)
    if len(keys) == 0:
        return from_keys(keys, shift, voxels.dtype)

    rounds = 0
    add = _contact_fixes(keys) if max_iter != 0 else []

    while len(add) > 0 and rounds < max_iter:
        keys = unique(concat(keys, add))
        add = _contact_fixes(keys)
        rounds += 1

    if len(add) > 0:
        warnings.warn("max_iter reached with outstanding contacts")

    return from_keys(keys, shift, voxels.dtype)

def _contact_fixes(keys):
    add_list = []
    # Memoize membership tests for distinct offsets to optimize ~46 lookups into 17 [S1, unofficial]
    present_cache = {}
    for delta, first, between in _CONTACTS:
        sel = present(delta, keys, present_cache)
        for gap in between:
            if len(sel) > 0:
                sel = sel & ~present(gap, keys, present_cache)
        if len(sel) > 0:
            add_list.append(keys[sel] + first)
    return unique(concat(*add_list)) if add_list else []

def present(offset, keys, cache=None):
    # Returns boolean mask of keys that have a neighbor at offset [G]
    if cache is not None and offset in cache:
        return cache[offset]
    mask = np.isin(keys + offset, keys)
    if cache is not None:
        cache[offset] = mask
    return mask

def to_keys(voxels, margin=1):
    shift = -np.min(voxels) + margin
    return voxels + shift, shift

def from_keys(keys, shift, dtype):
    return (keys - shift).astype(dtype)

def unique(arr):
    return np.unique(arr, axis=0)

def concat(*arrays):
    return np.concatenate(arrays)
```

**Edge Cases and Pitfalls:**
- **Topology Change:** Filling a cell between offending voxels changes topology: it can close a tunnel or merge two components that previously met at a single edge [S1, unofficial]. The set only grows, never shrinking [S1, unofficial].
- **Corner to Edge Resolution:** Corner contacts resolve to edge contacts first, requiring iteration to reach a fixed point [S1, unofficial]. If `max_iter` is hit with outstanding contacts, the result may not be manifold [S1, unofficial].
- **Boundary Handling:** The margin expansion must be handled correctly to avoid boundary errors when converting between physical coordinates and integer keys [G].

## Operating characteristics
- **Time Complexity:** The method optimizes ~46 sorted lookups into 17 by memoizing membership tests for distinct offsets [S1, unofficial]. Each iteration involves checking contacts and updating the voxel set [S1, unofficial]. The number of iterations is bounded by `max_iter` (default 8) [S1, unofficial].
- **Memory Complexity:** Proportional to the number of voxels and the margin expansion [S1, unofficial]. The memoization of membership tests reduces overhead [S1, unofficial].
- **Strengths:** Ensures manifold validity for voxelized meshes; simple and effective for resolving common non-manifold artifacts; iterative approach handles cascading contacts [S1, unofficial].
- **Limitations:** Can alter topology (e.g., closing tunnels or merging components); may not fully resolve all non-manifold contacts if `max_iter` is insufficient; only adds voxels, never removes them [S1, unofficial].
- **When to Use:** After voxelization when a manifold mesh is required for rendering or simulation; when edge-only or corner-only contacts are present [S1, unofficial].
- **When Not to Use:** When preserving the exact original topology is critical, as the method fills gaps and alters connectivity [S1, unofficial].

## Background
Manifold Voxel Repair is part of the `sparse-cubes` library by navis-org, which provides tools for voxelization and skeletonization of biological structures [S1, unofficial]. The method addresses the common issue of non-manifold contacts in voxelized meshes, which are problematic for downstream applications like mesh generation and simulation [S1, unofficial].

## Sources
[S1] navis-org/sparse-cubes, https://github.com/navis-org/sparse-cubes, fetched 2026-10-26 (unofficial)
