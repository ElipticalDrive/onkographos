# 6-connected vessel bridging


## Overview
6-connected vessel bridging connects diagonally separated voxels of the same vessel label by inserting bridge voxels, enforcing 6-connectivity while preventing bridges from crossing other vessel labels [S1, unofficial]. It is a deterministic diagonal-fill method used within the VesselKnit voxelization pipeline to repair gaps in thin tubular structures [S1, unofficial].

## How it works
**Inputs and outputs:**
- `label_map`: Dict mapping label_name → label_index [S1, unofficial].
- `vessel_labels`: Set of label names to bridge. If None, bridges all labels in `label_map` [S1, unofficial].
- `max_iterations`: Maximum iterations for the 2-step dilation overlap phase (default: 10) [S1, unofficial].
- Input volume: Multi-label 3D array where each voxel holds a label index [S1, unofficial].
- Output volume: Modified multi-label 3D array with bridge voxels added [S1, unofficial].

**Data structures:**
- `struct6`: 3D binary structure for 6-connectivity, generated via `_ndi.generate_binary_structure(3, 1)` [S1, unofficial].
- `struct26`: 3D binary structure for 26-connectivity, generated via `_ndi.generate_binary_structure(3, 3)` [S1, unofficial].
- `edge_pairs`: List of tuples `((dz, dy, dx), [(bz1, by1, bx1), (bz2, by2, bx2)])` defining 2-coord diagonals requiring 1 bridge voxel with 2 candidate positions [S1, unofficial].
- `corner_pairs`: List of tuples `((dz, dy, dx), [[path1], [path2], [path3]])` defining 3-coord diagonals requiring 2 bridge voxels with 3 path options [S1, unofficial].

**Algorithm steps:**

1. Resolve vessel indices from `label_map` and `vessel_labels`. If empty, return volume unchanged [S1, unofficial].
2. Iterate over sorted vessel indices. For each label: create binary `mask`, skip if empty, compute `other_vessels` mask, initialize `vessel_result` as a copy of `mask` [S1, unofficial].
3. **Phase 1: Direct diagonal pair bridging**. For each vessel voxel `(z,y,x)`, check edge-diagonals (2 coords differ by ±1). If the diagonal neighbor is also in the mask, check if bridge voxels are already placed. If not, place the first valid bridge voxel that is not in `other_vessels` and not already in `vessel_result` [S1, unofficial].
4. **Phase 1 continued**: Check corner-diagonals (3 coords differ by ±1). If the diagonal neighbor is in the mask, check if any of the 3 path options are already bridged. If not, validate bounds and `other_vessels` for each path, place all voxels of the first valid path, and break [S1, unofficial].
5. **Phase 2: 2-step dilation overlap**. Loop up to `max_iterations`. Label `vessel_result` with 26-conn and 6-conn. If component counts match (`n6 == n26`), break. Otherwise, iterate over each 26-component. Label it with 6-conn. If it has >1 sub-component, dilate each 6-sub-component by 2 steps using `struct6`. Accumulate dilated masks into `dilated_sum`. Compute bridges where `dilated_sum >= 2`, excluding the current 26-component and other vessels. Union bridges into `vessel_result`. If no bridges added, break loop [S1, unofficial].
6. Update `all_vessel_mask |= new_voxels` after each label to prevent overlapping bridges for later labels [S1, unofficial].

**Pseudocode:**

> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import numpy as np
from scipy import ndimage as _ndi

def bridge_vessel_6conn(volume, label_map, vessel_labels=None, max_iterations=10):
    """Apply 6-connectivity bridging to vessel labels in a multi-label volume."""
    if vessel_labels is None:
        vessel_labels = set(label_map.keys())
    sorted_labels = sorted(vessel_labels)
    struct6 = _ndi.generate_binary_structure(3, 1)
    struct26 = _ndi.generate_binary_structure(3, 3)

    # Precompute diagonal pairs
    edge_pairs = []
    for dz in (-1, 1):
        for dy in (-1, 1):
            edge_pairs.append(((dz, dy, 0), [(dz, 0, 0), (0, dy, 0)]))
            edge_pairs.append(((dz, 0, dy), [(dz, 0, 0), (0, 0, dy)]))
            edge_pairs.append(((0, dz, dy), [(0, dz, 0), (0, 0, dy)]))
    corner_pairs = []
    for dz in (-1, 1):
        for dy in (-1, 1):
            for dx in (-1, 1):
                path1 = [(dz, 0, 0), (0, dy, 0)]
                path2 = [(dz, 0, 0), (0, 0, dx)]
                path3 = [(0, dy, 0), (0, 0, dx)]
                corner_pairs.append(((dz, dy, dx), [path1, path2, path3]))

    all_vessel_mask = np.zeros_like(volume, dtype=bool)
    Z, Y, X = volume.shape

    for label_name in sorted_labels:
        label_idx = label_map[label_name]
        mask = (volume == label_idx)
        if not np.any(mask):
            continue

        other_vessels = np.zeros_like(volume, dtype=bool)
        for other_name in vessel_labels:
            if other_name != label_name:
                other_vessels |= (volume == label_map[other_name])
        other_vessels |= all_vessel_mask

        vessel_result = mask.copy()

        # Phase 1: Direct diagonal pair bridging
        coords = np.argwhere(mask)
        for z, y, x in coords:
            # Edge diagonals
            for dz, dy, dx, bridge_candidates in edge_pairs:
                nz, ny, nx = z + dz, y + dy, x + dx
                if 0 <= nz < Z and 0 <= ny < Y and 0 <= nx < X and mask[nz, ny, nx]:
                    bz, by, bx = z + bridge_candidates[0][0], y + bridge_candidates[0][1], x + bridge_candidates[0][2]
                    if not vessel_result[bz, by, bx] and not other_vessels[bz, by, bx]:
                        vessel_result[bz, by, bx] = True
                        break

            # Corner diagonals
            for dz, dy, dx, paths in corner_pairs:
                nz, ny, nx = z + dz, y + dy, x + dx
                if 0 <= nz < Z and 0 <= ny < Y and 0 <= nx < X and mask[nz, ny, nx]:
                    already_bridged = False
                    for path in paths:
                        if vessel_result[z + path[0][0], y + path[0][1], x + path[0][2]] and \
                           vessel_result[z + path[1][0], y + path[1][1], x + path[1][2]]:
                            already_bridged = True
                            break
                    if not already_bridged:
                        for path in paths:
                            valid = True
                            for step in path:
                                pz, py, px = z + step[0], y + step[1], x + step[2]
                                if not (0 <= pz < Z and 0 <= py < Y and 0 <= px < X):
                                    valid = False
                                    break
                                if other_vessels[pz, py, px]:
                                    valid = False
                                    break
                            if valid:
                                for step in path:
                                    vessel_result[z + step[0], y + step[1], x + step[2]] = True
                                break

        # Phase 2: 2-step dilation overlap
        for iteration in range(max_iterations):
            labeled_26, n26 = _ndi.label(vessel_result, structure=struct26)
            labeled_6, n6 = _ndi.label(vessel_result, structure=struct6)

            if n6 == n26:
                break

            bridges_added = False
            for comp_id in range(1, n26 + 1):
                comp_mask = (labeled_26 == comp_id)
                labeled_6_comp, n6_sub = _ndi.label(comp_mask, structure=struct6)

                if n6_sub > 1:
                    dilated_sum = np.zeros_like(volume, dtype=int)
                    for sub_id in range(1, n6_sub + 1):
                        sub_mask = (labeled_6_comp == sub_id)
                        dilated = _ndi.binary_dilation(sub_mask, structure=struct6, iterations=2)
                        dilated_sum += dilated

                    bridges = (dilated_sum >= 2) & ~comp_mask & ~other_vessels
                    if np.any(bridges):
                        vessel_result |= bridges
                        bridges_added = True

            if not bridges_added:
                break

        new_voxels = vessel_result & ~mask
        all_vessel_mask |= new_voxels
        volume[vessel_result] = label_idx

    return volume
```

**Parameters:**
- `max_iterations`: Maximum iterations for the 2-step dilation overlap phase (default: 10) [S1, unofficial].

**Edge cases and pitfalls:**
- Bridges inserted for one label must not cross voxels belonging to other vessel labels. Handled by checking `other_vessels` mask before placing any bridge voxel [S1, unofficial].
- Bridges added for earlier labels become obstacles for later labels to prevent overlapping bridges. Handled by updating `all_vessel_mask |= new_voxels` after each label [S1, unofficial].
- Boundary conditions must be checked before accessing array indices to avoid out-of-bounds errors. Handled by `0 <= pz < Z and 0 <= py < Y and 0 <= px < X` checks [S1, unofficial].
- Phase 2 terminates early if 6-connected and 26-connected component counts are equal, indicating full connectivity is achieved [S1, unofficial].

## Operating characteristics
**Time complexity:** Not given in the sources [S1, unofficial].
**Memory complexity:** Not given in the sources [S1, unofficial].
**Measured performance:** Not given in the sources [S1, unofficial].
**Scaling:** Linear with volume size [G].
**Strengths:** Deterministic execution due to direct diagonal filling [S1, unofficial]. Prevents bridge crossing between different vessel labels [S1, unofficial].
**Limitations:** Phase 2 may require multiple iterations for complex connectivity issues [S1, unofficial].
**When to use:** When 6-connectivity is sufficient and performance is critical [G].
**When not to use:** When optimal bridge paths are required or when 26-connectivity is needed [G].

## Background
6-connected vessel bridging is part of the VesselKnit toolkit, developed by Justin (77even) [S1, unofficial]. It was introduced as a deterministic alternative to 26-connected bridging for ensuring vessel connectivity in volumetric medical imaging data [S1, unofficial]. The method is exposed in the VesselKnit CLI tool as the `--bridge-6conn` command-line option [S1, unofficial].

## Sources
[S1] 77even/VesselKnit, https://github.com/77even/VesselKnit, fetched 2026-11-04 (unofficial)
