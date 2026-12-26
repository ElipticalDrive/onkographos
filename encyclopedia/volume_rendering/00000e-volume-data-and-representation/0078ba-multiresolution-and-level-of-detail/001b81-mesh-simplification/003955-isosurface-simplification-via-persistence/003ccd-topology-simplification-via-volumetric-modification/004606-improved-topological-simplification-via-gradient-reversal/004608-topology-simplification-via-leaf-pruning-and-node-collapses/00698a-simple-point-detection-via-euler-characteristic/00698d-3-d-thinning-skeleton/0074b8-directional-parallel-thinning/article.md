# Directional Parallel Thinning

Also called: 6 sub-iteration parallel approach, Directional parallel approach

## Overview
Directional Parallel Thinning is a parallel thinning algorithm that processes boundary voxels in specific spatial directions (North, South, East, West, Front, Back) across six sub-iterations to skeletonize a 3D volume [S1, unofficial]. Unlike complete parallel thinning, it subdivides deletions into directional sub-cycles to reduce boundary noise and processing-order sensitivity [S1, unofficial]. The method does not guarantee connectivity preservation, as all voxels can still be classified as a single border type and annihilated in one sub-cycle [S1, unofficial].

## How it works
**Inputs:** Not given in the sources.
**Outputs:** Not given in the sources.

**Data Structures:**
- `BorderList`: A set of voxels identified as boundary voxels [G].
- `RetainedSet`: A set of voxels marked for retention in the current iteration to prevent double-processing [G].
- `DirectionTypes`: The ordered set $\{N, S, E, W, F, B\}$ representing the six cardinal processing directions [S1, unofficial].

**Definitions:**
- A voxel $P$ is a **North border voxel** if $P$ is an object voxel and its North neighbor $N(P)$ is background [G].
- A voxel $P$ is a **South border voxel** if $P$ is an object voxel and its South neighbor $S(P)$ is background [G].
- Definitions for East ($E$), West ($W$), Front ($F$), and Back ($B$) border voxels follow the same pattern along their respective axes [G].
- A voxel is a **simple point** if its deletion preserves the topology (connectivity) of the object [G].
- A voxel is an **end point** if it satisfies specific geometric criteria defined by the parent method [G].

**Algorithm Steps:**

1. **Initialization:** Compute the initial set of border voxels $B_0 = \{v \in V \mid v \text{ is a border voxel}\}$ [G]. Initialize `RetainedSet` as empty [G].
2. **Over-Shrinking Prevention (Pre-Processing per Direction):** Search for a two-voxel-thick pattern from all border voxels in each of the three major directions [S1, unofficial]. If $P$ is a north border voxel and $S(S(P))$ is white (background), then $S(P)$ is a south border voxel [S1, unofficial]. Remove the border voxel ($P$ or $S(P)$) with the larger distance value from the `BorderList` for the current sub-iteration, retaining the other [S1, unofficial]. Repeat this check for east and front neighbor pairs [S1, unofficial]. Only the border voxels that have not been removed will be processed in the current iteration [S1, unofficial].
3. **Hybrid Processing Loop:** For each sub-iteration $k \in \{N, S, E, W, F, B\}$:
   a. **Parallel End-Point Detection:** Check end-point conditions for the surface in parallel first [S1, unofficial]. Voxels identified as endpoints are retained and removed from the candidate deletion set [S1, unofficial]. End-point conditions are expressly intended to retain geometric features and prevent over-shrinking, not to enforce connectivity [S1, unofficial].
   b. **Sequential Simple Point Deletion:** Delete simple points from the non-end-point set sequentially [S1, unofficial]. Once a voxel is recognized as an endpoint, it is retained and no further testing will be performed on it [S1, unofficial].
   c. **Multi-Type Border Handling:** If a voxel is classified into more than one border type (e.g., both North and West), it must be processed in the earliest direction possible in the current sub-iteration sequence to avoid incorrect end-point identification [S1, unofficial].
4. **Termination:** Repeat steps 2-3 until no voxels are deleted in a full cycle of 6 sub-iterations [S1, unofficial].

**Pseudocode:**

> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def directional_parallel_thinning(volume, distance_map=None):
    # [G] Inputs/outputs are not specified in the sources.
    # Initialize border list with all boundary voxels
    border_list = set()
    for z in range(volume.shape[0]):
        for y in range(volume.shape[1]):
            for x in range(volume.shape[2]):
                if volume[z, y, x]:
                    is_border = False
                    for dz, dy, dx in [(0,0,1),(0,0,-1),(0,1,0),(0,-1,0),(1,0,0),(-1,0,0)]:
                        nz, ny, nx = z+dz, y+dy, x+dx
                        if 0 <= nz < volume.shape[0] and 0 <= ny < volume.shape[1] and 0 <= nx < volume.shape[2]:
                            if not volume[nz, ny, nx]:
                                is_border = True
                                break
                    if is_border:
                        border_list.add((z, y, x))

    retained = set()
    directions = ['N', 'S', 'E', 'W', 'F', 'B']

    while border_list:
        deleted_in_cycle = False
        for direction in directions:
            # Step 2: Over-Shrinking Prevention per direction
            to_remove = set()
            for p in border_list:
                if p in retained:
                    continue
                z, y, x = p
                # Check N-S pattern: P is North border, S(S(P)) is background
                if direction in ('N', 'S'):
                    sp = (z+1, y, x)
                    if volume[sp]:
                        ssp = (z+2, y, x)
                        if 0 <= ssp[0] < volume.shape[0] and not volume[ssp]:
                            if distance_map is not None:
                                if distance_map[p] > distance_map[sp]:
                                    to_remove.add(p)
                                else:
                                    to_remove.add(sp)
                # Check E-W pattern
                elif direction in ('E', 'W'):
                    sp = (z, y+1, x)
                    if volume[sp]:
                        ssp = (z, y+2, x)
                        if 0 <= ssp[1] < volume.shape[1] and not volume[ssp]:
                            if distance_map is not None:
                                if distance_map[p] > distance_map[sp]:
                                    to_remove.add(p)
                                else:
                                    to_remove.add(sp)
                # Check F-B pattern
                elif direction in ('F', 'B'):
                    sp = (z, y, x+1)
                    if volume[sp]:
                        ssp = (z, y, x+2)
                        if 0 <= ssp[2] < volume.shape[2] and not volume[ssp]:
                            if distance_map is not None:
                                if distance_map[p] > distance_map[sp]:
                                    to_remove.add(p)
                                else:
                                    to_remove.add(sp)
            border_list -= to_remove
            retained |= to_remove

            # Step 3a: Parallel End-Point Detection
            # [G] Specific topological condition for "endpoint" is defined in the parent method.
            # endpoints = {v for v in border_list if v not in retained and check_endpoint_condition(v, volume)}
            endpoints = set()

            # Retain endpoints
            retained |= endpoints

            # Step 3b: Sequential Simple Point Deletion
            # [G] Specific topological condition for "simple point" is defined in the parent method.
            candidates = [v for v in border_list if v not in retained]
            candidates.sort() # Deterministic processing order
            for v in candidates:
                if v in retained:
                    continue
                # if is_simple_point(v, volume):
                volume[v] = False
                border_list.discard(v)
                retained.add(v)
                deleted_in_cycle = True
                # Update border neighbors
                for dz, dy, dx in [(0,0,1),(0,0,-1),(0,1,0),(0,-1,0),(1,0,0),(-1,0,0)]:
                    nz, ny, nx = v[0]+dz, v[1]+dy, v[2]+dx
                    if 0 <= nz < volume.shape[0] and 0 <= ny < volume.shape[1] and 0 <= nx < volume.shape[2]:
                        if volume[nz, ny, nx]:
                            border_list.add((nz, ny, nx))

        if not deleted_in_cycle:
            break

    return volume
```

**Edge Cases and Pitfalls:**
- **Annihilation:** All voxels may be N-type border voxels and deleted in one sub-cycle, separating or annihilating the object [S1, unofficial]. End-point conditions do not prevent this specific annihilation problem [S1, unofficial].
- **Multi-type Border Ambiguity:** A voxel can be classified into more than one type (e.g., N, W, E). If assigned randomly, problems occur. Multi-type border voxels must be processed in the earliest direction possible to avoid incorrect end-point identification [S1, unofficial].
- **Unintentional End Point Detection:** Voxels in a 2-voxel wide protrusion may be picked up as end points in the directional approach but not in complete parallel, creating unwanted skeleton branches for surface perturbations [S1, unofficial].
- **Two-Voxel Thick Surface Failure:** The algorithm fails to recognize voxels in a two-voxel thick surface as surface points, leaving a single voxel instead of the medial surface if the thickness is even [S1, unofficial].

## Operating characteristics
- **Time Complexity:** Not explicitly given in the sources. The algorithm involves multiple passes over the border voxels, with a sequential deletion phase within each sub-iteration [S1, unofficial].
- **Memory Complexity:** Requires storage for the volume, distance map (optional), and border lists [G].
- **Strengths:** Subdivides deletions into directional sub-cycles to reduce boundary noise and processing-order sensitivity compared to complete parallel thinning [S1, unofficial]. The over-shrinking prevention helps preserve medial surfaces in thick regions [S1, unofficial].
- **Limitations:** Cannot completely solve connectivity problems; annihilation is still possible [S1, unofficial]. Sensitive to processing order and multi-type border voxel classification [S1, unofficial]. May produce unwanted branches due to unintentional end-point detection [S1, unofficial].
- **When to Use:** When a parallel thinning approach is desired for speed, but connectivity preservation is critical. Suitable for volumes where over-shrinking is a concern [S1, unofficial].
- **When Not to Use:** When the object has many 2-voxel thick protrusions or even-thickness surfaces, as the algorithm may produce artifacts [S1, unofficial].

## Background
Directional Parallel Thinning was proposed as an improvement over true parallel thinning algorithms, which suffer from connectivity loss and annihilation [S1, unofficial]. The approach of subdividing parallel algorithms into 6 sub-iterations was introduced by Morgenthaler (1981) and Tsao and Fu (1982) [S1, unofficial]. Ma (1994) proposed a two-phase parallel thinning algorithm to address the remaining connectivity issues, and Lee et al. (1994) used a sequential re-checking approach [S1, unofficial]. The specific hybrid processing order and over-shrinking prevention described in the notes are attributed to the work presented in [S1, unofficial].

## Sources
[S1] Simple visualization techniques for die casting part and die design. Final report, July 1, 1995--September 30, 1997, https://digital.library.unt.edu/ark:/67531/metadc690873/?q=voxelization triangle mesh, fetched 2026-10-28 (unofficial)
