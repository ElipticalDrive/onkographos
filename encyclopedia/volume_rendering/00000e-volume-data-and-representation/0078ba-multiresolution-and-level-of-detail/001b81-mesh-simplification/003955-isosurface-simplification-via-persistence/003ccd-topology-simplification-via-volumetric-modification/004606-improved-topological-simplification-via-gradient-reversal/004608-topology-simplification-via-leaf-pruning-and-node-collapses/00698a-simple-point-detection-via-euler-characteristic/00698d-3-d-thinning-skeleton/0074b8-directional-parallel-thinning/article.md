# Directional Parallel Thinning

Also called: 6 sub-iteration parallel approach, Directional parallel approach

## Overview
Directional Parallel Thinning is a parallel thinning algorithm that processes boundary voxels in specific spatial directions (North, South, East, West, Front, Back) across six sub-iterations to skeletonize a 3D volume [S1, unofficial]. Unlike complete parallel thinning, it subdivides deletions into directional sub-cycles to reduce boundary noise and processing-order sensitivity [S1, unofficial]. The method does not guarantee connectivity preservation, as all voxels can still be classified as a single border type and annihilated in one sub-cycle [S1, unofficial].

## How it works
**Inputs:** Not given in the sources.
**Outputs:** Not given in the sources.

**Data Structures:**
- `BorderList`: A set of voxels identified as boundary voxels [G].
- `ProcessedSet`: A set of voxels marked for retention or deletion in the current iteration to prevent double-processing [G].
- `DirectionTypes`: The ordered set $\{N, S, E, W, F, B\}$ representing the six cardinal processing directions [S1, unofficial].

**Definitions:**
- A voxel $P$ is a **North border voxel** if $P$ is an object voxel and its North neighbor $N(P)$ is background [S1, unofficial].
- A voxel $P$ is a **South border voxel** if $P$ is an object voxel and its South neighbor $S(P)$ is background [S1, unofficial].
- Definitions for East ($E$), West ($W$), Front ($F$), and Back ($B$) border voxels follow the same pattern along their respective axes [S1, unofficial].
- A voxel is a **simple point** if its deletion preserves the topology (connectivity) of the object [G].
- A voxel is an **end point** if it satisfies specific geometric criteria defined by the parent method [G].

**Algorithm Steps:**

1. **Initialization:** Compute the initial set of border voxels $B_0 = \{v \in V \mid v \text{ is a border voxel}\}$ [G]. Initialize `ProcessedSet` as empty [G].
2. **Over-Shrinking Prevention (Pre-Processing per Direction):** Search for a two-voxel-thick pattern from all border voxels in each of the three major directions [S1, unofficial]. If $P$ is a north border voxel and $S(S(P))$ is white (background), then $S(P)$ is a south border voxel [S1, unofficial]. Remove the border voxel ($P$ or $S(P)$) with the larger distance value from the `BorderList` for the current sub-iteration, retaining the other [S1, unofficial]. Repeat this check for east and front neighbor pairs [S1, unofficial]. Only the border voxels that have not been removed will be processed in the current iteration [S1, unofficial].
3. **Hybrid Processing Loop:** For each sub-iteration $k \in \{N, S, E, W, F, B\}$:
   a. **Parallel End-Point Detection:** Check end-point conditions for the surface in parallel first [S1, unofficial]. Voxels identified as endpoints are retained and removed from the candidate deletion set [S1, unofficial]. End-point conditions are expressly intended to retain geometric features and prevent over-shrinking, not to enforce connectivity [S1, unofficial].
   b. **Sequential Simple Point Deletion:** Delete simple points from the non-end-point set sequentially [S1, unofficial]. Once a voxel is recognized as an endpoint, it is retained and no further testing is performed on it [S1, unofficial].
   c. **Multi-Type Border Handling:** If a voxel is classified into more than one border type (e.g., both North and West), it must be processed in the earliest direction possible in the current sub-iteration sequence to avoid incorrect end-point identification [S1, unofficial].
4. **Termination:** Repeat steps 2-3 until no voxels are deleted in a full cycle of 6 sub-iterations [S1, unofficial].

**Pseudocode:**

> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def directional_parallel_thinning(volume, distance_map=None):
    """
    volume: 3D boolean array (True for object, False for background)
    distance_map: 3D float array (optional, for over-shrinking prevention)
    """
    # [G] Inputs/outputs are not specified in the sources.
    # Initialize border list with all boundary voxels
    border_list = set()
    for z in range(volume.shape[0]):
        for y in range(volume.shape[1]):
            for x in range(volume.shape[2]):
                if volume[z, y, x]:
                    if not all(volume[z+dz, y+dy, x+dx] 
                               for dz, dy, dx in [(0,0,1),(0,0,-1),(0,1,0),(0,-1,0),(1,0,0),(-1,0,0)]
                               if 0 <= z+dz < volume.shape[0] and 0 <= y+dy < volume.shape[1] and 0 <= x+dx < volume.shape[2]):
                        border_list.add((z, y, x))
                        
    processed = set()
    directions = ['N', 'S', 'E', 'W', 'F', 'B']
    
    while border_list:
        deleted_in_cycle = False
        
        for direction in directions:
            # Step 2: Over-Shrinking Prevention
            current_border = list(border_list)
            for p in current_border:
                if p in processed:
                    continue
                # Check N-S pattern: P is North border, S(S(P)) is background
                if direction in ['N', 'S']:
                    s_p = (p[0]-1, p[1], p[2])
                    if volume[p] and not volume[neighbor(p, 'N')] and volume[s_p] and not volume[neighbor(s_p, 'S')]:
                        ss_p = (s_p[0]-1, s_p[1], s_p[2])
                        if not volume[ss_p]:
                            if distance_map is not None:
                                if distance_map[p] > distance_map[s_p]:
                                    border_list.discard(p)
                                    processed.add(p)
                                else:
                                    border_list.discard(s_p)
                                    processed.add(s_p)
                            else:
                                # [G] Distance map not provided; sources do not specify fallback behavior.
                                pass
                
                # Check E-W and F-B patterns (logic identical, axes shifted)
                # Omitted for brevity; implemented by rotating coordinate checks.
                
            # Step 3a: Parallel End-Point Detection
            endpoints = set()
            for v in border_list:
                if v not in processed and check_endpoint_condition(v, volume):
                    endpoints.add(v)
            
            # Retain endpoints
            for v in endpoints:
                border_list.discard(v)
                processed.add(v)
            
            # Step 3b: Sequential Simple Point Deletion
            candidates = [v for v in border_list if v not in processed]
            candidates.sort() # Deterministic processing order
            for v in candidates:
                if v in processed:
                    continue
                if is_simple_point(v, volume):
                    volume[v] = False
                    border_list.discard(v)
                    processed.add(v)
                    deleted_in_cycle = True
                    update_border_neighbors(v, volume, border_list)
        
        if not deleted_in_cycle:
            break
            
    return volume

def neighbor(v, direction):
    z, y, x = v
    if direction == 'N': return (z-1, y, x)
    if direction == 'S': return (z+1, y, x)
    if direction == 'E': return (z, y+1, x)
    if direction == 'W': return (z, y-1, x)
    if direction == 'F': return (z, y, x+1)
    if direction == 'B': return (z, y, x-1)
    return None

def check_endpoint_condition(v, volume):
    # [G] Specific topological condition for "endpoint" is defined in the parent method.
    return False

def is_simple_point(v, volume):
    # [G] Specific topological condition for "simple point" is defined in the parent method.
    return False

def update_border_neighbors(deleted_v, volume, border_list):
    # [G] Standard procedure: Check all neighbors of deleted_v.
    # If a neighbor was not a border voxel before, check if it is now a border voxel.
    for n in [neighbor(deleted_v, d) for d in ['N','S','E','W','F','B']]:
        if n and volume[n]:
            if not any(not volume[neighbor(n, d)] for d in ['N','S','E','W','F','B'] if neighbor(n, d) is not None):
                border_list.add(n)
```

**Edge Cases and Pitfalls:**
- **Annihilation:** All voxels may be N-type border voxels and deleted in one sub-cycle, separating or annihilating the object [S1, unofficial]. End-point conditions do not prevent this specific annihilation problem [S1, unofficial].
- **Multi-type Border Ambiguity:** A voxel can be classified into more than one type (e.g., N, W, E). If assigned randomly, problems occur. Multi-type border voxels must be processed in the earliest direction possible to avoid incorrect end-point identification [S1, unofficial].
- **Unintentional End Point Detection:** Voxels in a 2-voxel wide protrusion may be picked up as end points in the directional approach but not in complete parallel, creating unwanted skeleton branches for surface perturbations [S1, unofficial].
- **Two-Voxel Thick Surface Failure:** The algorithm fails to recognize voxels in a two-voxel thick surface as surface points, leaving a single voxel instead of the medial surface if the thickness is even [S1, unofficial].

## Operating characteristics
- **Time Complexity:** Not explicitly given in the sources. The algorithm involves multiple passes over the border voxels, with a sequential deletion phase within each sub-iteration [S1, unofficial].
- **Memory Complexity:** Requires storage for the volume, distance map (optional), and border lists [G].
- **Strengths:** Reduces the risk of connectivity loss compared to true parallel thinning by subdividing deletions into directional sub-cycles [S1, unofficial]. The over-shrinking prevention helps preserve medial surfaces in thick regions [S1, unofficial].
- **Limitations:** Cannot completely solve connectivity problems; annihilation is still possible [S1, unofficial]. Sensitive to processing order and multi-type border voxel classification [S1, unofficial]. May produce unwanted branches due to unintentional end-point detection [S1, unofficial].
- **When to Use:** When a parallel thinning approach is desired for speed, but connectivity preservation is critical. Suitable for volumes where over-shrinking is a concern [S1, unofficial].
- **When Not to Use:** When the object has many 2-voxel thick protrusions or even-thickness surfaces, as the algorithm may produce artifacts [S1, unofficial]. When absolute connectivity preservation is required without post-processing [S1, unofficial].

## Background
Directional Parallel Thinning was proposed as an improvement over true parallel thinning algorithms, which suffer from connectivity loss and annihilation [S1, unofficial]. The approach of subdividing parallel algorithms into 6 sub-iterations was introduced by Morgenthaler (1981) and Tsao and Fu (1982) [S1, unofficial]. Ma (1994) proposed a two-phase parallel thinning algorithm to address the remaining connectivity issues, and Lee et al. (1994) used a sequential re-checking approach [S1, unofficial]. The specific hybrid processing order and over-shrinking prevention described in the notes are attributed to the work presented in [S1, unofficial].

## Sources
[S1] Simple visualization techniques for die casting part and die design. Final report, July 1, 1995--September 30, 1997, https://digital.library.unt.edu/ark:/67531/metadc690873/?q=voxelization triangle mesh, fetched 2026-10-28 (unofficial)
