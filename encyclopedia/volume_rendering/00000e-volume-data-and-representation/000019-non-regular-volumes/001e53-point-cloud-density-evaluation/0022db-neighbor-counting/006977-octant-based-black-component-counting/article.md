# Octant-based Black Component Counting

Also called: Octant flooding, Octant occupancy lookup

## Overview
This method efficiently counts the number of black (foreground) components in the 26-neighborhood $N_{26}(P)$ of a voxel $P$ to determine if $P$ is a simple point for topology-preserving thinning [S1, unofficial]. It differs from direct voxel flooding by aggregating voxels into 8 overlapping octants, using a 256-entry lookup table to reject non-simple points immediately and reducing the subsequent flooding search space from 26 voxels to 8 octants [S1, unofficial].

## How it works
**Inputs:** Binary voxel grid; current voxel $P$ at coordinates $(x,y,z)$ [G].
**Outputs:** Integer count of black components in $N_{26}(P)$ [S1, unofficial].

**Data Structures:**
1. **Octant Map:** A 256-entry lookup table (LUT) based on the 256 possible occupancy states of the 8 octants [S1, unofficial].
2. **Octant Indices:** The 26 neighbors are mapped to 8 overlapping octants indexed $0$ to $7$ [S1, unofficial]. An octant is "occupied" if at least one voxel within it is black [S1, unofficial].

**Steps:**
1. **Divide Neighborhood:** Partition $N_{26}(P)$ into 8 overlapping octants [S1, unofficial]. Each octant consists of a subset of the 26 neighbors [S1, unofficial].
2. **Compute Occupancy Mask:** For each octant $i \in \{0, \dots, 7\}$, check if any voxel in that octant is black [S1, unofficial]. Construct an 8-bit integer $M$ where the $i$-th bit is 1 if octant $i$ is occupied, and 0 otherwise [S1, unofficial].
3. **Lookup Table Check:** Access the LUT at index $M$ [S1, unofficial].
    * If the LUT entry indicates the configuration implies $>1$ black component, return `count > 1` (voxel $P$ is not simple). No further processing is required [S1, unofficial].
    * If the LUT entry indicates further processing is needed, proceed to Step 4 [S1, unofficial].
4. **Octant Flooding:** Perform a connectivity check on the occupied octants rather than individual voxels [S1, unofficial].
    * **Octant Connectivity:** Two octants $W_1$ and $W_2$ are connected neighbors if they share a common face, edge, or vertex, AND at least one voxel in the intersection is black [S1, unofficial].
    * **Transitive Connection:** Octants $W_a$ and $W_b$ are connected if there exists a path of connected neighbor octants between them [S1, unofficial].
    * **Counting:** The number of black components equals the number of distinct connected groups of occupied octants [S1, unofficial].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def count_black_components(black_voxels, P):
    # 1. Define 8 overlapping octants
    # Each octant corresponds to a sign combination (sx, sy, sz) in {-1, 1}^3.
    # A neighbor at relative offset (dx, dy, dz) belongs to octant (sx, sy, sz)
    # if dx*sx >= 0, dy*sy >= 0, dz*sz >= 0, and (dx,dy,dz) != (0,0,0).
    octants = []
    for sx in (-1, 1):
        for sy in (-1, 1):
            for sz in (-1, 1):
                octant_set = set()
                for dx in (-1, 0, 1):
                    for dy in (-1, 0, 1):
                        for dz in (-1, 0, 1):
                            if dx == 0 and dy == 0 and dz == 0:
                                continue
                            if dx * sx >= 0 and dy * sy >= 0 and dz * sz >= 0:
                                octant_set.add((dx, dy, dz))
                octants.append(octant_set)

    # 2. Compute occupancy mask
    mask = 0
    for i, octant_voxels in enumerate(octants):
        is_occupied = False
        for dx, dy, dz in octant_voxels:
            if (P[0]+dx, P[1]+dy, P[2]+dz) in black_voxels:
                is_occupied = True
                break
        if is_occupied:
            mask |= (1 << i)

    # 3. Lookup Table Check
    # LUT is a precomputed array of size 256 based on the 256 occupancy states [S1, unofficial].
    # Values: 0 = needs flooding, 1 = 1 component (simple), 2 = >1 component (not simple)
    LUT = [...] # Precomputed per source specification
    lut_result = LUT[mask]

    if lut_result == 2:
        return 2 # Not simple
    if lut_result == 1:
        return 1 # Simple

    # 4. Octant Flooding
    occupied_octants = [i for i in range(8) if (mask >> i) & 1]
    if not occupied_octants:
        return 0 # No black components

    def are_octants_connected(o1, o2):
        intersection = octants[o1].intersection(octants[o2])
        for dx, dy, dz in intersection:
            if (P[0]+dx, P[1]+dy, P[2]+dz) in black_voxels:
                return True
        return False

    visited = set()
    components = 0
    for start_oct in occupied_octants:
        if start_oct in visited:
            continue
        components += 1
        stack = [start_oct]
        visited.add(start_oct)
        while stack:
            curr = stack.pop()
            for next_oct in occupied_octants:
                if next_oct not in visited and are_octants_connected(curr, next_oct):
                    visited.add(next_oct)
                    stack.append(next_oct)

    return components
```

**Edge Cases and Pitfalls:**
*   **Empty Neighborhood:** If no voxels in $N_{26}(P)$ are black, the count is 0 [G].
*   **Boundary Conditions:** The definition of $N_{26}(P)$ assumes $P$ has 26 neighbors [S1, unofficial]. For voxels on the volume boundary, the neighborhood is truncated, and the octant definitions must be adjusted to only include valid neighbors [G].

## Operating characteristics
*   **Time Complexity:** $O(1)$ for the lookup phase [S1, unofficial]. The flooding phase is bounded by the constant size of 8 octants, making it effectively $O(1)$ per voxel, significantly faster than voxel-level flooding which scales with the number of black voxels in the neighborhood [S1, unofficial].
*   **Memory Complexity:** Requires a 256-entry lookup table (constant size) and storage for the 8 octant definitions (constant size) [S1, unofficial].
*   **Strengths:** High efficiency for thinning algorithms where simple point detection is performed on every voxel. Reduces the search space for connectivity checks [S1, unofficial].
*   **Limitations:** Requires precomputation of the LUT based on the specific octant geometry and connectivity rules [S1, unofficial].

## Background
This method was developed to address the computational cost of determining simple points in 3D image thinning [S1, unofficial]. Traditional methods used modified flooding algorithms to connect voxels directly, which were time-consuming due to the large number of voxels involved in the thinning process [S1, unofficial].

## Sources
[S1] Simple visualization techniques for die casting part and die design. Final report, July 1, 1995--September 30, 1997, https://digital.library.unt.edu/ark:/67531/metadc690873/?q=voxelization triangle mesh, fetched 2026-10-28 (unofficial)
