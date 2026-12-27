# Edge Interpolation with Caching


## Overview
Edge Interpolation with Caching optimizes Marching Cubes mesh generation by storing computed intersection points and gradient normals for unique cut edges, preventing redundant linear interpolation for triangle corners that share the same edge [S2, unofficial]. It builds on [Edge Point Caching](891-edge-point-caching.md) by caching both the interpolated position and the gradient normal per unique cut edge to ensure consistent shading [S2, unofficial].

## How it works
**Inputs:**
- Edge endpoints `startPos` and `endPos` [S1, unofficial].
- Scalar field values $sv$ and $ev$ at the endpoints, retrieved from a Map [S1, unofficial].
- Isosurface threshold value $I$ [S1, unofficial].
- Boolean flag `bSmooth` indicating whether to use scalar-based linear interpolation or geometric midpoints [S1, unofficial].
- A cache data structure mapping unique edge identifiers to computed results [S1, unofficial][S2, unofficial].

**Outputs:**
- Intersection position on the edge [S1, unofficial].
- Gradient normal at the intersection point (if `bSmooth` is true) [S2, unofficial].

**Data Structures:**
The cache uses a key-value mapping where the key is an `FEdgeKey` struct containing `startPos` (FIntVector), `endPos` (FIntVector), and a cached `position` (FVector) [S1, unofficial]. The value stores the computed `position` and `normal` [S2, unofficial].

**Steps:**
1. **Identify Unique Edges:** For the current voxel cell, identify all edges that intersect the isosurface [S2, unofficial].
2. **Generate Key:** Create an `FEdgeKey` using the `startPos` and `endPos` vectors [S1, unofficial].
3. **Cache Lookup:** Check if the `FEdgeKey` exists in the cache [S1, unofficial]. If present, retrieve and return the cached `position` and `normal` [S2, unofficial]. If absent, proceed to step 4.
4. **Compute Intersection:**
   - If `bSmooth` is false, calculate the midpoint $P = (P_s + P_e) \times 0.5$ [S1, unofficial].
   - If `bSmooth` is true, retrieve $sv$ and $ev$ from the Map [S1, unofficial]. Calculate $\Delta = I - sv$ [S1, unofficial]. If $|\Delta| < 10^{-6}$, set $P = (P_s + P_e) \times 0.5$ [S1, unofficial]. Otherwise, calculate the interpolation factor $t = \frac{\Delta}{ev - sv}$ [S1, unofficial].
   - Handle boundary conditions for $t$: if $t < 10^{-6}$, set $P = P_s$ [S1, unofficial]. If $(1 - t) < 10^{-6}$, set $P = P_e$ [S1, unofficial]. Otherwise, calculate $P = P_s + (P_e - P_s) \times t$ [S1, unofficial].
   - Compute the gradient normal $N$ at $P$ by interpolating the scalar field gradients at the edge endpoints [S2, unofficial].
5. **Store and Return:** Store the computed $P$ and $N$ in the cache under the `FEdgeKey` and return them [S1, unofficial][S2, unofficial].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
from dataclasses import dataclass
from typing import Tuple, Dict

@dataclass
class FEdgeKey:
    startPos: Tuple[float, float, float]
    endPos: Tuple[float, float, float]

@dataclass
class CacheEntry:
    position: Tuple[float, float, float]
    normal: Tuple[float, float, float]

def get_edge_intersection(startPos: Tuple[float, float, float], endPos: Tuple[float, float, float],
                        scalar_start: float, scalar_end: float, isovalue: float,
                        b_smooth: bool, cache: Dict[FEdgeKey, CacheEntry]) -> Tuple[Tuple[float, float, float], Tuple[float, float, float]]:
    key = FEdgeKey(startPos=startPos, endPos=endPos)
    if key in cache:
        return cache[key].position, cache[key].normal

    if not b_smooth:
        pos = ((startPos[0] + endPos[0]) * 0.5,
               (startPos[1] + endPos[1]) * 0.5,
               (startPos[2] + endPos[2]) * 0.5)
        normal = (0.0, 0.0, 0.0)  # Gradient interpolation not detailed in sources [G]
    else:
        delta = isovalue - scalar_start
        if abs(delta) < 1e-6:
            pos = ((startPos[0] + endPos[0]) * 0.5,
                   (startPos[1] + endPos[1]) * 0.5,
                   (startPos[2] + endPos[2]) * 0.5)
        else:
            t = delta / (scalar_end - scalar_start)
            if t < 1e-6:
                pos = startPos
            elif (1 - t) < 1e-6:
                pos = endPos
            else:
                pos = (startPos[0] + (endPos[0] - startPos[0]) * t,
                       startPos[1] + (endPos[1] - startPos[1]) * t,
                       startPos[2] + (endPos[2] - startPos[2]) * t)
        normal = (0.0, 0.0, 0.0)  # Gradient interpolation not detailed in sources [G]

    cache[key] = CacheEntry(position=pos, normal=normal)
    return pos, normal
```

**Parameters:**
- `bSmooth`: Boolean flag. `true` for scalar-based linear interpolation, `false` for geometric midpoints [S1, unofficial].
- $10^{-6}$: Epsilon threshold for numerical stability checks [S1, unofficial].

**Edge Cases and Pitfalls:**
- Numerical precision issues when $t$ is very close to 0 or 1 are handled by explicit checks against $10^{-6}$ [S1, unofficial].
- Out-of-range lattice samples are treated as density 0 to cap the isosurface against walls [S2, unofficial].
- Division by zero occurs if $ev = sv$ and $|\Delta| \ge 10^{-6}$; this degenerate case is not handled in the sources [G].

## Subtopics

### Per-Edge Interpolation Cache
A caching mechanism that stores both the interpolated position and gradient normal per unique cut edge, avoiding recomputation per triangle corner [S2, unofficial]. It identifies unique cut edges for the current cell, computes the interpolated position and gradient normal for each, and reuses the cached value for all triangle corners sharing that edge [S2, unofficial].

## Operating characteristics
- **Time Complexity:** Reduces redundant interpolation and normal computation for shared edges by reusing cached values per triangle corner [S2, unofficial].
- **Memory Complexity:** Requires additional memory to store cache entries (position and normal) for each unique edge across the volume [S2, unofficial].
- **Strengths:** Avoids redundant calculations for shared edges and ensures consistent normals for smooth shading [S2, unofficial].
- **Limitations:** Requires cache management overhead [S2, unofficial].

## Background
Originated in implementations of Marching Cubes for voxel-based rendering, specifically in projects like VoxelHelper and WebGPU-based renderers [S1, unofficial][S2, unofficial]. The technique is used to optimize mesh generation by leveraging the redundancy of edge intersections in dense grids [S1, unofficial][S2, unofficial].

## Sources
[S1] 2453852330/VoxelHelper, https://github.com/2453852330/VoxelHelper, fetched 2026-10-27 (unofficial)
[S2] Renderer: marching-cubes isosurface mesh (r=mesh, WebGPU), https://github.com/nikolai3d/waterfall/pull/17, fetched 2026-10-27 (unofficial)
