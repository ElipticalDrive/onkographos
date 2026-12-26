# First Active Voxel Detection

Also called: firstActive

## Overview
First Active Voxel Detection determines if a ray intersects an active value at any level of a hierarchical grid and identifies the first such voxel or tile [S1, S2][S3, unofficial]. It performs empty-space ray-marching across all hierarchy levels using a Hierarchical Digital Differential Analyzer (HDDA) to skip empty space [S2]. It builds on [Hierarchical Grid Traversal](2560-hierarchical-grid-traversal.md) by utilizing the HDDA to efficiently traverse the grid structure [S2].

## How it works
**Inputs and Outputs:**
- `ray`: A ray object of type `RayT` providing start position, direction, and time bounds ($t_0, t_1$) [S1, S2].
- `acc`: An accessor object of type `AccT` providing access to the hierarchical grid structure and active voxel queries [S1, S2].
- `ijk`: An output coordinate object of type `Coord` updated with the index of the first active voxel or tile [S1, S2][S3, unofficial].
- `t`: An output float updated with the intersection time along the ray [S1, S2][S3, unofficial].

**Data Structures:**
- The method relies on the `AccT` accessor type and `RayT` ray type [S1, S2].
- The `Coord` type is used for integer grid indexing [S3, unofficial].
- The `HDDA` maintains traversal state across hierarchy levels [S2][S3, unofficial].

**Steps:**
1. Clip the ray to the root bounding box of the accessor (`acc.root().bbox()`) [S3, unofficial].
2. If the ray's end time $t_1$ exceeds $10^{20}$, return `false` [S3, unofficial].
3. Initialize the step offset $\Delta$ to $1.0001$ [S3, unofficial].
4. Initialize the current time $t$ to the ray's start time $t_0$ [S3, unofficial].
5. Initialize the current coordinate `ijk` to the floor of the ray's start position: `ijk = RoundDown<Coord>(ray.start())` [S3, unofficial].
6. Loop while the voxel at `ijk` is not active (`!acc.isActive(ijk)`):
   a. Call `hdda.step()` to advance the hierarchical traversal [S3, unofficial].
   b. If `hdda.step()` returns `false`, return `false` (no active voxel found) [S3, unofficial].
   c. Update $t$ to `hdda.time() + Delta` [S3, unofficial].
   d. Update `ijk` to `RoundDown<Coord>(ray(t))` [S3, unofficial].
7. Return `true` [S3, unofficial].

**Formulas:**
- $t_{new} = t_{hdda} + \Delta$, where $\Delta = 1.0001$ [S3, unofficial].
- $ijk_{new} = \lfloor ray(t_{new}) \rfloor$ [S3, unofficial].

**Parameters:**
- `Delta`: A constant offset added to the HDDA time to ensure forward stepping, set to $1.0001$ [S3, unofficial].
- `RayT`: The template parameter for the ray type [S1, S2].
- `AccT`: The template parameter for the accessor type [S1, S2].

**Edge Cases and Pitfalls:**
- If the ray does not intersect the root bounding box, the method returns `false` [S3, unofficial].
- Precision issues may arise if the ray start position is exactly on a voxel boundary; using `RoundDown` ensures consistent integer indexing [S3, unofficial].
- Zero direction components in the ray must be handled by the HDDA to prevent infinite loops or skipped cells [G].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import math

def firstActive(ray, acc):
    bbox = acc.root().bbox()
    if not ray_intersects_bbox(ray.origin, ray.direction, bbox):
        return False
    if ray.t1 > 1e20:
        return False

    Delta = 1.0001
    t = ray.t0
    ijk = [int(math.floor(c)) for c in ray.origin]

    hdda = HDDA(ray.origin, ray.direction)

    while not acc.isActive(ijk):
        if not hdda.step():
            return False
        t = hdda.time + Delta
        ijk = [int(math.floor(c)) for c in ray.point_at(t)]

    return True

class HDDA:
    def __init__(self, origin, direction):
        self.origin = origin
        self.direction = direction
        self.ijk = [int(math.floor(c)) for c in origin]
        self.step = [1 if d > 0 else -1 for d in direction]
        self.t_delta = [0.0, 0.0, 0.0]
        self.t_max = [0.0, 0.0, 0.0]
        self.t = 0.0
        
        for i in range(3):
            d = direction[i]
            if d != 0:
                self.t_delta[i] = 1.0 / abs(d)
                if d > 0:
                    boundary = (self.ijk[i] + 1) * 1.0
                else:
                    boundary = self.ijk[i] * 1.0
                self.t_max[i] = (boundary - origin[i]) / d
            else:
                self.t_max[i] = float('inf')

    def step(self):
        axis = 0
        if self.t_max[1] < self.t_max[axis]: axis = 1
        if self.t_max[2] < self.t_max[axis]: axis = 2
        if self.t_max[axis] == float('inf'):
            return False
        self.t = self.t_max[axis]
        self.ijk[axis] += self.step[axis]
        self.t_max[axis] += self.t_delta[axis]
        return True

    def time(self):
        return self.t

def ray_intersects_bbox(origin, direction, bbox):
    t_min = -float('inf')
    t_max = float('inf')
    for i in range(3):
        d = direction[i]
        if d != 0:
            t1 = (bbox.min[i] - origin[i]) / d
            t2 = (bbox.max[i] - origin[i]) / d
            t_min = max(t_min, min(t1, t2))
            t_max = min(t_max, max(t1, t2))
        else:
            if origin[i] < bbox.min[i] or origin[i] > bbox.max[i]:
                return False
    return t_min <= t_max
```

## Subtopics

### [Brick Active Check](5061-brick-active-check.md)
Determines whether a specific brick contains active data using a precomputed bit-mask. It serves as a fast filtering step in ray-grid traversal to skip stale or unloaded bricks, unlike sibling methods that traverse deeper or compute intersection bounds.

## Operating characteristics
- **Time Complexity:** Not given in the sources.
- **Memory Complexity:** Not given in the sources.
- **Strengths:** Performs empty-space ray-marching at all levels of the tree using an HDDA [S1, S2][S3, unofficial].
- **Limitations:** Requires a hierarchical grid structure and an accessor that supports `isActive` queries [S1, S2].
- **When to use:** When determining if a ray intersects an active value at any level of the grid [S1, S2].
- **When not to use:** Not given in the sources.

## Background
First Active Voxel Detection is part of the OpenVDB library, specifically in the NanoVDB implementation [S1, S2]. It performs empty-space ray-marching at all levels of the tree using an HDDA to detect intersections [S2].

## Sources
[S1] OpenVDB: nanovdb::math Namespace Reference, https://openvdb.org/documentation/doxygen/namespacenanovdb_1_1math.html, fetched 2026-10-24
[S2] nanovdb/util/HDDA.h File Reference - OpenVDB, https://academysoftwarefoundation.github.io/openvdb/HDDA_8h.html, fetched 2026-10-25
[S3] ZephirFXEC/HNanoSolver, https://github.com/ZephirFXEC/HNanoSolver, fetched 2026-10-27 (unofficial)
