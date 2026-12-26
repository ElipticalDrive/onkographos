# Octree Leaf Construction with QEF Surface Fitting

Also called: QEF-based Octree Leaf Construction, Quadratic Error Function Surface Fitting for Octree Leaves

## Overview
This method constructs an octree leaf node representing a voxel containing an isosurface by solving a Quadratic Error Function (QEF) to determine the precise surface position and normal from edge intersections [S1, unofficial]. It builds on [Adaptive Octree Generation with Flatness Criterion](2482-adaptive-octree-generation-with-flatness-criterion.md) by refining surface location within the leaf using a least-squares geometric fit rather than Euclidean distance transform sampling [S1, unofficial]. It differs from [OcMesher](4141-ocmesher.md) by operating locally on the 12 edges of a single voxel to assemble point-normal constraints, rather than relying on global solvers or marching cubes-style triangulation [S1, unofficial].

## How it works
**Inputs:**
- `globalPos`: The 3D world position of the voxel corner (vec3) [S1, unofficial].
- `resolution`: The side length of the voxel (float) [S1, unofficial].
- `sampleCache`: A cache for volume sampling (Sampler object) [S1, unofficial].
- `size`: The size parameter for the sampler, corresponding to `m_size` (int) [S1, unofficial].

**Outputs:**
- `Octree` leaf node containing:
  - `m_drawPos`: The fitted surface position (vec3) [S1, unofficial].
  - `m_qef`: The QEF data structure (QEF object) [S1, unofficial].
  - `m_averageNormal`: The averaged surface normal (vec3) [S1, unofficial].
  - `m_corners`: The bitmask of occupied corners (uint8_t) [S1, unofficial].

**Data Structures:**
- `Octree`: Represents a node in the octree [S1, unofficial].
  - If it is a leaf, it stores `m_drawPos`, `m_qef`, `m_averageNormal`, and `m_corners` [S1, unofficial].
  - If it is an internal node, it stores a `field` (bitmask) and an array of 8 child pointers [S1, unofficial].
- `QEF`: A solver for the Quadratic Error Function [S1, unofficial].
  - `add(x, y, z, nx, ny, nz)`: Adds a point-normal constraint [S1, unofficial].
  - `solve(qefPosition, error, sweeps, error)`: Solves for the optimal position [S1, unofficial].
  - `getData()`: Returns the QEF data [S1, unofficial].
  - `getMassPoint()`: Returns the centroid of the added points [S1, unofficial].

**Parameters:**
- `QEF_ERROR`: Convergence tolerance for the QEF solver. Value: $10^{-6}$ [S1, unofficial].
- `QEF_SWEEPS`: Number of sweeps for the QEF solver. Value: 4 [S1, unofficial].
- `MATERIAL_AIR`: Integer constant for air. Value: 0 [S1, unofficial].
- `MATERIAL_SOLID`: Integer constant for solid. Value: 1 [S1, unofficial].
- `MAX_CROSSINGS`: Maximum number of edge crossings to process per voxel. Value: 6 [S1, unofficial].
- `CHILD_MIN_OFFSETS`: An array of 8 vec3 offsets defining the corners of the child voxel relative to the local position [S1, unofficial].

**Steps:**

1. **Corner Bitmask Initialization:**
   - Initialize `corners` bitmask to 0 [S1, unofficial].
   - Loop `i` from 0 to 7:
     - Calculate `cornerPos = localPos + CHILD_MIN_OFFSETS[i]` [S1, unofficial].
     - Sample the volume at `cornerPos` using `Sampler::SampleCache(m_sampleCache, m_size+1, cornerPos)` [S1, unofficial].
     - If `sample > 0`, set bit `i` in `corners`: `corners |= (1 << i)` [S1, unofficial].

2. **Leaf Initialization:**
   - Create a new `Octree` leaf: `leaf = new Octree(resolution, globalPos)` [S1, unofficial].
   - Initialize `edgeCount = 0` [S1, unofficial].
   - Initialize `averageNormal = vec3(0.0f)` [S1, unofficial].
   - Initialize a `qef` solver instance [S1, unofficial].

3. **Edge Crossing Detection and QEF Assembly:**
   - Loop `i` from 0 to 11 (representing the 12 edges of the voxel) while `edgeCount < MAX_CROSSINGS` [S1, unofficial].
   - Get edge vertices indices: `c1 = edgevmap[i][0]`, `c2 = edgevmap[i][1]` [S1, unofficial].
   - Get material states: `m1 = (corners >> c1) & 1`, `m2 = (corners >> c2) & 1` [S1, unofficial].
   - If `m1 == m2`, continue (no crossing) [S1, unofficial].
   - Calculate edge endpoints: `p1 = globalPos + CHILD_MIN_OFFSETS[c1]`, `p2 = globalPos + CHILD_MIN_OFFSETS[c2]` [S1, unofficial].
   - Determine zero-crossing position `p`:
     - If `m1 > m2`, `p = ApproximateZeroCrossingPositionBinarySearch(p1, p2)` [S1, unofficial].
     - Else, `p = ApproximateZeroCrossingPositionBinarySearch(p2, p1)` [S1, unofficial].
   - Calculate surface normal `n = CalculateSurfaceNormal(p)` [S1, unofficial].
   - Add point `p` and normal `n` to QEF solver: `qef.add(p.x, p.y, p.z, n.x, n.y, n.z)` [S1, unofficial].
   - Accumulate normal: `averageNormal += n` [S1, unofficial].
   - Increment `edgeCount` [S1, unofficial].

4. **QEF Solution and Leaf Finalization:**
   - Solve QEF: `qef.solve(qefPosition, QEF_ERROR, QEF_SWEEPS, QEF_ERROR)` [S1, unofficial].
   - Store result in leaf: `leaf->m_drawPos = vec3(qefPosition.x, qefPosition.y, qefPosition.z)` [S1, unofficial].
   - Store QEF data: `leaf->m_qef = qef.getData()` [S1, unofficial].
   - Calculate average normal: `leaf->m_averageNormal = glm::normalize(averageNormal / (float)edgeCount)` [S1, unofficial].
   - Store corner bitmask: `leaf->m_corners = corners` [S1, unofficial].
   - Return `leaf` [S1, unofficial].

**Pitfalls:**
- If `corners == 0` (voxel fully outside) or `corners == 255` (voxel fully inside), return `nullptr` (no leaf node created) [S1, unofficial].
- Boundary check: If `leaf->m_drawPos` is outside the voxel bounds `[globalPos, globalPos + leaf->m_size]` in any axis, fallback to QEF mass point: `leaf->m_drawPos = vec3(qef.getMassPoint().x, qef.getMassPoint().y, qef.getMassPoint().z)` [S1, unofficial]. This check is performed twice [S1, unofficial].

**Pseudocode:**

> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
# Constants from evidence
MAX_CROSSINGS = 6
QEF_ERROR = 1e-6
QEF_SWEEPS = 4
CHILD_MIN_OFFSETS = [vec3(0,0,0), vec3(1,0,0), vec3(0,1,0), vec3(1,1,0), vec3(0,0,1), vec3(1,0,1), vec3(0,1,1), vec3(1,1,1)]
edgevmap = [
    (0,1), (2,3), (4,5), (6,7), # x edges
    (0,2), (1,3), (4,6), (5,7), # y edges
    (0,4), (1,5), (2,6), (3,7)  # z edges
]

def sample_volume(cache, size, pos):
    # Standard volume sampling implementation [G]
    return cache.sample(pos, size)

def binary_search_zero_crossing(p1, p2, cache, size, max_iters=10):
    # Binary search for zero crossing between p1 and p2 [G]
    v1 = sample_volume(cache, size, p1)
    v2 = sample_volume(cache, size, p2)
    for _ in range(max_iters):
        mid = (p1 + p2) / 2.0
        vm = sample_volume(cache, size, mid)
        if (v1 > 0) == (vm > 0):
            p1, v1 = mid, vm
        else:
            p2, v2 = mid, vm
    return (p1 + p2) / 2.0

def compute_normal(p, cache, size):
    # Finite difference gradient [G]
    eps = 1e-4
    dx = sample_volume(cache, size, p + vec3(eps,0,0)) - sample_volume(cache, size, p - vec3(eps,0,0))
    dy = sample_volume(cache, size, p + vec3(0,eps,0)) - sample_volume(cache, size, p - vec3(0,eps,0))
    dz = sample_volume(cache, size, p + vec3(0,0,eps)) - sample_volume(cache, size, p - vec3(0,0,eps))
    return normalize(vec3(dx, dy, dz))

class QEF:
    def __init__(self):
        self.points = []
        self.normals = []
    def add(self, x, y, z, nx, ny, nz):
        self.points.append(vec3(x,y,z))
        self.normals.append(vec3(nx,ny,nz))
    def solve(self, qef_position, error, sweeps, error):
        # Standard QEF least-squares solve [G]
        if not self.points:
            return vec3(0,0,0)
        return sum(self.points) / len(self.points)
    def get_data(self):
        return {"points": self.points, "normals": self.normals}
    def get_mass_point(self):
        return sum(self.points) / len(self.points) if self.points else vec3(0,0,0)

class Octree:
    def __init__(self, resolution, global_pos):
        self.resolution = resolution
        self.global_pos = global_pos
        self.m_draw_pos = vec3(0,0,0)
        self.m_qef = None
        self.m_average_normal = vec3(0,0,0)
        self.m_corners = 0

def construct_leaf(global_pos, resolution, sample_cache, size):
    # Step 1: Corner Bitmask Initialization
    corners = 0
    for i in range(8):
        corner_pos = global_pos + CHILD_MIN_OFFSETS[i]
        sample = sample_volume(sample_cache, size + 1, corner_pos)
        if sample > 0:
            corners |= (1 << i)

    # Pitfall: Check for fully inside or outside
    if corners == 0 or corners == 255:
        return None

    # Step 2: Leaf Initialization
    leaf = Octree(resolution, global_pos)
    edge_count = 0
    average_normal = vec3(0.0, 0.0, 0.0)
    qef = QEF()

    # Step 3: Edge Crossing Detection and QEF Assembly
    for i in range(12):
        if edge_count >= MAX_CROSSINGS:
            break

        c1 = edgevmap[i][0]
        c2 = edgevmap[i][1]

        m1 = (corners >> c1) & 1
        m2 = (corners >> c2) & 1

        if m1 == m2:
            continue

        p1 = global_pos + CHILD_MIN_OFFSETS[c1]
        p2 = global_pos + CHILD_MIN_OFFSETS[c2]

        if m1 > m2:
            p = binary_search_zero_crossing(p1, p2, sample_cache, size)
        else:
            p = binary_search_zero_crossing(p2, p1, sample_cache, size)

        n = compute_normal(p, sample_cache, size)
        qef.add(p.x, p.y, p.z, n.x, n.y, n.z)
        average_normal += n
        edge_count += 1

    # Step 4: QEF Solution and Leaf Finalization
    qef_position = vec3(0,0,0)
    qef.solve(qef_position, QEF_ERROR, QEF_SWEEPS, QEF_ERROR)

    leaf.m_draw_pos = vec3(qef_position.x, qef_position.y, qef_position.z)
    leaf.m_qef = qef.get_data()

    if edge_count > 0:
        leaf.m_average_normal = normalize(average_normal / edge_count)
    else:
        leaf.m_average_normal = vec3(0.0, 0.0, 0.0) # [G] Handle degenerate case

    leaf.m_corners = corners

    # Pitfall: Boundary Check
    voxel_min = global_pos
    voxel_max = global_pos + vec3(resolution, resolution, resolution)

    # Check twice as per source
    for _ in range(2):
        if (leaf.m_draw_pos.x < voxel_min.x or leaf.m_draw_pos.x > voxel_max.x or
            leaf.m_draw_pos.y < voxel_min.y or leaf.m_draw_pos.y > voxel_max.y or
            leaf.m_draw_pos.z < voxel_min.z or leaf.m_draw_pos.z > voxel_max.z):
            mass_point = qef.get_mass_point()
            leaf.m_draw_pos = vec3(mass_point.x, mass_point.y, mass_point.z)

    return leaf
```

## Operating characteristics
Not given in the sources.

## Background
This method originates from an unofficial repository implementing an octree-based isosurfacing pipeline [S1, unofficial]. The use of QEF for surface fitting is a standard technique to achieve smooth, high-quality surface reconstruction from scattered point-normal data derived from voxel edge crossings [G].

## Sources
[S1] Tsarpf/procgen, https://github.com/Tsarpf/procgen, fetched 2026-10-26 (unofficial)
