# Dense Volume SDF Generation

Also called: Dense Grid SDF, Mesh-to-Volume Conversion, SDF Voxelization, mesh2volume, meshToDistanceVolume

## Overview
Dense Volume SDF Generation converts a continuous triangle mesh into a discrete, dense 3D grid where every voxel stores a signed distance value to the nearest surface point [S1, S2, unofficial][S3]. It solves the problem of discretizing geometry for applications requiring full volumetric access, such as simulation, marching cubes extraction, or machine learning inputs, distinguishing itself from sparse narrow-band methods by populating the entire bounding volume [S3]. Unlike brute-force nearest-neighbor searches, it often employs optimized distance transforms or parallelized ray-casting to determine signs and distances efficiently [S2, S5, unofficial].

## How it works
**Inputs and Outputs:**
*   **Input:** A triangle mesh defined by a vertex array $V$ and a face index array $F$ [S2, unofficial].
*   **Output:** A 3D tensor/grid $D$ of floating-point values, where $D_{h,w,d}$ is the signed distance from the voxel center to the mesh surface [S2, unofficial][S3].

**Data Structures:**
*   **Mesh:** `std::vector<Eigen::Vector3f> vertices` and `std::vector<Eigen::Vector3i> faces` [S2, unofficial].
*   **Grid:** `Eigen::Tensor<float, 3, Eigen::RowMajor> sdf` with dimensions `height`, `width`, `depth` [S2, unofficial]. Voxels are indexed linearly by $i$ from $0$ to `height` $\times$ `width` $\times$ `depth` $- 1$, decoded as $d = i \pmod{\text{depth}}$, $w = \lfloor i / \text{depth} \rfloor \pmod{\text{width}}$, and $h = \lfloor i / \text{depth} \rfloor / \text{width}$ [S2, unofficial].

**Parameters:**
*   **Resolution:** Target grid dimensions $(H, W, D)$ or voxel size $s$ [S3].
*   **Voxel Size ($s$):** Calculated as $s = \frac{L}{N-1}$, where $L = \max(\text{extent}_x, \text{extent}_y, \text{extent}_z)$ and $N$ is the target resolution dimension [S1, unofficial].
*   **Sign Detection Mode:** `HoleWindingRule` is recommended for robustness against holes and self-intersections [S3].
*   **Max Distance ($d_{max}$):** Squared maximum distance to compute, e.g., $(3s)^2$ to cover 3 voxel layers [S3].
*   **Null Outside:** Boolean flag to skip voxels too far from the mesh [S3].
*   **Voxelization Mode:** Controls sample point position; default is voxel center $(w+0.5, h+0.5, d+0.5)$, or corner $(w, h, d)$ if `CORNER` is specified [S2, unofficial].

**Algorithm Steps:**

1.  **Grid Initialization:**
    *   Compute the bounding box of the mesh.
    *   Determine voxel size $s$ and grid dimensions $(H, W, D)$ [S3].
    *   Initialize the distance grid $D$ with infinity ($\infty$) [S2, unofficial].
    *   Define the grid origin and transform such that voxel centers are at $(w+0.5, h+0.5, d+0.5)$ or corners at $(w, h, d)$ depending on `VoxelizationMode` [S2, unofficial].

2.  **Distance Calculation (Parallel Loop):**
    *   Iterate over all voxel indices $i$ from $0$ to $H \times W \times D - 1$ [S2, unofficial].
    *   Decode coordinates:
        $$d = i \pmod D$$
        $$w = \lfloor i / D \rfloor \pmod W$$
        $$h = \lfloor i / (W \cdot D) \rfloor$$
    *   Calculate voxel center $C = (w + 0.5, h + 0.5, d + 0.5)$ [S2, unofficial].
    *   Initialize $dist = \infty$ and $num\_intersect = 0$ [S2, unofficial].

3.  **Nearest Surface Point Search:**
    *   Iterate over all mesh faces $f$ with vertices $v_1, v_2, v_3$ [S2, unofficial].
    *   Compute the distance from $C$ to the triangle $\triangle v_1 v_2 v_3$. Let this be $distance$ and the closest point be $closest\_point$ [S2, unofficial].
    *   Update minimum distance:
        $$dist = \min(dist, distance)$$

4.  **Sign Determination:**
    *   Cast a ray from $C$ to the origin $(0,0,0)$ (or a point known to be outside) [S2, unofficial].
    *   Count intersections with mesh triangles. If the ray intersects a triangle at distance $t \ge 0$, increment $num\_intersect$ [S2, unofficial].
    *   Determine sign based on parity:
        $$sign = \begin{cases} -1 & \text{if } num\_intersect \text{ is odd} \\ 1 & \text{if } num\_intersect \text{ is even} \end{cases}$$
    *   Apply sign: $D_{h,w,d} = sign \cdot dist$ [S2, unofficial].
    *   *Alternative:* Use a Fast Winding Number (FWN) or `HoleWindingRule` for robust sign calculation, especially on GPUs [S3].

5.  **Optimization (Optional):**
    *   Use a Jump Flooding Algorithm (JFA) or fast-sweeping Godunov scheme to propagate distances from surface voxels to empty space, avoiding per-voxel triangle intersection tests [S4, S5, unofficial].

**Pseudocode:**

> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import math
from typing import List, Tuple

def dense_sdf_generation(vertices: List[Tuple[float, float, float]], 
                         faces: List[Tuple[int, int, int]], 
                         resolution: int, 
                         origin: Tuple[float, float, float]) -> List[List[List[float]]]:
    """
    Generates a dense Signed Distance Field from a triangle mesh.
    Follows the brute-force parity method [S2, unofficial].
    """
    H, W, D = resolution, resolution, resolution
    sdf_grid = [[[float('inf')] * D for _ in range(W)] for _ in range(H)]
    
    for i in range(H * W * D):
        d = i % D
        w = (i // D) % W
        h = (i // D) // W
        
        # Voxel center in world space
        center = (origin[0] + (w + 0.5), origin[1] + (h + 0.5), origin[2] + (d + 0.5))
        
        min_dist = float('inf')
        num_intersect = 0
        
        for face in faces:
            v1 = vertices[face[0]]
            v2 = vertices[face[1]]
            v3 = vertices[face[2]]
            
            # Distance from point to triangle [G]
            dist_tri, _ = point_triangle_distance(center, v1, v2, v3)
            if dist_tri < min_dist:
                min_dist = dist_tri
            
            # Ray intersection from center to origin [G]
            ray_dir = (origin[0] - center[0], origin[1] - center[1], origin[2] - center[2])
            if ray_triangle_intersect(center, ray_dir, v1, v2, v3):
                num_intersect += 1
        
        # Apply sign based on parity [S2, unofficial]
        if num_intersect % 2 == 1:
            sdf_grid[h][w][d] = -min_dist
        else:
            sdf_grid[h][w][d] = min_dist
            
    return sdf_grid

def point_triangle_distance(p, v1, v2, v3):
    """Returns distance and closest point on triangle [G]."""
    e1 = (v2[0]-v1[0], v2[1]-v1[1], v2[2]-v1[2])
    e2 = (v3[0]-v1[0], v3[1]-v1[1], v3[2]-v1[2])
    d = (p[0]-v1[0], p[1]-v1[1], p[2]-v1[2])
    a = e1[0]*e1[0] + e1[1]*e1[1] + e1[2]*e1[2]
    b = e1[0]*e2[0] + e1[1]*e2[1] + e1[2]*e2[2]
    c = e2[0]*e2[0] + e2[1]*e2[1] + e2[2]*e2[2]
    d1 = e1[0]*d[0] + e1[1]*d[1] + e1[2]*d[2]
    d2 = e2[0]*d[0] + e2[1]*d[1] + e2[2]*d[2]
    denom = a*c - b*b
    if denom == 0: return math.dist(p, v1), v1
    u = (b*c - d1*c) / denom
    v = (a*d2 - b*d1) / denom
    if u < 0 or v < 0 or u + v > 1:
        # Clamp to nearest vertex or edge [G]
        def dist_to_segment(p, a, b):
            ab = (b[0]-a[0], b[1]-a[1], b[2]-a[2])
            ap = (p[0]-a[0], p[1]-a[1], p[2]-a[2])
            ab_len_sq = ab[0]**2 + ab[1]**2 + ab[2]**2
            if ab_len_sq == 0: return math.dist(p, a), a
            t = max(0.0, min(1.0, (ap[0]*ab[0] + ap[1]*ab[1] + ap[2]*ab[2]) / ab_len_sq))
            proj = (a[0]+t*ab[0], a[1]+t*ab[1], a[2]+t*ab[2])
            return math.dist(p, proj), proj
        d1, c1 = dist_to_segment(p, v1, v2)
        d2, c2 = dist_to_segment(p, v2, v3)
        d3, c3 = dist_to_segment(p, v3, v1)
        if d1 <= d2 and d1 <= d3: return d1, c1
        if d2 <= d1 and d2 <= d3: return d2, c2
        return d3, c3
    closest = (v1[0]+u*e1[0]+v*e2[0], v1[1]+u*e1[1]+v*e2[1], v1[2]+u*e1[2]+v*e2[2])
    return math.dist(p, closest), closest

def ray_triangle_intersect(origin, direction, v1, v2, v3):
    """Returns True if ray intersects triangle [G]."""
    # Möller–Trumbore algorithm
    e1 = (v2[0]-v1[0], v2[1]-v1[1], v2[2]-v1[2])
    e2 = (v3[0]-v1[0], v3[1]-v1[1], v3[2]-v1[2])
    h = (direction[1]*e2[2]-direction[2]*e2[1], direction[2]*e2[0]-direction[0]*e2[2], direction[0]*e2[1]-direction[1]*e2[0])
    a = e1[0]*h[0] + e1[1]*h[1] + e1[2]*h[2]
    if a < 0.0000001: return False
    f = 1.0 / a
    s = (origin[0]-v1[0], origin[1]-v1[1], origin[2]-v1[2])
    u = f * (s[0]*h[0] + s[1]*h[1] + s[2]*h[2])
    if u < 0.0 or u > 1.0: return False
    q = (s[1]*e1[2]-s[2]*e1[1], s[2]*e1[0]-s[0]*e1[2], s[0]*e1[1]-s[1]*e1[0])
    v = f * (direction[0]*q[0] + direction[1]*q[1] + direction[2]*q[2])
    if v < 0.0 or u + v > 1.0: return False
    t = f * (e2[0]*q[0] + e2[1]*q[1] + e2[2]*q[2])
    return t >= 0.0
```

## Subtopics

### [Cube SDF Grid Construction](4883-cube-sdf-grid-construction.md)
Constructs a discrete Signed Distance Field (SDF) grid for a cube centered in the grid using analytical distance formulas for interior and exterior voxels. It differs from its sibling [Sphere SDF Grid Construction](4895-sphere-sdf-grid-construction.md) by using box-based min/max operations rather than spherical symmetry and Euclidean distance from the center [G].

### [Naive Jumping Farthest Away (JFA)](7621-naive-jumping-farthest-away-jfa.md)
Naive Jumping Farthest Away (JFA) is a GPU-based algorithm for computing the Signed Distance Field (SDF) and the position of the closest surface point for a dense 3D voxel grid. It solves the problem of efficiently propagating distance information from known surface voxels to empty space using a multi-pass approach where the search radius $K$ is halved in each iteration. It differs from its sibling [SDF Voxel Grid Generation (Brute Force)](15296-sdf-voxel-grid-generation-brute-force.md) by avoiding per-voxel distance calculations to all primitives, instead relying on neighbor propagation, and from [Sequential Jumping Farthest Away (JFA)](7637-sequential-jumping-farthest-away-jfa.md) by its specific GPU kernel structure and lack of explicit sequential ordering constraints.

### [General Mesh SDF and Occupancy Voxelization](10658-general-mesh-sdf-and-occupancy-voxelization.md)
This method converts a solid boundary representation into a regular volumetric occupancy grid and optionally a signed-distance field (SDF). It solves the problem of discretizing continuous CAD geometry into a dense 3D grid suitable for downstream applications such as 3D-print lattice generation, finite element meshing, and collision queries. Unlike core B-rep operations, this is an application-level capability that relies on tessellated mesh data rather than exact analytical surfaces. It builds on [Dense Volume SDF Generation](4499-dense-volume-sdf-generation.md) and differs from [Cube SDF Grid Construction](4883-cube-sdf-grid-construction.md) and [Naive Jumping Farthest Away (JFA)](7621-naive-jumping-farthest-away-jfa.md) by operating directly on arbitrary tessellated meshes rather than axis-aligned primitives or distance transforms.

### [Volumetric Distance Function Computation](10838-volumetric-distance-function-computation.md)
Volumetric Distance Function Computation populates a voxel grid containing surface-intersecting and empty voxels with distance values, transforming it into a dense Signed Distance Field (SDF) where every voxel stores the distance from its center to the nearest point on the surface. It sets itself apart from simpler binary voxelization by providing continuous distance values, and from brute-force nearest-neighbor searches by using efficient multi-pass sweeping algorithms to propagate distance information across the grid. It builds on [Dense Volume SDF Generation](4499-dense-volume-sdf-generation.md) and differs from siblings like [Cube SDF Grid Construction](4883-cube-sdf-grid-construction.md) and [Naive Jumping Farthest Away (JFA)](7621-naive-jumping-farthest-away-jfa.md) by relying on directional propagation sweeps rather than local neighborhood sampling or ray casting.

### [SDF Voxel Grid Generation (Brute Force)](15296-sdf-voxel-grid-generation-brute-force.md)
This method generates a dense Signed Distance Field (SDF) by explicitly computing the distance from every voxel in a 3D grid to the nearest surface of an input triangle mesh. It converts a polygonal representation into a continuous scalar field suitable for raymarching or simulation. Unlike hierarchical methods, this approach guarantees exact distance values for the grid resolution by iterating through all mesh triangles for each voxel, resulting in high accuracy at the cost of quadratic computational complexity.

### Fast-sweeping Godunov SDF Voxelization
Conversion of the synthesized heightfield into a Signed Distance Field (SDF) volume using a fast-sweeping Godunov scheme for redistancing [S4, unofficial]. It operates on domains up to $100 \times 64 \times 100$ meters with resolutions up to $288^2$-class grids (~24 million cells) [S4, unofficial]. Pitfalls include "Phantom Boreholes" (deep interior sign flips caused by clamping), solved by band-fading column-delta bakes that linearly fade to zero at 5-voxel depth, and "Sign Spikes" (isolated 1-cell sign spikes), solved by a de-speckle pass [S4, unofficial]. Post-erosion verification shows mean $|\nabla d| \approx 0.96$, confirming the field remains a true distance field [S4, unofficial].

### Jump Flooding Algorithm
An algorithm paired with voxel grids to allow for rapid generation of signed distance fields [S5, unofficial]. It enables generation of SDFs in under a second for meshes with over 14K triangles [S5, unofficial].

## Operating characteristics
*   **Time Complexity:** $O(V \cdot H \cdot W \cdot D)$ for brute-force per-voxel triangle intersection, where $V$ is the number of vertices/triangles and $H,W,D$ are grid dimensions [S2, unofficial]. Optimized variants reduce computation by avoiding per-voxel triangle tests, relying on neighbor propagation or sweeping [S4, S5, unofficial].
*   **Memory Complexity:** $O(H \cdot W \cdot D)$ for the dense grid [S3].
*   **Performance:** Brute-force is feasible for small to medium meshes and low resolutions (e.g., $64^3$) [S2, unofficial][S3]. High resolutions (e.g., $288^2$-class grids) require optimized methods like JFA or fast-sweeping Godunov schemes [S4, S5, unofficial].
*   **Strengths:** Provides exact distance values for the grid resolution; suitable for simulation and marching cubes [S3].
*   **Limitations:** High memory usage for dense grids; brute-force is slow for large meshes [S2, unofficial]. Low resolution leads to poor reconstruction quality [S2, unofficial].
*   **When to Use:** When full volumetric access is required, or for small/medium meshes where simplicity is preferred [S3].
*   **When Not to Use:** For very large meshes or high-resolution grids where memory or time is constrained; consider sparse narrow-band methods or hierarchical representations [S1, unofficial].

## Background
Dense Volume SDF Generation is a fundamental technique in computer graphics for converting polygonal meshes into volumetric representations [S1, unofficial][S3]. It is used for simulation, remeshing, and exporting volumes to machine learning models [S3]. The method has been implemented in libraries like OpenVDB and custom tools like `mesh2volume` and `meshlib` [S1, unofficial][S3]. GPU-based optimizations using Vulkan have enabled rapid SDF generation for complex scenes [S5, unofficial].

## Sources
[S1] zzilch/Mesh2Volume, https://github.com/zzilch/Mesh2Volume, fetched 2026-10-26 (unofficial)
[S2] Mesh Voxelization - GitHub, https://github.com/davidstutz/mesh-voxelization, fetched 2026-10-26 (unofficial)
[S3] Mesh to SDF (Signed Distance Field) Library for Python & C++, https://meshlib.io/feature/mesh-to-sdf/, fetched 2026-10-30
[S4] Frontier: SDF terrain generator — multifractal mountain + SDF-native hydraulic erosion + SAT maps, https://github.com/eosclient0001-rgb/Frontier/pull/2, fetched 2026-10-26 (unofficial)
[S5] PDF Generating Signed Distance Fields from Triangle Meshes using Vulkan ..., https://williamwhitehouse.dev/assets/projects/2023/sdf-gen/gen-sdf-from-meshes-using-vulkan-compute-report.pdf, fetched 2026-10-30 (unofficial)
