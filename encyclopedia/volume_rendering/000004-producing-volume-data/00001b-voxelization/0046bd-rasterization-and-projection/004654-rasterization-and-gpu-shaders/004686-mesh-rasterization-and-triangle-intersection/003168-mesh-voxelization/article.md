# Mesh Voxelization
Also called: Mesh Voxelisation

## Overview
Mesh Voxelization converts a continuous polygon mesh (typically STL or OBJ) into a discrete 3D grid of voxels, determining occupancy for each cell to create a volumetric representation [S2][S4, S5, unofficial]. It solves the problem of translating boundary representations (BREP) or tessellated models into a format suitable for voxel-based rendering, simulation (e.g., FLUKA), or 3D printing [S2][S5, unofficial]. Unlike [Template-based Voxelization](7964-template-based-voxelization.md) which relies on pre-defined shapes, or [Triangle Rendering with Thickness](12908-triangle-rendering-with-thickness.md) which approximates volume via extrusion, Mesh Voxelization explicitly tests geometric containment, often using ray casting from voxel centers to distinguish interior from exterior space [S3, S6, unofficial]. It relies on 3D ray-triangle intersection algorithms, notably the Möller–Trumbore test, to evaluate spatial occupancy [S4, unofficial].

## How it works
**Inputs:**
*   Mesh geometry: List of triangles defined by vertices $(V_1, V_2, V_3)$ in 3D space [S4, S6, unofficial].
*   Resolution: Voxel spacing $r$ (float) or grid dimensions $(N_x, N_y, N_z)$ [S2][S6, unofficial].
*   Parameters: `fill_interior` (bool), `surface_only` (bool), `narrow_band` (float, optional), `samples` (int, optional for open meshes) [S5, S6, unofficial].

**Outputs:**
*   Voxel Grid: A 3D array or list of occupied voxel centers/coordinates [S4, S5, S6, unofficial].
*   Optional: Signed Distance Field (SDF) values or material labels [S6, unofficial].

**Data Structures:**
*   **Voxel Grid:** A 3D boolean array or sparse list. If dense, dimensions are $N_x \times N_y \times N_z$ [S4, S5, S6, unofficial].
*   **Bounding Box:** Axis-aligned bounding box (AABB) defined by `bbMin` and `bbMax` computed from mesh vertices [S4, S6, unofficial].
*   **Ray:** Defined by origin $O$ and direction $D$ [S4, S6, unofficial].

**Steps:**

1.  **Domain Definition:**
    Compute the bounding box of the mesh:
    $$ \text{bbMin} = \min(\text{vertices}), \quad \text{bbMax} = \max(\text{vertices}) $$
    Determine grid dimensions based on resolution $r$:
    $$ N_x = \lceil \frac{\text{bbMax}_x - \text{bbMin}_x}{r} \rceil, \quad N_y = \lceil \frac{\text{bbMax}_y - \text{bbMin}_y}{r} \rceil, \quad N_z = \lceil \frac{\text{bbMax}_z - \text{bbMin}_z}{r} \rceil $$
    If `narrow_band` is provided, expand bounds:
    $$ \text{bbMin}' = \text{bbMin} - \text{narrow\_band}, \quad \text{bbMax}' = \text{bbMax} + \text{narrow\_band} $$
    [S6, unofficial]

2.  **Surface Occupancy (Optional/Pre-computation):**
    If required, determine which voxels intersect the mesh surface. This can be done via rasterization or ray casting from voxel centers to the mesh [S3, S4, unofficial].
    $$ \text{occ}_{\text{surface}}[i,j,k] = \text{voxelize\_surface}(mesh, r) $$
    [S3, unofficial]

3.  **Interior/Exterior Determination (Ray Casting):**
    For each voxel center $P_{ijk}$, determine if it is inside the mesh [S6, unofficial].
    
    *   **Closed Meshes:** Cast a ray from $P_{ijk}$ in a fixed direction (e.g., $+X$) or multiple directions. Count intersections with mesh triangles.
        *   **Odd-Even Rule:** If the number of intersections is odd, the point is inside.
            $$ \text{is\_inside} = (\text{intersections} \pmod 2 \neq 0) $$
            [S6, unofficial]
        *   **Double-Thick Meshes:** For meshes with double-sided geometry (e.g., thin shells), check:
            $$ \text{is\_inside} = ((\text{intersections} / 2) \pmod 2 == 1) $$
            [S4, unofficial]
    
    *   **Open/Incomplete Meshes:** A single ray may yield incorrect results due to gaps. Use multiple random sample directions. Vote for the majority result (inside/outside) [S4, unofficial].
        *   Generate $S$ sample directions using spherical coordinates:
            $$ \theta = 2\pi \cdot \text{rand}(), \quad z = 2 \cdot \text{rand}() - 1 $$
            $$ D_x = \sqrt{1-z^2} \cos(\theta), \quad D_y = \sqrt{1-z^2} \sin(\theta), \quad D_z = \sqrt{1-z^2} \cos(\theta) $$
            *(Note: Source [S4, unofficial] uses $\cos(\theta)$ for both $x$ and $z$ components; this is a specific implementation detail, potentially a typo for $\sin(\theta)$ on one axis, but cited as is.)*
        *   Count "inside" votes across samples [S4, unofficial].

    *   **Ray-Triangle Intersection:** Use the Möller–Trumbore algorithm for each triangle in the mesh [S4, unofficial].
        Let $e_1 = V_2 - V_1$, $e_2 = V_3 - V_1$, $h = D \times e_2$, $a = e_1 \cdot e_1$, $f = 1 / (e_1 \cdot h)$.
        $$ u = (P_{ijk} - V_1) \cdot h \cdot f $$
        $$ v = (D \times (P_{ijk} - V_1)) \cdot e_1 \cdot f $$
        $$ t = e_2 \cdot (P_{ijk} - V_1) \cdot f $$
        Intersection if $0 \le u \le 1$, $0 \le v \le 1$, $u+v \le 1$, and $t > \epsilon$ [S4, unofficial].
        
        *Precision Pitfall:* To prevent re-hitting the same face due to floating-point errors, advance the ray origin by a small epsilon (e.g., $10^{-4}$) after each intersection. Sort intersection distances to handle precision-induced ordering errors [S6, unofficial].

4.  **Combine Occupancy:**
    $$ \text{occ}[i,j,k] = \text{occ}_{\text{surface}}[i,j,k] \lor \text{is\_inside}[i,j,k] $$
    [S3, unofficial]

5.  **Interior Filling (Optional):**
    If `fill_interior` is true and the mesh is closed, fill enclosed empty voxels. This can be done via flood fill from outside or by checking parity in all three axes (3D scan-fill) and taking the intersection of results to eliminate singular point errors [S5, S8, unofficial].
    [S5, unofficial]

6.  **SDF Computation (Optional):**
    Compute Signed Distance Field for occupied voxels:
    $$ d = \text{mesh.distance}(P_{ijk}) $$
    $$ \text{SDF} = \begin{cases} -d & \text{if is\_inside} \\ d & \text{otherwise} \end{cases} $$
    Apply `narrow_band` filter: keep voxel if $|\text{SDF}| \le \text{narrow\_band}$ or if `surface_only` is true [S6, unofficial].

**Pseudocode:**

> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import math
import random

def dot(a, b):
    return a[0]*b[0] + a[1]*b[1] + a[2]*b[2]

def cross(a, b):
    return [a[1]*b[2] - a[2]*b[1], a[2]*b[0] - a[0]*b[2], a[0]*b[1] - a[1]*b[0]]

def mesh_voxelization(mesh, resolution, fill_interior=True, surface_only=False, narrow_band=0.0, samples=1):
    """
    Voxelize a mesh into a grid.
    mesh: List of triangles, each triangle is [v1, v2, v3] where v is [x,y,z]
    resolution: float, voxel spacing
    fill_interior: bool, fill enclosed volumes
    surface_only: bool, only keep voxels intersecting surface
    narrow_band: float, distance threshold for SDF filtering
    samples: int, number of ray directions for open mesh handling
    """
    # 1. Compute Bounding Box
    all_vertices = [v for tri in mesh for v in tri]
    bb_min = [min(v[i] for v in all_vertices) for i in range(3)]
    bb_max = [max(v[i] for v in all_vertices) for i in range(3)]
    
    # Expand bounds if narrow_band is used
    if narrow_band > 0:
        bb_min = [b - narrow_band for b in bb_min]
        bb_max = [b + narrow_band for b in bb_max]
        
    # 2. Compute Grid Dimensions
    grid_x = int(math.ceil((bb_max[0] - bb_min[0]) / resolution))
    grid_y = int(math.ceil((bb_max[1] - bb_min[1]) / resolution))
    grid_z = int(math.ceil((bb_max[2] - bb_min[2]) / resolution))
    
    # Initialize grid
    grid = [[[False for _ in range(grid_z)] for _ in range(grid_y)] for _ in range(grid_x)]
    
    # 3. Iterate over Voxels
    for ix in range(grid_x):
        for iy in range(grid_y):
            for iz in range(grid_z):
                # Compute voxel center
                cx = bb_min[0] + (ix + 0.5) * resolution
                cy = bb_min[1] + (iy + 0.5) * resolution
                cz = bb_min[2] + (iz + 0.5) * resolution
                point = [cx, cy, cz]
                
                # 4. Ray Casting for Inside/Outside
                directions = []
                if samples > 1:
                    for _ in range(samples):
                        theta = 2 * math.pi * random.random()
                        z = 2 * random.random() - 1
                        r_xy = math.sqrt(1 - z*z)
                        dx = r_xy * math.cos(theta)
                        dy = r_xy * math.sin(theta)
                        dz = r_xy * math.cos(theta) # Note: Source [S4, unofficial] uses cos for z
                        directions.append([dx, dy, dz])
                else:
                    directions.append([1.0, 0.0, 0.0]) # Default +X
                
                inside_votes = 0
                for dir in directions:
                    intersections = 0
                    current_ray_origin = point
                    
                    # Cast ray, limit iterations to prevent infinite loops on degenerate cases
                    for _ in range(100000): 
                        hit = False
                        min_t = float('inf')
                        hit_point = None
                        
                        for tri in mesh:
                            v1, v2, v3 = tri
                            e1 = [v2[k]-v1[k] for k in range(3)]
                            e2 = [v3[k]-v1[k] for k in range(3)]
                            h = cross(dir, e2)
                            det = dot(e1, h)
                            
                            if abs(det) < 1e-8:
                                continue
                                
                            inv_det = 1.0 / det
                            s = [current_ray_origin[k]-v1[k] for k in range(3)]
                            u = dot(s, h) * inv_det
                            v_test = dot(dir, cross(s, e1)) * inv_det
                            t_val = dot(e2, cross(s, e1)) * inv_det
                            
                            if 0 <= u <= 1 and 0 <= v_test <= 1 and u + v_test <= 1 and t_val > 1e-8:
                                if t_val < min_t:
                                    min_t = t_val
                                    hit = True
                                    hit_point = [current_ray_origin[k] + min_t * dir[k] for k in range(3)]
                        
                        if hit:
                            intersections += 1
                            # Advance ray to avoid re-hitting
                            current_ray_origin = [hit_point[k] + 1e-4 * dir[k] for k in range(3)]
                        else:
                            break # No more intersections in this direction
                    
                    # Parity check
                    if intersections % 2 != 0:
                        inside_votes += 1
                
                # Determine if inside (majority vote for open meshes)
                is_inside = inside_votes > len(directions) / 2
                
                grid[ix][iy][iz] = is_inside

    # 5. Interior Filling (Simple Flood Fill from Outside)
    if fill_interior:
        # Create a padded grid to handle boundaries
        padded_grid = [[[False for _ in range(grid_z+2)] for _ in range(grid_y+2)] for _ in range(grid_x+2)]
        for ix in range(grid_x):
            for iy in range(grid_y):
                for iz in range(grid_z):
                    padded_grid[ix+1][iy+1][iz+1] = grid[ix][iy][iz]
        
        # Flood fill from (0,0,0) in padded grid
        queue = [(0,0,0)]
        visited = set([(0,0,0)])
        while queue:
            x, y, z = queue.pop(0)
            for dx, dy, dz in [(1,0,0), (-1,0,0), (0,1,0), (0,-1,0), (0,0,1), (0,0,-1)]:
                nx, ny, nz_idx = x+dx, y+dy, z+dz
                if 0 <= nx < grid_x+2 and 0 <= ny < grid_y+2 and 0 <= nz_idx < grid_z+2:
                    if (nx, ny, nz_idx) not in visited and not padded_grid[nx][ny][nz_idx]:
                        visited.add((nx, ny, nz_idx))
                        queue.append((nx, ny, nz_idx))
        
        # Fill remaining empty voxels that were not visited (i.e., inside)
        for ix in range(grid_x):
            for iy in range(grid_y):
                for iz in range(grid_z):
                    if not padded_grid[ix+1][iy+1][iz+1]:
                        if (ix+1, iy+1, iz+1) not in visited:
                            grid[ix][iy][iz] = True

    # 6. Extract Results
    voxel_centers = []
    for ix in range(grid_x):
        for iy in range(grid_y):
            for iz in range(grid_z):
                if grid[ix][iy][iz]:
                    cx = bb_min[0] + (ix + 0.5) * resolution
                    cy = bb_min[1] + (iy + 0.5) * resolution
                    cz = bb_min[2] + (iz + 0.5) * resolution
                    voxel_centers.append([cx, cy, cz])
                    
    return voxel_centers
```

## Subtopics

### [Solid Voxelization based on Octree](2062-solid-voxelization-based-on-octree.md)
Solid Voxelization based on Octree converts a polygon mesh into a voxelized octree representation by recursively partitioning space and checking for intersections with triangles. It builds on [Mesh Voxelization](6514-mesh-voxelization.md) by using an adaptive octree structure instead of a fixed grid, allowing for efficient handling of sparse scenes and varying detail levels. It uses axis-aligned bounding box (AABB) overlap tests during subdivision and ray casting for sign determination and empty leaf classification.

### Solid Voxelization via 3D Scan-Fill
An extension of surface voxelization for closed objects that fills the inner region of the object using a 3D scan-filling operation [S8, unofficial]. It traverses the volume slice by slice and line by line, maintaining an inside/outside flag for each scan line that toggles when spanning a voxel intersecting the object boundary [S8, unofficial]. It performs scan-filling along all three axis directions and checks the common voxels across all three results to eliminate errors from singular points [S8, unofficial].

## Operating characteristics
*   **Time Complexity:** $O(N \cdot M)$ where $N$ is the number of voxels and $M$ is the number of triangles, if naively intersecting every ray with every triangle [S4, unofficial]. Spatial acceleration structures (BVH, Grid) reduce this to $O(N \log M)$ or better [S4, unofficial].
*   **Memory Complexity:** $O(N)$ for the voxel grid. High resolutions (e.g., $512^3$) can consume significant memory (e.g., 4.7 GB for a 256 resolution OBJ output with >67 million vertices) [S4, unofficial].
*   **Performance:** GPU acceleration (CUDA) provides massive speedups (400-2750x) compared to CPU [S4, unofficial]. A teapot with 9000 triangles at $512^3$ resolution took 15 seconds on CPU [S4, unofficial].
*   **Strengths:** Handles complex, arbitrary geometries that CSG cannot [S2]. Flexible resolution [S2].
*   **Limitations:** "Staircase" effect on curved surfaces; requires high resolution for accuracy [S2]. Double-thick or open meshes require special handling (multiple samples, parity rules) [S4, S6, unofficial]. STL export introduces surface/angle deviations [S2].
*   **When to use:** When importing CAD meshes into voxel-based simulators (FLUKA) or 3D printing workflows [S2].
*   **When not to use:** For smooth, analytic surfaces where SDFs are preferred [S6, unofficial].

## Background
The method addresses the need to convert CAD boundary representations (BREP) and tessellated meshes into voxel grids for simulation and 3D printing workflows [S2][S5, unofficial]. It is used in physics simulations (e.g., FLUKA), additive manufacturing validation, and spatial analysis [S2][S5, unofficial]. The method evolved from simple rasterization techniques to robust ray-casting algorithms, leveraging GPU acceleration for real-time performance [S4, unofficial]. The Möller–Trumbore algorithm is a standard component for efficient ray-triangle intersection in this context [S4, unofficial].

## Sources
[S1] Versatile volumetric additive manufacturing with 3D ray tracing, https://opg.optica.org/abstract.cfm?uri=oe-31-4-5531, fetched 2026-10-25
[S2] A simple method to import CAD mesh format models in FLUKA., https://doi.org/10.1002/acm2.14107, fetched 2026-10-26
[S3] autonomousvision/differentiable_volumetric_rendering, https://github.com/autonomousvision/differentiable_volumetric_rendering, fetched 2026-10-26 (unofficial)
[S4] kctess5/voxelizer, https://github.com/kctess5/voxelizer, fetched 2026-10-26 (unofficial)
[S5] Guda108/3D-Voxelization-GUI, https://github.com/Guda108/3D-Voxelization-GUI, fetched 2026-10-27 (unofficial)
[S6] voxelizer-rs, https://github.com/lhemerly/voxelizer-rs, fetched 2026-10-28 (unofficial)
[S7] Simple visualization techniques for die casting part and die design. Final report, July 1, 1995--September 30, 1997, https://digital.library.unt.edu/ark:/67531/metadc690873/?q=voxelization triangle mesh, fetched 2026-10-28 (unofficial)
[S8] (PDF) Real-time Voxelization for Complex Models, https://www.researchgate.net/publication/252533918_Real-time_Voxelization_for_Complex_Models, fetched 2026-11-03 (unofficial)
