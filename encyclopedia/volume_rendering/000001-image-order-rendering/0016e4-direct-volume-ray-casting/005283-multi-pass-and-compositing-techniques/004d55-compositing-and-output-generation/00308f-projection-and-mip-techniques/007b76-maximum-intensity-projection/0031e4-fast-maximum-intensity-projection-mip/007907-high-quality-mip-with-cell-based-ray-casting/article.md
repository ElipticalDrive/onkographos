# High-Quality MIP with Cell-Based Ray Casting
Also called: Parallel Projection High-Quality MIP
## Overview
This method generates high-quality Maximum Intensity Projections (MIP) by treating volume data as a grid of cells with trilinear interpolation, rather than discrete voxels [S1, unofficial]. It solves the performance bottleneck of software-based high-quality MIP by using preprocessing to eliminate non-contributing cells and resorting cells by maximum value, achieving a speedup of 1-2 orders of magnitude over comparable voxel-based approaches [S1, unofficial]. Unlike its sibling [Fast Maximum Intensity Projection (MIP)](6635-fast-maximum-intensity-projection-mip.md) which uses shear-warp projection, this method uses direct ray casting to allow arbitrary image sizes and oversampling while maintaining high visual fidelity through interpolation [S1, unofficial].
## How it works
**Inputs:**
- Volume dataset $V$ represented as a regular 3D grid of samples [S1, unofficial].
- Camera parameters defining the viewing direction and image plane [G].
- Image resolution (width, height) and optional oversampling factor [S1, unofficial].

**Outputs:**
- 2D MIP image where each pixel contains the maximum intensity value along the corresponding ray [S1, unofficial].

**Data Structures:**
- **Cell Grid:** The volume is interpreted as a regular grid of cells [S1, unofficial]. Each cell is defined by 8 vertex samples from the volume data [S1, unofficial].
- **Cell Maximums:** A precomputed value $C_{max}$ for each cell, defined as the maximum of its 8 vertex samples [S1, unofficial].
- **Resorted Cell List:** A list of all cells sorted in descending order of their $C_{max}$ values [S1, unofficial].
- **Direction Clusters:** 12 sets of cells pre-identified as non-contributing for specific viewing direction clusters, used for early elimination [S1, unofficial].

**Steps:**
1. **Preprocessing (Offline/Setup):**
   - Identify empty regions or non-contributing cells based on 12 clusters of viewing directions [S1, unofficial]. Mark these cells to be skipped during rendering [S1, unofficial].
   - Compute $C_{max}$ for every cell in the volume [S1, unofficial].
   - Sort all cells into a list such that cells with higher $C_{max}$ appear first [S1, unofficial].
2. **Ray Casting (Per Pixel):**
   - For each pixel in the output image, define a continuous ray passing through the pixel center into the volume [S1, unofficial].
   - Initialize the ray maximum $R_{max} = -\infty$ [G].
   - Initialize a lower-bound estimation $L_{bound}$ for the ray maximum [S1, unofficial]. This must be computed for each new viewing direction [S1, unofficial].
3. **Cell Evaluation Loop:**
   - Iterate through the resorted cell list [S1, unofficial].
   - **Skip Check 1:** If the current cell is marked as non-contributing for the current viewing direction cluster, skip it [S1, unofficial].
   - **Skip Check 2:** If $C_{max} \le R_{max}$, skip the cell [S1, unofficial]. Since cells are sorted by $C_{max}$, if the current cell's maximum is not greater than the found ray maximum, no subsequent cell (which has an equal or lower $C_{max}$) can contribute to a higher maximum [S1, unofficial].
   - **Skip Check 3:** If $C_{max} \le L_{bound}$, skip the cell [S1, unofficial]. This allows skipping cells encountered *before* the true maximum if their potential maximum is lower than a known lower bound [S1, unofficial].
   - **Intersection Test:** If the ray intersects the current cell, perform a fast estimation of the maximum value along the ray segment within the cell [S1, unofficial].
   - **Trilinear Interpolation:** If the estimated maximum is greater than $R_{max}$, perform full trilinear interpolation along the ray segment within the cell to find the precise maximum value [S1, unofficial].
   - **Update:** If the interpolated maximum $V_{max} > R_{max}$, update $R_{max} = V_{max}$ [G].
4. **Output:**
   - Store $R_{max}$ as the value for the current pixel [G].

**Formulas:**
- Cell Maximum: $C_{max} = \max(v_1, v_2, \dots, v_8)$, where $v_i$ are the 8 vertex samples of the cell [S1, unofficial].
- Trilinear Interpolation: For a point $P$ inside a cell with corner values $v_{ijk}$ and local coordinates $(u,v,w) \in [0,1]^3$:
  $$ I(P) = \sum_{i,j,k \in \{0,1\}} v_{ijk} \cdot w_i(u) \cdot w_j(v) \cdot w_k(w) $$
  where $w_0(t) = 1-t$ and $w_1(t) = t$ [G].

**Parameters:**
- Number of direction clusters: 12 [S1, unofficial].
- Typical elimination rate: $> 66\%$ of cells eliminated during preprocessing [S1, unofficial].

**Edge Cases and Pitfalls:**
- **Precision:** Trilinear interpolation assumes linear variation between vertices, which may smooth sharp discontinuities [G].
- **Lower Bound Estimation:** An inaccurate $L_{bound}$ can lead to skipping cells that contain the true maximum [S1, unofficial]. It must be computed for each new viewing direction to remain valid [S1, unofficial].
- **Empty Regions:** Requires distance volumes or similar preprocessing to identify empty regions for optimal skipping [S1, unofficial].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def compute_mip_cell_based(volume, camera, image_width, image_height):
    # Preprocessing: Build cell grid and compute C_max
    cells = []
    for z in range(volume.depth - 1):
        for y in range(volume.height - 1):
            for x in range(volume.width - 1):
                verts = [
                    volume[x, y, z], volume[x+1, y, z], volume[x, y+1, z], volume[x+1, y+1, z],
                    volume[x, y, z+1], volume[x+1, y, z+1], volume[x, y+1, z+1], volume[x+1, y+1, z+1]
                ]
                cells.append({'x': x, 'y': y, 'z': z, 'verts': verts, 'c_max': max(verts)})

    # Identify non-contributing cells for 12 direction clusters
    # [Comment: The exact algorithm for generating 12 direction clusters and marking cells is not provided in the sources.]
    non_contributing_sets = {} # View-dependent mapping

    # Resort cells by c_max descending
    sorted_cells = sorted(cells, key=lambda c: c['c_max'], reverse=True)

    image = [[0.0] * image_width for _ in range(image_height)]

    for y in range(image_height):
        for x in range(image_width):
            ray_origin, ray_direction = camera.get_ray(x, y)
            ray_max = float('-inf')
            lower_bound = estimate_lower_bound(ray_direction, sorted_cells) # [G] Heuristic bound

            for cell in sorted_cells:
                # Skip non-contributing cells
                if cell in non_contributing_sets.get(camera.view_cluster, set()):
                    continue

                # Skip if cell max is not better than current ray max
                if cell['c_max'] <= ray_max:
                    break # Optimization: since sorted, no further cell can beat ray_max

                # Skip if cell max is not better than lower bound
                if cell['c_max'] <= lower_bound:
                    continue

                # Check ray-cell intersection (slab method)
                t_min, t_max = ray_cell_intersection(ray_origin, ray_direction, cell)
                if t_min is not None:
                    # Fast estimation of max along ray segment in cell
                    est_max = fast_estimate_max_along_ray(ray_origin, ray_direction, cell)

                    if est_max > ray_max:
                        # Perform trilinear interpolation to find precise max
                        local_max = trilinear_max_along_segment(ray_origin, ray_direction, cell, t_min, t_max)
                        if local_max > ray_max:
                            ray_max = local_max

            image[y][x] = ray_max

    return image

def estimate_lower_bound(ray_direction, sorted_cells):
    # [G] Simple heuristic: return a fraction of the global maximum or 0.0 if unknown
    return 0.0

def ray_cell_intersection(origin, direction, cell):
    # Standard AABB slab intersection for a unit cell
    x, y, z = cell['x'], cell['y'], cell['z']
    
    # X slab
    if direction[0] == 0:
        if origin[0] < x or origin[0] > x + 1: return None, None
        tmin_x, tmax_x = float('-inf'), float('inf')
    else:
        tmin_x = (x - origin[0]) / direction[0]
        tmax_x = (x + 1 - origin[0]) / direction[0]
        if tmin_x > tmax_x: tmin_x, tmax_x = tmax_x, tmin_x

    # Y slab
    if direction[1] == 0:
        if origin[1] < y or origin[1] > y + 1: return None, None
        tmin_y, tmax_y = float('-inf'), float('inf')
    else:
        tmin_y = (y - origin[1]) / direction[1]
        tmax_y = (y + 1 - origin[1]) / direction[1]
        if tmin_y > tmax_y: tmin_y, tmax_y = tmax_y, tmin_y

    if tmin_x > tmax_y or tmin_y > tmax_x: return None, None
    tmin = max(tmin_x, tmin_y)
    tmax = min(tmax_x, tmax_y)

    # Z slab
    if direction[2] == 0:
        if origin[2] < z or origin[2] > z + 1: return None, None
        tmin_z, tmax_z = float('-inf'), float('inf')
    else:
        tmin_z = (z - origin[2]) / direction[2]
        tmax_z = (z + 1 - origin[2]) / direction[2]
        if tmin_z > tmax_z: tmin_z, tmax_z = tmax_z, tmin_z

    if tmin > tmax_z or tmin_z > tmax: return None, None
    tmin = max(tmin, tmin_z)
    tmax = min(tmax, tmax_z)

    return tmin, tmax

def fast_estimate_max_along_ray(origin, direction, cell):
    # [G] Fast upper-bound estimate using the precomputed cell maximum
    return cell['c_max']

def trilinear_max_along_segment(origin, direction, cell, t_start, t_end):
    # [G] Sample endpoints and midpoint along the ray segment within the cell
    t_vals = [t_start, (t_start + t_end) / 2.0, t_end]
    max_val = float('-inf')
    for t in t_vals:
        point = (origin[0] + t * direction[0], origin[1] + t * direction[1], origin[2] + t * direction[2])
        val = trilinear_interpolate(point, cell)
        if val > max_val:
            max_val = val
    return max_val

def trilinear_interpolate(point, cell):
    u = point[0] - cell['x']
    v = point[1] - cell['y']
    w = point[2] - cell['z']
    u = max(0.0, min(1.0, u))
    v = max(0.0, min(1.0, v))
    w = max(0.0, min(1.0, w))
    
    v000, v100, v010, v110 = cell['verts'][0], cell['verts'][1], cell['verts'][2], cell['verts'][3]
    v001, v101, v011, v111 = cell['verts'][4], cell['verts'][5], cell['verts'][6], cell['verts'][7]
    
    v00 = v000 + u * (v100 - v000)
    v01 = v010 + u * (v110 - v010)
    v10 = v001 + u * (v101 - v001)
    v11 = v011 + u * (v111 - v011)
    
    v0 = v00 + v * (v01 - v00)
    v1 = v10 + v * (v11 - v10)
    
    return v0 + w * (v1 - v0)
```
## Operating characteristics
- **Time Complexity:** $O(N \cdot K)$, where $N$ is the number of pixels and $K$ is the average number of cells evaluated per ray [S1, unofficial]. $K$ is significantly reduced by preprocessing and resorting [S1, unofficial].
- **Memory Complexity:** $O(V)$, where $V$ is the number of cells, to store cell maximums and sorted lists [G].
- **Performance:** Achieves 1-2 orders of magnitude speedup over software-based high-quality MIP [S1, unofficial]. Typically eliminates $> 66\%$ of cells during preprocessing [S1, unofficial].
- **Strengths:** High quality due to trilinear interpolation; fast due to cell-based skipping and resorting; supports arbitrary image sizes and oversampling [S1, unofficial].
- **Limitations:** Requires preprocessing step; lower-bound estimation must be accurate to avoid incorrect skipping; not suitable for dynamic volumes without recomputing cell maximums [G].
- **When to use:** When high-quality MIP is required and performance is critical, especially for static volumes [G].
- **When not to use:** For dynamic volumes where preprocessing overhead is prohibitive, or when voxel-based approximation is sufficient [G].
## Background
This method was presented in a dissertation by [S1, unofficial]. It addresses the inefficiency of previous voxel-based MIP approaches where local maxima were evaluated before the global maximum, and unnecessary evaluations occurred on rising slopes [S1, unofficial]. By working on cells and using trilinear interpolation, it achieves higher quality than voxel-based methods while maintaining speed through advanced culling techniques [S1, unofficial].
## Sources
[S1] Real-Time Volume Visualization on Low-End Hardware, https://doi.org/10.2312/diss.20018143, fetched 2026-10-26 (unofficial)
