# Anisotropic Grid Resolution for Ray Traversal

Also called: Anisotropic Grid Resolution for Radiation Walk, Anisotropic Voxel Grid Traversal, Directional Grid Optimization

## Overview
Anisotropic Grid Resolution is a technique to optimize the cost of grid-based ray traversal by aligning voxel dimensions with the primary direction of ray travel, reducing the number of voxel steps required to traverse empty space [S1, unofficial]. Unlike uniform grids where every voxel is the same size, anisotropic grids allow empty space to be crossed in fewer steps along the travel axis, directly reducing the walk cost which is proportional to distance travelled divided by voxel size [S1, unofficial]. It sets itself apart from siblings like [Binary Grid Ray Traversal Initialization](12500-binary-grid-ray-traversal-initialization.md) by modifying the grid's geometric definition rather than the traversal algorithm's step logic [S1, unofficial].

## How it works
**Inputs and Outputs:**
- Input: The bounding volume of the scene, the distribution of ray origins and directions (or a representative sample), and the target total number of voxels (or memory budget) [S1, unofficial].
- Output: A grid definition with anisotropic voxel dimensions $(dx, dy, dz)$ [S1, unofficial].

**Data Structures:**
The grid is defined by its dimensions $(N_x, N_y, N_z)$ and physical extents $(L_x, L_y, L_z)$ [S1, unofficial]. The voxel sizes are:
$$ dx = \frac{L_x}{N_x}, \quad dy = \frac{L_y}{N_y}, \quad dz = \frac{L_z}{N_z} $$
Unlike a uniform grid where $dx \approx dy \approx dz$, here the dimensions are optimized based on ray statistics [S1, unofficial].

**Steps:**
1. **Analyze Ray Distribution:** Determine the dominant axis of travel for the ray population [S1, unofficial]. For example, in a chamber with pipe cells, rays may travel primarily along the axial direction [S1, unofficial].
2. **Determine Dominant Axis:** Identify the axis along which rays travel the longest distance or have the highest density [S1, unofficial]. Let this be the "axial" direction (e.g., $x$) and the others be "perpendicular" (e.g., $y, z$) [S1, unofficial].
3. **Size Grid Anisotropically:** Use coarser voxels along the dominant travel axis [S1, unofficial]. This reduces the number of steps required to traverse the length of the scene for rays aligned with that axis [S1, unofficial]. Use finer voxels along perpendicular axes to maintain sufficient spatial resolution for geometry intersection or density sampling in those directions [S1, unofficial].
4. **Calculate Voxel Dimensions:** Set $dx$ to be larger than $dy$ and $dz$ if $x$ is the dominant axis [S1, unofficial]. The total number of voxels $N_{total} = N_x N_y N_z$ should remain within the memory budget [S1, unofficial].

**Formulas:**
The cost of traversal is proportional to the number of steps [S1, unofficial]. For a ray traveling distance $D$ along axis $i$, the number of steps is $N_{steps} \approx D / v_i$, where $v_i$ is the voxel size along that axis [S1, unofficial]. By increasing $v_{dominant}$, $N_{steps}$ decreases [S1, unofficial].

**Parameters:**
- Target voxel count: Determined by memory constraints [S1, unofficial].
- Anisotropy ratio: Not given in the sources; the example uses a 128³ grid yielding 13.6 mm along the dominant axis versus 8.2 mm for the default near-cubic grid [S1, unofficial].

**Edge Cases and Pitfalls:**
- **Near-Cubic Default:** The "near-cubic" rule is a shipped default that may be wrong for long thin vessels (like reactors) [S1, unofficial].
- **Scene Geometry:** Assuming anisotropy is always better is risky; cube-ish scenes may prefer the current uniform rule [S1, unofficial].
- **Ray Distribution:** If rays are isotropic (random directions), anisotropic resolution may not provide significant benefits and could even degrade performance for non-dominant directions [S1, unofficial].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def compute_anisotropic_grid(scene_bounds, ray_sample, target_voxel_count):
    Lx, Ly, Lz = scene_bounds
    # [G] Analyze ray distribution to find dominant axis
    travel_weights = [0.0, 0.0, 0.0]
    for dir_x, dir_y, dir_z, length in ray_sample:
        travel_weights[0] += abs(dir_x) * length
        travel_weights[1] += abs(dir_y) * length
        travel_weights[2] += abs(dir_z) * length
    # [G] Determine dominant axis
    dominant_idx = travel_weights.index(max(travel_weights))
    # [G] Size grid anisotropically: allocate fewer voxels along dominant axis
    # The exact allocation formula is not given in the sources [G]
    # We use inverse proportionality to travel weight
    inv_weights = [1.0 / max(w, 1e-9) for w in travel_weights]
    geo_mean_inv = (inv_weights[0] * inv_weights[1] * inv_weights[2]) ** (1.0 / 3.0)
    Nx = max(1, round(target_voxel_count ** (1.0 / 3.0) * (inv_weights[0] / geo_mean_inv)))
    Ny = max(1, round(target_voxel_count ** (1.0 / 3.0) * (inv_weights[1] / geo_mean_inv)))
    Nz = max(1, round(target_voxel_count ** (1.0 / 3.0) * (inv_weights[2] / geo_mean_inv)))
    return (Nx, Ny, Nz)
```

## Operating characteristics
- **Time Complexity:** The grid setup is $O(1)$ after ray analysis [G]. The traversal cost is reduced by a factor proportional to the improvement in voxel size along the dominant axis [S1, unofficial]. In the cited example, a coarser axial voxel provided a 3.26x speedup for pipe-cell rays [S1, unofficial].
- **Memory Complexity:** Depends on the total number of voxels [S1, unofficial]. Anisotropic grids use the same memory budget as uniform grids but distribute it differently [S1, unofficial].
- **Measured Performance:** In a test with 300,000 rays per corner, a 128³ grid (13.6 mm along x) outperformed the default near-cubic grid (8.2 mm) for pipe cells, yielding a 3.26x speedup [S1, unofficial].
- **Strengths:** Significant speedup for directional ray distributions (e.g., pipe flows, reactors) [S1, unofficial]. Simple to implement by adjusting grid dimensions [S1, unofficial].
- **Limitations:** May degrade performance for isotropic or cube-ish scenes [S1, unofficial]. Requires analysis of ray distribution [S1, unofficial].
- **When to Use:** When rays have a strong dominant direction and the scene is elongated along that direction [S1, unofficial].
- **When Not to Use:** When rays are isotropic or the scene is cube-like [S1, unofficial].

## Background
This technique was discussed in the context of optimizing ray traversal for radiation transport simulations in the `aquaflux` project [S1, unofficial]. It addresses the observation that the grid walk's cost is dominated by the distance travelled, not the number of triangles tested, and that skipping empty space is key [S1, unofficial]. The issue highlights that sizing the grid anisotropically to the ray distribution is a simpler and potentially bigger win than optimizing the walk direction itself [S1, unofficial].

## Sources
[S1] Radiation: the grid walk's cost is the distance travelled, not the triangles tested — start from the near end and skip empty space, https://github.com/DeGrootResearchGroup/aquaflux/issues/503, fetched 2026-10-25 (unofficial)
