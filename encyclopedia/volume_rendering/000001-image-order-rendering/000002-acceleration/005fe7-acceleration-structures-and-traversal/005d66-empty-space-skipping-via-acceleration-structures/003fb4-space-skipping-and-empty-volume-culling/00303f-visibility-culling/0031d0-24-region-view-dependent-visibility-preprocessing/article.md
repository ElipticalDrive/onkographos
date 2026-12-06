# 24-Region View-Dependent Visibility Preprocessing

Also called: 24-Region Decomposition, 24-Region Visibility Preprocessing

## Overview
A preprocessing technique that decomposes the domain of viewing directions into 24 regions on a directional cube to extract a lower number of potentially visible voxels compared to the standard 6-region decomposition, improving extraction rate and rendering speed [S1, unofficial]. It solves the problem of excessive voxel extraction in standard directional culling by applying stricter occlusion checks based on the specific quadrant of the viewing direction, thereby reducing the number of voxels processed during rendering [S1, unofficial]. It is distinguished from its sibling [View-Dependent Preprocessing](10832-view-dependent-preprocessing.md) by its explicit use of directional decomposition for voxel extraction rather than hypergraph partitioning for load balancing [G].

## How it works
**Inputs:**
- Volume dataset $V$ of resolution $N_x \times N_y \times N_z$.
- Boolean occupancy grid $b(i, j, k)$ indicating if voxel $(i, j, k)$ is non-empty.
- Assumption: The principal component of the viewing direction is the $z$ coordinate.

**Outputs:**
- Precomputed visibility data structures for 24 distinct viewing direction regions.
- During rendering, the appropriate precomputed structure is selected based on the current viewing direction.

**Data Structures:**
- A boolean visibility function $v(i, j, k)$ for each of the 24 regions.
- $v(i, j, k) = 1$ if the voxel is potentially visible from the specific direction region; $0$ otherwise.

**Steps:**
1. **Decompose Viewing Directions:** Divide the domain of viewing directions into 24 regions based on the signs of the $x$ and $y$ components, assuming the principal component is $z$. This creates 4 cases for each of the 6 possible principal directions (positive/negative x, y, z), though the source details the $z$-principal case specifically [S1, unofficial].
2. **Define Visibility Function:** For a specific region (e.g., where $x$ and $y$ components are positive), define the visibility function $v(i, j, k)$ [S1, unofficial]:
   $$v(i, j, k) = \begin{cases} 1 & \text{if } k = 0 \text{ or} \\ \{ \exists l, m \mid i - 1 \leq l \leq i, \\ j - 1 \leq m \leq j, \\ v(l, m, k - 1) = 1, b(l, m, k - 1) = 0 \} \\ 0 & \text{otherwise.} \end{cases}$$
   This function checks only four voxels that could hide the current voxel from the specific viewing direction, which is a stronger condition than the general case [S1, unofficial].
3. **Compute for All Regions:** Perform the preprocessing for all 24 regions. The visibility function is defined similarly for other regions by adjusting the indices and neighbors checked according to the sign of the viewing direction components [S1, unofficial].
4. **Select During Rendering:** At render time, determine the current viewing direction's region and select the corresponding precomputed visibility data structure [S1, unofficial].

**Parameters:**
- Number of regions: 24.
- Principal component assumption: $z$ (can be extended to arbitrary directions) [S1, unofficial].

**Edge Cases and Pitfalls:**
- **Preprocessing Time:** The modification increases preprocessing time and storage requirements compared to the 6-region method [S1, unofficial].
- **Arbitrary Directions:** The method assumes a principal component; for arbitrary viewing directions, the preprocessing must be executed for the relevant principal direction region [S1, unofficial].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def compute_visibility_24_regions(volume_resolution, occupancy_grid):
    """
    Computes visibility for 24 regions.
    Assumes principal viewing direction is Z.
    """
    Nx, Ny, Nz = volume_resolution
    # Initialize visibility grids for the 4 quadrants of Z-view
    # Q1: x>0, y>0; Q2: x<0, y>0; Q3: x<0, y<0; Q4: x>0, y<0
    # Note: Full 24 regions would include +/- X and +/- Y principal directions.
    # This example shows the logic for one quadrant (x>0, y>0) as per source.
    
    visibility = [[0] * Ny for _ in range(Nx)]
    
    for k in range(Nz):
        for i in range(Nx):
            for j in range(Ny):
                # Base case: first layer along principal axis is visible
                if k == 0:
                    visibility[i][j] = 1
                    continue
                
                # Check if any of the 4 neighbors in the previous layer
                # are visible AND are empty (blocking the current voxel)
                # Neighbors: (i-1, j-1), (i-1, j), (i, j-1), (i, j)
                # relative to the ray coming from -z direction?
                # Source formula: exists l in [i-1, i], m in [j-1, j]
                # such that v(l, m, k-1) == 1 AND b(l, m, k-1) == 0
                
                is_blocked = False
                for l in [i - 1, i]:
                    for m in [j - 1, j]:
                        # Boundary checks omitted for brevity [G]
                        if 0 <= l < Nx and 0 <= m < Ny:
                            if visibility[l][m] == 1 and occupancy_grid[l][m][k - 1] == 0:
                                is_blocked = True
                                break
                    if is_blocked:
                        break
                
                if is_blocked:
                    visibility[i][j] = 0
                else:
                    visibility[i][j] = 1
                    
    return visibility
```

## Subtopics

### [View-Dependent Preprocessing](10832-view-dependent-preprocessing.md)
Uses hypergraph partitioning for load balancing. Choose when dynamic workload distribution is critical.

## Operating characteristics
- **Extraction Rate:** Decomposing into 24 regions extracts significantly fewer voxels than 6 regions. On a low resolution dataset, 24 regions extract 1.8% of voxels compared to 3.4% for 6 regions. On a high resolution volume, it extracts 0.9% compared to 1.8% for 6 regions [S1, unofficial].
- **Performance:** The lower extraction rate makes the rendering process much faster [S1, unofficial].
- **Trade-offs:** Increases preprocessing time and storage requirements [S1, unofficial].
- **Measured Performance:** For a volume of resolution $256 \times 256 \times 225$, preprocessing took 55-56 seconds. Intermediate image generation took 213 msec (Phong) or 45 msec (Lambert). Frame rates were 4.33 Hz (Phong) or 15.9 Hz (Lambert) [S1, unofficial].

## Background
Originated in the context of interactive volume-rendering techniques for medical data visualization [S1, unofficial]. The method extends surface-rendering preprocessing to arbitrary viewing directions by decomposing the viewing direction domain [S1, unofficial].

## Sources
[S1] Interactive Volume-Rendering Techniques for Medical Data Visualization, https://doi.org/10.2312/diss.20018138, fetched 2026-10-26 (unofficial)
