# Volumetric Ray Casting with Trilinear Interpolation

Also called: Basic Volumetric Ray Casting, Ray-Casting with Interpolation, Voxel Region Interpolation

## Overview
Volumetric Ray Casting with Trilinear Interpolation is a direct volume rendering technique that generates an image by casting rays through a voxel grid and integrating scalar values along the ray path [S2, unofficial]. It solves the problem of visualizing three-dimensional scalar fields by mapping discrete voxel data to continuous screen-space pixels [S1, unofficial]. It builds on [Linear Interpolation](14935-linear-interpolation.md) principles for sampling [G]. What sets it apart from siblings like [Joseph's Method](10586-joseph-s-method.md) is its use of axis-aligned rectilinear grids with trilinear interpolation, which is computationally straightforward but lacks rotational invariance [S2, unofficial].

## How it works
**Inputs and Outputs:**
*   **Input:** A three-dimensional scalar field stored in a raw data format (e.g., RAW), defined on a rectilinear grid with dimensions $W \times H \times D$ (width, height, depth) [S1, unofficial]. A camera model defining rays for each pixel [S2, unofficial].
*   **Output:** A two-dimensional image where each pixel contains the integrated intensity (or color/opacity) along the corresponding ray [S2, unofficial].

**Data Structures:**
*   **Voxel Grid:** A one-dimensional array or flattened three-dimensional array of size $W \times H \times D$ [S1, unofficial]. Each element stores a scalar value, and in the reference implementation, voxels are structured objects containing a `location` (Vector3) and `scalardata` (float) [S1, unofficial].
*   **Ray:** Defined by origin $\mathbf{o}$, direction $\mathbf{d}$, $t_{min}$, and $t_{max}$ [S1, unofficial].
*   **Bounding Box:** Defines the volume extent with $\mathbf{b}_{min}$ and $\mathbf{b}_{max}$ [S1, unofficial].

**Algorithm Steps:**

1.  **Preparation:** Iterate through all voxels in z, y, x order [S1, unofficial]. For each voxel at index corresponding to coordinates $(x, y, z)$, store its spatial location and scalar data value [S1, unofficial].
2.  **Ray Generation:** Iterate through all pixels of the final image [S2, unofficial]. For each pixel, cast at least one ray into the volume [S2, unofficial].
3.  **Ray-Box Intersection:** Determine the entry and exit points of the ray within the volume bounding box [S1, unofficial].
    *   Compute inverse direction: $\mathbf{inv\_dir} = 1.0 / \mathbf{d}$ [S1, unofficial].
    *   Compute intersection intervals for each axis:
        $$ \mathbf{minTs} = (\mathbf{b}_{min} - \mathbf{o}) \odot \mathbf{inv\_dir} $$
        $$ \mathbf{maxTs} = (\mathbf{b}_{max} - \mathbf{o}) \odot \mathbf{inv\_dir} $$
        where $\odot$ denotes component-wise multiplication [S1, unofficial].
    *   Calculate near and far intersection distances:
        $$ t_{near} = \max(\min(\mathbf{minTs}_x, \mathbf{maxTs}_x), \min(\mathbf{minTs}_y, \mathbf{maxTs}_y), \min(\mathbf{minTs}_z, \mathbf{maxTs}_z)) $$
        $$ t_{far} = \min(\max(\mathbf{minTs}_x, \mathbf{maxTs}_x), \max(\mathbf{minTs}_y, \mathbf{maxTs}_y), \max(\mathbf{minTs}_z, \mathbf{maxTs}_z)) $$
    *   The ray intersects the volume if $t_{near} \le t_{far}$ and $t_{far} > 0$ [S1, unofficial].
4.  **Sampling and Integration:** For each sample point $\mathbf{s}_k$ along the ray segment $[t_{near}, t_{far}]$:
    *   **Step Size:** The sampling distance $\Delta s$ is suggested to be half of the lattice spacing [S2, unofficial].
    *   **Coordinate Transformation:** Map the sample point's world coordinates to the volume's local voxel coordinate system before interpolation [G]. Let $\mathbf{V}$ be the sample point position in world space [G].
    *   **Trilinear Interpolation:**
        1.  Identify the enclosing voxel cell by computing integer coordinates:
            $$ x = \lfloor V_x \rfloor, \quad y = \lfloor V_y \rfloor, \quad z = \lfloor V_z \rfloor $$
            [S1, unofficial].
        2.  Retrieve the 8 corner voxel indices for the cell defined by $(x, y, z)$ to $(x+1, y+1, z+1)$ using the mapping $idx = x + y \cdot W + z \cdot W \cdot H$ [S1, unofficial].
        3.  Compute weights using the fractional distances $(dx, dy, dz)$ from the lower corner [G]. The standard trilinear interpolation formula for rectilinear volume elements with eight corner nodes is:
            $$ f(x, y, z) = a_1 + a_2 x + a_3 y + a_4 z + a_5 xy + a_6 yz + a_7 zx + a_8 xyz \quad (60) $$
            [S2, unofficial]. The coefficients $a_i$ are determined by the 8 corner values [S2, unofficial]. This polynomial form is mathematically equivalent to the nested linear interpolation computed in the pseudocode [G].
        4.  The interpolated value is computed using these weights [S2, unofficial].
    *   **Accumulation:** Integrate the interpolated values along the ray (e.g., using volume rendering integral equations for absorption/emission) [S2, unofficial].
5.  **Output:** Assign the integrated intensity to the corresponding pixel [S2, unofficial].

**Pseudocode:**

> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import math

def trilinear_interpolate(grid, width, height, depth, x, y, z):
    """
    Performs standard trilinear interpolation on a 3D grid.
    grid: 1D list of floats.
    width, height, depth: dimensions of the volume.
    x, y, z: continuous coordinates in voxel space.
    """
    # Floor to find the lower corner of the enclosing voxel
    x0 = int(math.floor(x))
    y0 = int(math.floor(y))
    z0 = int(math.floor(z))
    
    # Fractional parts (barycentric coordinates)
    dx = x - x0
    dy = y - y0
    dz = z - z0
    
    # Clamp indices to valid range [0, W-1], [0, H-1], [0, D-1]
    # Source [S1, unofficial] clamps to [0, width] which causes out-of-bounds access;
    # implementers must clamp to width-1 for indexing [G].
    x0 = max(0, min(x0, width - 1))
    y0 = max(0, min(y0, height - 1))
    z0 = max(0, min(z0, depth - 1))
    
    x1 = min(x0 + 1, width - 1)
    y1 = min(y0 + 1, height - 1)
    z1 = min(z0 + 1, depth - 1)
    
    def get_val(ix, iy, iz):
        idx = ix + iy * width + iz * width * height
        return grid[idx]
        
    # Get 8 corners
    c000 = get_val(x0, y0, z0)
    c100 = get_val(x1, y0, z0)
    c010 = get_val(x0, y1, z0)
    c110 = get_val(x1, y1, z0)
    c001 = get_val(x0, y0, z1)
    c101 = get_val(x1, y0, z1)
    c011 = get_val(x0, y1, z1)
    c111 = get_val(x1, y1, z1)
    
    # Interpolate along x
    d00 = c000 * (1.0 - dx) + c100 * dx
    d01 = c010 * (1.0 - dx) + c110 * dx
    d10 = c001 * (1.0 - dx) + c101 * dx
    d11 = c011 * (1.0 - dx) + c111 * dx
    
    # Interpolate along y
    d0 = d00 * (1.0 - dy) + d01 * dy
    d1 = d10 * (1.0 - dy) + d11 * dy
    
    # Interpolate along z
    return d0 * (1.0 - dz) + d1 * dz

def ray_cast_volume(grid, width, height, depth, b_min, b_max, rays, t_min=0.0, t_max=float('inf'), delta_s=0.5):
    """
    Basic volumetric ray casting with trilinear interpolation.
    rays: list of tuples (origin, direction) in world space.
    b_min, b_max: volume bounding box in world space.
    delta_s: sampling distance in world space units.
    """
    image = []
    
    for orig, dir_vec in rays:
        # Normalize direction to ensure t represents world distance
        dir_len = math.sqrt(dir_vec[0]**2 + dir_vec[1]**2 + dir_vec[2]**2)
        if dir_len == 0:
            image.append(0.0)
            continue
        d = (dir_vec[0]/dir_len, dir_vec[1]/dir_len, dir_vec[2]/dir_len)
        
        # Ray-Box Intersection
        inv_dir = (1.0/d[0], 1.0/d[1], 1.0/d[2])
        
        min_ts = ((b_min[0] - orig[0]) * inv_dir[0],
                  (b_min[1] - orig[1]) * inv_dir[1],
                  (b_min[2] - orig[2]) * inv_dir[2])
                  
        max_ts = ((b_max[0] - orig[0]) * inv_dir[0],
                  (b_max[1] - orig[1]) * inv_dir[1],
                  (b_max[2] - orig[2]) * inv_dir[2])
                  
        t_near = max(min(min_ts[0], max_ts[0]),
                     min(min_ts[1], max_ts[1]),
                     min(min_ts[2], max_ts[2]))
                     
        t_far = min(max(min_ts[0], max_ts[0]),
                    max(min_ts[1], max_ts[1]),
                    max(min_ts[2], max_ts[2]))
                    
        if t_near > t_far or t_far < 0:
            image.append(0.0)
            continue
            
        t_start = max(t_near, t_min)
        t_end = min(t_far, t_max)
        
        if t_start >= t_end:
            image.append(0.0)
            continue
            
        # Map world distance t to voxel space step
        # Voxel space spans [0, W] x [0, H] x [0, D]
        # World space spans b_min to b_max
        # Scale factor from world units to voxel units
        scale_x = width / (b_max[0] - b_min[0])
        scale_y = height / (b_max[1] - b_min[1])
        scale_z = depth / (b_max[2] - b_min[2])
        
        t_step = delta_s / dir_len
        
        accumulated_intensity = 0.0
        t = t_start
        
        while t < t_end:
            # Sample point in world space
            px = orig[0] + t * d[0]
            py = orig[1] + t * d[1]
            pz = orig[2] + t * d[2]
            
            # Transform to voxel space
            vx = (px - b_min[0]) * scale_x
            vy = (py - b_min[1]) * scale_y
            vz = (pz - b_min[2]) * scale_z
            
            # Interpolate scalar value
            val = trilinear_interpolate(grid, width, height, depth, vx, vy, vz)
            
            # Integration step (Riemann sum)
            accumulated_intensity += val * delta_s
            
            t += t_step
            
        image.append(accumulated_intensity)
        
    return image
```

**Parameters:**
*   $t_{min}$: Default 0.0 [S1, unofficial].
*   $t_{max}$: Default `FLT_MAX` [S1, unofficial].
*   $\Delta s$: Sampling distance. Suggested to be half of the lattice spacing [S2, unofficial].

**Edge Cases and Pitfalls:**
*   **Boundary Handling:** The `getCell` function in the source clamps coordinates to `[0, width]`, `[0, height]`, `[0, depth]` inclusive [S1, unofficial]. If `width` is used as an index, it causes out-of-bounds access because valid indices are `0` to `width-1` [S1, unofficial]. Implementers must clamp to `width-1` for indexing [G].
*   **Aliasing:** Aliasing can easily occur as not every voxel is guaranteed to be hit by a viewing ray [S2, unofficial]. Super-sampling (casting multiple rays per pixel) is a traditional solution [S2, unofficial].
*   **Rotation Invariance:** Trilinear interpolation is not invariant under rotations; results depend on the voxel orientation relative to the coordinate axes [S2, unofficial].
*   **Source Discrepancy:** The reference implementation calculates weights using Euclidean distance to corners and normalizes them, which implements inverse distance weighting rather than trilinear interpolation [S1, unofficial]. Correct implementations must use fractional coordinate weights [G].

## Operating characteristics
*   **Time Complexity:** Not given in the sources.
*   **Memory Complexity:** Not given in the sources.
*   **Performance:** The method is computationally intensive due to the per-ray intersection tests and per-sample interpolation [S2, unofficial]. GPU rendering is intended functionality in the reference implementation, with multithreaded rendering noted as very basic and limited to OpenMP pragmas [S1, unofficial].
*   **Strengths:** Simple to implement; provides smooth visualization via interpolation; supports basic RAW data formats [S1, unofficial].
*   **Limitations:** Prone to aliasing; not rotationally invariant; inefficient compared to projection methods which exploit data coherence [S2, unofficial].

## Background
*   **Origin:** The method is described as a "basic volumetric ray casting application" in the context of visualizing RAW data using GPU rendering [S1, unofficial]. The theoretical basis for ray-casting algorithms and trilinear interpolation for rectilinear volume elements is detailed in academic literature on volume rendering mathematical models [S2, unofficial].
*   **History:** Ray-casting is a foundational image-order rendering technique. The specific use of trilinear interpolation for rectilinear grids is a standard approach in early volume rendering literature [S2, unofficial].
*   **Usage:** Used as a starter code for quick visualization purposes [S1, unofficial].

## Sources
[S1] sriravic/volumeraycast, https://github.com/sriravic/volumeraycast, fetched 2026-10-26 (unofficial)
[S2] Volume Rendering Mathematical Models and Algorithmic Aspects, https://core.ac.uk/works/16970577, fetched 2026-10-29 (unofficial)
