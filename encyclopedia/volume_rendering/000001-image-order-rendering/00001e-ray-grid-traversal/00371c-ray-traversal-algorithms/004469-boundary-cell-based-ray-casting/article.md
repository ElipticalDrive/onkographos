# Boundary Cell-Based Ray Casting

Also called: BC-RC, Cell-Based Ray Casting, Improved PARC

## Overview
Boundary Cell-Based Ray Casting (BC-RC) is a fast serial ray casting algorithm that accelerates volume rendering by skipping empty space through precise object boundary estimation [S1, unofficial][S2, unofficial]. It improves upon the PARC algorithm by using tiny grid cells for more accurate boundary detection with less computational overhead, employing incremental parallel projection to reduce projection costs [S2, unofficial]. Unlike its parent [Ray Traversal Algorithms](7918-ray-traversal-algorithms.md), which processes cells based on spatial connectivity regardless of image coverage, BC-RC projects boundary cells onto the image plane to determine viable pixels, allowing it to exploit image-space coherency to skip empty regions and terminate rays early [S1, unofficial].

## How it works
BC-RC operates in three distinct phases: offline boundary detection, online projection, and ray traversal [S1, unofficial][S2, unofficial]. The method relies on the definition of a "grid cell" as the volume contained within the rectangular box bounded by eight corner voxels from two adjacent parallel slices [S1, unofficial][S2, unofficial]. A cell is classified as a "boundary cell" if it contains the object boundary [S1, unofficial][S2, unofficial].

### Inputs and Outputs
*   **Input:** A volumetric dataset represented as a regular grid of voxels with scalar values [S1, unofficial][S2, unofficial].
*   **Output:** A rendered 2D image [S1, unofficial][S2, unofficial].
*   **Intermediate Data:**
    *   $F(i,j,k)$: Binary flag for each cell $C(i,j,k)$. $F=1$ if boundary, $0$ otherwise [S2, unofficial].
    *   $Z_n(u,v)$: Front z-buffer storing the closest intersection distance for pixel $(u,v)$ [S1, unofficial][S2, unofficial].
    *   $Z_r(u,v)$: Rear z-buffer storing the farthest intersection distance for pixel $(u,v)$ [S1, unofficial][S2, unofficial].

### Data Structures
1.  **Boundary Flag Array:** A 3D array of booleans or integers, indexed by cell coordinates $(i,j,k)$ [S2, unofficial]. Size matches the grid dimensions minus one in each dimension (since cells are formed by adjacent voxels) [S1, unofficial][S2, unofficial].
2.  **Z-Buffers:** Two 2D arrays of floating-point numbers, indexed by pixel coordinates $(u,v)$ [S1, unofficial][S2, unofficial]. Initialized to infinity ($Z_n$) and negative infinity ($Z_r$) or a sentinel value indicating no intersection [S1, unofficial][S2, unofficial].

### Algorithm Steps

#### Step 1: Boundary Cell Detection (Offline)
Scan the volume to identify boundary cells [S2, unofficial].
1.  Iterate through all grid cells $C(i,j,k)$ [S1, unofficial][S2, unofficial].
2.  Determine if the cell contains the object boundary [S1, unofficial][S2, unofficial]. This typically involves checking the scalar values of the eight corner voxels [S1, unofficial][S2, unofficial]. If the values span the transfer function's opacity threshold (or if the cell is not uniformly empty/inside/outside), it is a boundary cell [S1, unofficial][S2, unofficial].
3.  Set flag $F(i,j,k) = 1$ if it is a boundary cell; otherwise $F(i,j,k) = 0$ [S1, unofficial][S2, unofficial].

#### Step 2: Boundary Cell Projection (Online)
Project only cells with $F(i,j,k)=1$ onto the image plane using incremental parallel projection [S2, unofficial].
1.  **Parallel Projection Model:** Assume parallel projection [S1, unofficial][S2, unofficial]. The projected area of every cell has the same shape and size in the image plane [S1, unofficial][S2, unofficial]. Only the projected position and the distance of the cell center to the image plane differ [S1, unofficial][S2, unofficial].
2.  **Incremental Calculation:**
    *   Project the first cell $C(0,0,0)$ to establish the base projected position $(u_0, v_0)$ and depth $d_0$ [S1, unofficial][S2, unofficial].
    *   For subsequent cells, calculate projected positions and depths using incremental vectors [S1, unofficial][S2, unofficial]. If $\Delta u_i, \Delta v_i, \Delta d_i$ are the pixel/depth increments per unit step in the $i$ direction, and similarly for $j$ and $k$, then:
        $$ u_{next} = u_{curr} + \Delta u_i \cdot \Delta i + \Delta u_j \cdot \Delta j + \Delta u_k \cdot \Delta k $$
        $$ v_{next} = v_{curr} + \Delta v_i \cdot \Delta i + \Delta v_j \cdot \Delta j + \Delta v_k \cdot \Delta k $$
        $$ d_{next} = d_{curr} + \Delta d_i \cdot \Delta i + \Delta d_j \cdot \Delta j + \Delta d_k \cdot \Delta k $$
    *   This requires only addition operations [S1, unofficial][S2, unofficial].
3.  **Z-Buffer Update:** For each projected boundary cell, update the z-buffers for the affected pixels [S2, unofficial].
    *   Let the projected cell cover a set of pixels $P$ [S1, unofficial][S2, unofficial].
    *   For each pixel $(u,v) \in P$:
        *   If the cell's depth $d < Z_n(u,v)$, set $Z_n(u,v) = d$ [S1, unofficial][S2, unofficial].
        *   If the cell's depth $d > Z_r(u,v)$, set $Z_r(u,v) = d$ [S1, unofficial][S2, unofficial].
    *   Note: The sources describe saving depth information in $Z_n$ and $Z_r$ to record closest and farthest intersection distances [S1, unofficial][S2, unofficial].

#### Step 3: Ray Traversal
Cast rays only from viable pixels where $Z_n(u,v)$ and $Z_r(u,v)$ indicate an intersection (i.e., buffers are not in their initial empty state) [S1, unofficial][S2, unofficial].
1.  For each pixel $(u,v)$ with valid $Z_n$ and $Z_r$:
    *   Cast a ray from the camera origin through the pixel [S1, unofficial][S2, unofficial].
    *   Traverse the ray from $t_{start} = Z_n(u,v)$ to $t_{end} = Z_r(u,v)$ [S1, unofficial][S2, unofficial].
    *   Sample the volume data along this segment [S1, unofficial][S2, unofficial].
    *   Composite the samples using standard volume rendering integration (e.g., front-to-back compositing) [G].
    *   Incorporate optimizations such as adaptive image sampling and early ray termination [S1, unofficial][S2, unofficial].

### Pseudocode
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def boundary_cell_ray_casting(volume, image_width, image_height, cell_size, camera_origin, camera_direction, projection_plane_dist, pixel_size, threshold):
    """
    Boundary Cell-Based Ray Casting Algorithm.
    volume: 3D list of voxel scalar values.
    image_width, image_height: Output image dimensions.
    cell_size: Physical size of a voxel/cell.
    camera_origin: (ox, oy, oz) camera position.
    camera_direction: (dx, dy, dz) normalized ray direction.
    projection_plane_dist: Distance from camera to projection plane.
    pixel_size: Physical size of a pixel on the projection plane.
    threshold: Scalar threshold for boundary detection.
    Returns: 2D list of rendered colors.
    """
    dim_x, dim_y, dim_z = len(volume), len(volume[0]), len(volume[0][0])
    cell_dim_x, cell_dim_y, cell_dim_z = dim_x - 1, dim_y - 1, dim_z - 1
    
    # Step 1: Boundary Cell Detection (Offline)
    boundary_flags = [[[False] * cell_dim_z for _ in range(cell_dim_y)] for _ in range(cell_dim_x)]
    for i in range(cell_dim_x):
        for j in range(cell_dim_y):
            for k in range(cell_dim_z):
                # Check 8 corner voxels of cell C(i,j,k)
                corners = [
                    volume[i][j][k], volume[i+1][j][k], volume[i][j+1][k], volume[i+1][j+1][k],
                    volume[i][j][k+1], volume[i+1][j][k+1], volume[i][j+1][k+1], volume[i+1][j+1][k+1]
                ]
                if min(corners) < threshold and max(corners) > threshold:
                    boundary_flags[i][j][k] = True

    # Step 2: Boundary Cell Projection (Online)
    Z_n = [[float('inf')] * image_width for _ in range(image_height)]
    Z_r = [[float('-inf')] * image_width for _ in range(image_height)]
    
    # Compute incremental vectors for parallel projection
    # Base projection of cell center (0,0,0)
    center_000 = (cell_size * 0.5, cell_size * 0.5, cell_size * 0.5)
    # Project center to image plane (simplified parallel projection math)
    u0 = (center_000[0] - camera_origin[0]) * (projection_plane_dist / camera_direction[2])
    v0 = (center_000[1] - camera_origin[1]) * (projection_plane_dist / camera_direction[2])
    d0 = camera_origin[2] + camera_direction[2] * projection_plane_dist
    
    # Increments per cell step (derived from projection geometry)
    du_i, dv_i, dd_i = pixel_size, 0.0, 0.0
    du_j, dv_j, dd_j = 0.0, pixel_size, 0.0
    du_k, dv_k, dd_k = 0.0, 0.0, cell_size
    
    for i in range(cell_dim_x):
        for j in range(cell_dim_y):
            for k in range(cell_dim_z):
                if not boundary_flags[i][j][k]:
                    continue
                
                # Incremental calculation
                u = u0 + i * du_i + j * du_j + k * du_k
                v = v0 + i * dv_i + j * dv_j + k * dv_k
                d = d0 + i * dd_i + j * dd_j + k * dd_k
                
                # Map to pixel coordinates
                px = int(u / pixel_size)
                py = int(v / pixel_size)
                
                # Update Z-buffers for the pixel covered by the cell
                if 0 <= px < image_width and 0 <= py < image_height:
                    if d < Z_n[py][px]:
                        Z_n[py][px] = d
                    if d > Z_r[py][px]:
                        Z_r[py][px] = d

    # Step 3: Ray Traversal
    image = [[(0.0, 0.0, 0.0)] * image_width for _ in range(image_height)]
    
    for py in range(image_height):
        for px in range(image_width):
            if Z_n[py][px] == float('inf') or Z_r[py][px] == float('-inf'):
                continue
                
            # Cast ray from Z_n to Z_r
            t_start = Z_n[py][px]
            t_end = Z_r[py][px]
            
            # Sample and composite along the ray segment [G]
            color = (0.0, 0.0, 0.0)
            alpha = 0.0
            step = 0.5
            t = t_start
            while t < t_end:
                sample_pos = (camera_origin[0] + camera_direction[0] * t,
                              camera_origin[1] + camera_direction[1] * t,
                              camera_origin[2] + camera_direction[2] * t)
                # Standard trilinear interpolation and compositing [G]
                sample_val = trilinear_sample(volume, sample_pos, cell_size)
                opacity = transfer_function(sample_val, threshold)
                if opacity > 0:
                    color = (color[0] * (1 - opacity) + sample_val * opacity,
                             color[1] * (1 - opacity) + sample_val * opacity,
                             color[2] * (1 - opacity) + sample_val * opacity)
                    alpha += opacity * (1 - alpha)
                if alpha >= 0.95:
                    break
                t += step
            image[py][px] = color

    return image

def trilinear_sample(volume, pos, cell_size):
    # Standard trilinear interpolation [G]
    ix, iy, iz = pos[0] / cell_size, pos[1] / cell_size, pos[2] / cell_size
    x0, y0, z0 = int(ix), int(iy), int(iz)
    fx, fy, fz = ix - x0, iy - y0, iz - z0
    v000 = volume[x0][y0][z0]
    v100 = volume[x0+1][y0][z0]
    v010 = volume[x0][y0+1][z0]
    v110 = volume[x0+1][y0+1][z0]
    v001 = volume[x0][y0][z0+1]
    v101 = volume[x0+1][y0][z0+1]
    v011 = volume[x0][y0+1][z0+1]
    v111 = volume[x0+1][y0+1][z0+1]
    c00 = v000 * (1-fx) + v100 * fx
    c01 = v010 * (1-fx) + v110 * fx
    c10 = v001 * (1-fx) + v101 * fx
    c11 = v011 * (1-fx) + v111 * fx
    c0 = c00 * (1-fy) + c01 * fy
    c1 = c10 * (1-fy) + c11 * fy
    return c0 * (1-fz) + c1 * fz

def transfer_function(val, threshold):
    # Simple step transfer function [G]
    return 1.0 if val > threshold else 0.0
```

### Parameters and Edge Cases
*   **Threshold:** The definition of a boundary cell depends on a scalar threshold. If the threshold is not given, it is typically determined by the transfer function [G].
*   **Incremental Vectors:** The correctness of the incremental projection relies on accurate calculation of $\Delta u, \Delta v, \Delta d$ [S1, unofficial][S2, unofficial]. Errors here lead to misaligned projections [S1, unofficial][S2, unofficial].
*   **Z-Buffer Initialization:** $Z_n$ must be initialized to a value larger than any possible depth, and $Z_r$ to a value smaller than any possible depth, to correctly identify the first intersection [S1, unofficial][S2, unofficial].
*   **Degenerate Input:** If the volume is empty, no boundary cells are detected, and no rays are cast [S1, unofficial][S2, unofficial].

## Subtopics

### [Span-Buffer Ray-Casting Algorithm](23258-span-buffer-ray-casting-algorithm.md)
A hybrid method that changes the traversal order to image-then-object, allowing it to exploit image-space coherency to skip empty regions and terminate rays early, unlike BC-RC which processes cells based on spatial connectivity.

## Operating characteristics
*   **Time Complexity:** The preprocessing step (boundary detection) is $O(N)$ where $N$ is the number of cells. The projection step is $O(B \cdot A)$ where $B$ is the number of boundary cells and $A$ is the average number of pixels covered by a projected cell. The ray traversal is $O(P \cdot L)$ where $P$ is the number of viable pixels and $L$ is the average ray length within the object.
*   **Memory Complexity:** Requires storage for the boundary flags ($O(N)$) and two z-buffers ($O(W \cdot H)$ where $W, H$ are image dimensions).
*   **Strengths:** Fast serial rendering; accurate boundary estimation compared to PARC; reduced projection overhead via incremental calculation; supports early ray termination and adaptive sampling [S1, unofficial][S2, unofficial].
*   **Limitations:** Preprocessing is viewpoint-independent, which may be inefficient if the view changes frequently; relies on parallel projection assumption for incremental calculation [S1, unofficial][S2, unofficial].
*   **When to use:** Interactive exploration of large volume datasets where speed is critical [S1, unofficial].

## Background
BC-RC was proposed as an improvement on the PARC algorithm to accelerate ray casting by skipping empty space [S1, unofficial][S2, unofficial]. It was developed in the context of time-critical volume rendering for interactive exploration of 3D datasets [S1, unofficial][S2, unofficial]. The method uses tiny grid cells for more accurate boundary estimation and employs fast incremental parallel projection with templates to reduce projection overhead [S2, unofficial]. It is part of a broader effort to develop fast serial and parallel rendering algorithms for 3D data sets [S1, unofficial][S2, unofficial].

## Sources
[S1] Time-Critical Volume Rendering, https://ntrs.nasa.gov/api/citations/19990040407/downloads/19990040407.pdf, fetched 2026-10-26 (unofficial)
[S2] NASA Technical Reports Server (NTRS) 19990040407: Time-Critical Volume Rendering, https://archive.org/details/NASA_NTRS_Archive_19990040407, fetched 2026-10-26 (unofficial)
