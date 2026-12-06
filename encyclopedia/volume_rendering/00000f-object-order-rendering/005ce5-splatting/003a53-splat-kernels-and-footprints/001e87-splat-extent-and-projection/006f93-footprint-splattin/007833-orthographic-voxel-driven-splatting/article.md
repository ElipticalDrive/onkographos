# Orthographic Voxel-Driven Splatting

Also called: Incremental Voxel-Driven Splatting, Orthographic Splatting

## Overview
Orthographic Voxel-Driven Splatting is a volume rendering technique that projects voxels onto the image plane using precomputed footprint polygons and accumulates their contributions into a footprint table under the assumption of orthographic projection [S1]. It distinguishes itself from perspective splatting by leveraging the linearity of orthographic projection to perform incremental arithmetic for both footprint placement and pixel accumulation, significantly reducing computational overhead compared to non-incremental or perspective-based methods [S1].

## How it works
**Inputs and Outputs:**
*   **Inputs:** A 3D volume grid of voxels, a transformation matrix defining the volume's orientation relative to the camera, a Gaussian kernel function with radial extent $r=2$ voxel lengths, and a precomputed 2D footprint table [S1].
*   **Outputs:** A rendered image (accumulated color and opacity) on the slice compositing sheet [S1].

**Data Structures:**
*   **Footprint Table:** A 2D array of size $1000 \times 1000$ entries storing the line integrals of the projected kernel function [S1].
*   **Transformation Matrix:** A matrix representing the volume's orientation in object space [S1].
*   **Slice Compositing Sheet:** An image buffer where contributions are accumulated [S1].

**Method Steps:**
1.  **Decomposition:** Decompose the volume into slices parallel to the image plane (voxel planes) [S1].
2.  **Matrix Setup:** Compute the transformation matrix of the volume [S1].
3.  **Reference Projection:** Project the footprint polygon of a reference voxel (e.g., $v_{0,0,0}$) onto the image plane to determine the bottom-left vertex $Ext_{LeftBot}(v_{0,0,0})$ [S1].
4.  **Incremental Footprint Mapping (Outer Loop):** Iterate through voxels in voxel $\rightarrow$ row $\rightarrow$ slice order, processing slices from back to front [S1]. For each voxel $v_{x,y,z}$, compute the bottom-left projection extrema $Ext_{LeftBot}(v_{x,y,z})$ incrementally by adding appropriate elements of the transformation matrix to the previous voxel's extrema [S1].
5.  **Footprint Extent Calculation:** Compute the right vertex of the footprint image using the formula:
    $$Ext_{Right}(v_{x,y}) = Ext_{Left}(x, y) + 2 \cdot extent_{kernel}$$
    This defines a square footprint on the image plane [S1].
6.  **Pixel Interval Determination:** Determine the pixel interval within the footprint square using rounding operations:
    $$[Ceil(Ext_{Left}(v_{x,y})), Floor(Ext_{Right}(v_{x,y}))]$$
    [S1].
7.  **Incremental Accumulation (Inner Loop):** Scan through the square pixels defined in step 6 using simple incremental additions [S1]. Add the voxel's opacity and color to the slice compositing sheet using nearest neighbor interpolation from the footprint table [S1].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import math

def orthographic_voxel_driven_splatting(volume, transform_matrix, footprint_table, image_width, image_height):
    """
    Renders a volume using orthographic voxel-driven splatting.
    
    Args:
        volume: 3D array of voxel data (color, opacity) indexed as [z, y, x].
        transform_matrix: 4x4 matrix mapping object space to camera space.
        footprint_table: 2D array (1000x1000) of kernel line integrals.
        image_width, image_height: Dimensions of the output image.
        
    Returns:
        Rendered image buffer.
    """
    # Initialize output buffer
    image = [[0.0] * image_width for _ in range(image_height)]
    
    # Kernel extent in pixel units (assuming 1 voxel = 1 unit in projection space)
    extent_kernel = 2.0
    table_size = 1000
    
    # Extract incremental deltas from the transformation matrix for orthographic projection
    # dx_proj/dy_proj: change in projected X/Y per voxel X step
    dx_proj = transform_matrix[0][0]
    dy_proj = transform_matrix[1][0]
    # dx_proj_y/dy_proj_y: change in projected X/Y per voxel Y step
    dx_proj_y = transform_matrix[0][1]
    dy_proj_y = transform_matrix[1][1]
    # dx_proj_z/dy_proj_z: change in projected X/Y per voxel Z step
    dx_proj_z = transform_matrix[0][2]
    dy_proj_z = transform_matrix[1][2]
    
    # Step 3: Project reference voxel v(0,0,0) bottom-left corner
    ext_left_bot = transform_matrix[0][3]
    ext_bottom_bot = transform_matrix[1][3]
    
    # Iterate through slices (z) from back to front
    for z in range(volume.shape[2] - 1, -1, -1):
        # Update base position for the current slice incrementally
        if z < volume.shape[2] - 1:
            ext_left_bot += dx_proj_z
            ext_bottom_bot += dy_proj_z
            
        # Iterate through rows (y)
        for y in range(volume.shape[1]):
            # Incrementally compute row base from previous row
            if y > 0:
                ext_left_bot += dx_proj_y
                ext_bottom_bot += dy_proj_y
                
            # Iterate through voxels in row (x)
            for x in range(volume.shape[0]):
                # Incrementally compute Ext_LeftBot for current voxel
                if x > 0:
                    ext_left_bot += dx_proj
                    ext_bottom_bot += dy_proj
                
                # Step 5: Compute Right and Top edges
                ext_right = ext_left_bot + 2.0 * extent_kernel
                ext_top = ext_bottom_bot + 2.0 * extent_kernel
                
                # Step 6: Determine Pixel Interval
                start_x = int(math.ceil(ext_left_bot))
                end_x = int(math.floor(ext_right))
                start_y = int(math.ceil(ext_bottom_bot))
                end_y = int(math.floor(ext_top))
                
                # Guard: clamp to image bounds to prevent out-of-bounds access [G]
                start_x = max(0, min(start_x, image_width - 1))
                end_x = max(0, min(end_x, image_width - 1))
                start_y = max(0, min(start_y, image_height - 1))
                end_y = max(0, min(end_y, image_height - 1))
                
                if start_x > end_x or start_y > end_y:
                    continue
                
                voxel = volume[z, y, x]
                
                # Step 7: Inner Loop - Incremental Accumulation
                # Scan through the square pixels using simple incremental additions
                for py in range(start_y, end_y + 1):
                    for px in range(start_x, end_x + 1):
                        # Map pixel to footprint table using nearest neighbor interpolation [S1]
                        local_x = px - ext_left_bot
                        local_y = py - ext_bottom_bot
                        ft_u = int(round(local_x + extent_kernel))
                        ft_v = int(round(local_y + extent_kernel))
                        
                        # Clamp footprint table indices [G]
                        ft_u = max(0, min(ft_u, table_size - 1))
                        ft_v = max(0, min(ft_v, table_size - 1))
                        
                        kernel_weight = footprint_table[ft_v][ft_u]
                        
                        # Accumulate contribution
                        image[py][px] += voxel.color * voxel.opacity * kernel_weight
                        
                        # Incremental update for next pixel in x-direction
                        ft_u += 1
                        
    return image

**Edge Cases and Pitfalls:**
*   **Precision:** Incremental arithmetic can accumulate floating-point errors over large volumes [G]. Consider periodic re-computation of the base position or using higher precision types if the volume is very large.

```

## Operating characteristics
*   **Time Complexity:** The outer loop (mapping footprint polygons to the image plane) has complexity $O(N)$, where $N$ is the number of voxels [S1]. The inner loop (mapping footprint image pixels to the footprint table) has complexity $O(n)$, where $n$ is the number of pixels in the footprint image [S1].
*   **Operations Count:** The outer loop involves approximately 10 additions and multiplications per voxel [S1]. The inner loop involves approximately 7 additions and multiplications per pixel [S1].
*   **Memory Complexity:** Requires storage for the footprint table ($1000 \times 1000$ entries) [S1].
*   **Strengths:** High performance due to incremental arithmetic and simple operations [S1].
*   **Limitations:** Only applicable to orthographic projection; perspective projection requires non-incremental footprint mapping and divisions per pixel, which is slower [S1].

## Background
The method is described in Section 2.1 of "Fast perspective volume rendering with splatting by utilizing a ray-driven approach" [S1]. It builds on the concept of using footprint polygons and texture maps to represent kernel functions in object space [S1]. The technique leverages the linearity of orthographic projection to enable incremental updates, a concept suggested in earlier work [13] (cited in [S1]).

## Sources
[S1] Fast perspective volume rendering with splatting by utilizing a ray-driven approach, https://doi.org/10.5555/244979.245004, fetched 2026-11-01
