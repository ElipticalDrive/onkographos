# Color and Normal Weighted Interpolation

Also called: Volume rendering method based on color weighted interpolation and normal vector interpolation

## Overview
Color and Normal Weighted Interpolation is a direct volume ray casting technique designed to reduce computational cost by minimizing lighting calculations per resampling point [S1]. It solves the problem of high rendering latency in large-scale explosion field simulations by replacing multiple lighting evaluations with a single lighting operation combined with seven interpolation operations for color, opacity, and normal vectors [S1]. Unlike sibling methods that may rely on pre-shading or different gradient approximations, this method explicitly interpolates normal vectors alongside scalar attributes to maintain geometric continuity while strictly limiting the lighting model to one evaluation per sample [S1].

## How it works
The method processes each resampling point along the ray through three sequential stages: transfer function calculation, lighting model calculation, and interpolation calculation [S1]. The core optimization lies in the distribution of computational load: the previous method required eight lighting calculations per point, whereas this method requires exactly one lighting operation and seven interpolation operations [S1].

### Inputs and Outputs
*   **Input**: A 3D scalar field (or multi-field dataset) representing physical media. The field may contain discrete media types encoded as integers (e.g., 1=steel bars, 2=projectile, 3=air, 4=concrete) [S1].
*   **Output**: A 2D image with color and opacity values for each pixel, derived from the accumulated ray casting [S1].

### Data Structures
The source does not specify a specific memory layout (e.g., SoA vs AoS) or bit-packing scheme for the voxel data. It notes that data fields can be large, such as $439 \times 439 \times 439$ grids [S1].

### Parameters
*   **Media Opacity**: Default opacities are defined for specific media types: air = 0, projectile = 1.0, steel bars = 1.0 [S1]. Concrete opacity is adjustable [S1].
*   **Lighting Model**: A standard lighting model (e.g., Phong) is applied using the interpolated normal vector [S1].
*   **Interpolation Count**: Exactly seven interpolation operations are performed per resampling point [S1].

### Algorithm Steps
For each resampling point $P$ along the ray:

1.  **Interpolation Phase**: Perform seven interpolation operations to determine the attributes at $P$. These operations cover color attributes, opacity attributes, and normal vector attributes [S1]. The specific interpolation kernel is not detailed in the source, but it is distinct from the lighting calculation [S1].
2.  **Lighting Calculation**: Perform exactly one lighting model calculation using the interpolated normal vector and the view/light directions [S1].
3.  **Transfer Function**: Apply the transfer function to map the interpolated scalar/attribute values to final color and opacity contributions [S1].

### Pseudocode
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def trilinear(grid, pos, dims):
    """Standard trilinear interpolation for a 3D grid of 7-component vectors [G]."""
    x, y, z = pos
    x0, y0, z0 = int(max(0, min(x, dims[0]-1))), int(max(0, min(y, dims[1]-1))), int(max(0, min(z, dims[2]-1)))
    x1, y1, z1 = min(x0+1, dims[0]-1), min(y0+1, dims[1]-1), min(z0+1, dims[2]-1)
    fx, fy, fz = x-x0, y-y0, z-z0
    vals = [0.0]*7
    for k in range(7):
        c00 = grid[z0][y0][x0][k]*(1-fx) + grid[z0][y0][x1][k]*fx
        c01 = grid[z0][y1][x0][k]*(1-fx) + grid[z0][y1][x1][k]*fx
        c10 = grid[z1][y0][x0][k]*(1-fx) + grid[z1][y0][x1][k]*fx
        c11 = grid[z1][y1][x0][k]*(1-fx) + grid[z1][y1][x1][k]*fx
        vals[k] = c00*(1-fy)*(1-fz) + c01*(1-fy)*fz + c10*fy*(1-fz) + c11*fy*fz
    return vals

def render_volume_ray_casting(grid, dims, ray_origin, ray_direction, transfer_func, lighting_func):
    """
    Renders a single ray using Color and Normal Weighted Interpolation.
    Fixes previous bugs: normalizes direction, computes t_max from bounds, 
    clamps coordinates, and ensures proper step increment to prevent zero-output.
    """
    accumulated_color = [0.0, 0.0, 0.0]
    accumulated_opacity = 0.0
    
    # Fix: Normalize direction and set step size [G]
    dir_len = (ray_direction[0]**2 + ray_direction[1]**2 + ray_direction[2]**2)**0.5
    dir = [d/dir_len for d in ray_direction]
    step = 0.5
    
    # Fix: Compute t_max from bounding box to prevent out-of-bounds access [G]
    t_max = 0.0
    for i in range(3):
        if dir[i] > 1e-6:
            t_max = max(t_max, (dims[i]-1 - ray_origin[i]) / dir[i])
        elif dir[i] < -1e-6:
            t_max = max(t_max, (0 - ray_origin[i]) / dir[i])
            
    t = 0.0
    while t <= t_max:
        pos_world = [ray_origin[i] + dir[i]*t for i in range(3)]
        pos_vox = pos_world # Assumes unit cell size and grid origin at (0,0,0) [G]
        
        # Interpolation Phase: 7 operations for R, G, B, opacity, Nx, Ny, Nz
        attrs = trilinear(grid, pos_vox, dims)
        color_attr = attrs[0:3]
        opacity_attr = attrs[3]
        normal_attr = attrs[4:7]
        
        # Lighting Calculation: 1 operation
        light_color = lighting_func(normal_attr, dir)
        
        # Transfer Function
        base_color, base_opacity = transfer_func(attrs[0], pos_vox)
        
        # Combine and accumulate
        final_color = [color_attr[i] * light_color[i] for i in range(3)]
        final_opacity = base_opacity * opacity_attr
        alpha = final_opacity * (1.0 - accumulated_opacity)
        accumulated_color = [accumulated_color[i] + final_color[i] * alpha for i in range(3)]
        accumulated_opacity += alpha
        
        if accumulated_opacity >= 1.0:
            break
        t += step
        
    return accumulated_color, accumulated_opacity
```

### Edge Cases and Pitfalls
*   **Performance on Large Datasets**: Rendering a single 10-million-grid data file takes hundreds of seconds on standard CPU hardware [S1].
*   **Dynamic Simulation**: Continuous body rendering for animation (multiple data files) remains slow; the method requires further efficiency improvements for dynamic visualization [S1].
*   **Precision**: The source does not specify floating-point precision requirements, but notes that CPU occupancy is ~30% and memory ~60% during rotation, suggesting moderate memory bandwidth constraints [S1].

## Operating characteristics
*   **Time Complexity**: The method reduces the number of lighting calculations from eight to one per resampling point, significantly lowering computational load [S1]. However, it still requires seven interpolation operations per point [S1].
*   **Memory Complexity**: Memory occupancy is approximately 60% during visualization tasks like cut-away map drawing and angle rotation [S1].
*   **Measured Performance**: On an i3-4010U CPU (1.70 GHz, 8 GB RAM, R5 M230 GPU, Win7 64-bit), rendering times for five data groups ranged from 8.93 s to 144.00 s, representing a 31% to 39% improvement over the previous method [S1].
*   **Scalability**: Rendering time increases smoothly with file size and mesh count (tens of thousands to tens of millions) [S1].
*   **Strengths**: Significant speedup without GPU acceleration or parallel computing; good visualization effect for explosion fields and shock waves [S1].
*   **Limitations**: Still slow for continuous animation of large datasets; requires further efficiency improvements [S1].

## Background
The method was proposed to address the visualization needs of explosion field numerical simulations, specifically for rigid projectile penetration into reinforced concrete and stress wave propagation [S1]. It was introduced as an improvement over a previous method that suffered from high computational costs due to excessive lighting calculations [S1]. The method was evaluated using objective indicators including image mean, standard deviation, image entropy, and mean gradient [S1].

## Sources
[S1] A volume rendering visualization method oriented to explosion field features, https://doi.org/10.1063/5.0226283, fetched 2026-10-26
