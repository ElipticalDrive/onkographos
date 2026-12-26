# Structured Mesh Subsampling

Also called: Resampled structured mesh rendering, Resampling unstructured dataset using a three-dimensional structured mesh, Structured Mesh Subsampling for Volume Rendering, Structured box clip, Structured grid volume rendering, Structured volume algorithm

## Overview
Structured Mesh Subsampling is a volume rendering technique that remaps unstructured computational mesh data onto a regular 3D structured grid (volume) based on analyst-provided values, allowing for resolution adjustment and subsetting [S1, unofficial]. It solves the problem of efficiently rendering large unstructured datasets by converting arbitrary cells into a uniform grid, enabling the volume renderer to process a regular grid instead of arbitrary cells [S1, unofficial]. Unlike traditional isosurface rendering which depends on looking at a subset of calculated data and representing results on the surface, this method allows viewing the entire volume at once without slicing [S1, unofficial]. It builds on [Voxelization](12-voxelization.md) by specifically targeting the conversion of unstructured mesh topology into a structured voxel representation for rendering [G].

## How it works
**Inputs and Outputs:**
*   **Input:** An unstructured computational mesh (e.g., finite element or finite volume data), a specific scalar or vector variable to render, and a bounding box defining the region of interest [S1, unofficial].
*   **Output:** A structured 3D grid (volume) containing resampled values of the selected variable, ready for ray-casting or similar volume rendering techniques [S1, unofficial].

**Data Structures:**
The core data structure is a 3D structured grid (tensor product grid) with dimensions $(N_x, N_y, N_z)$ [G].
*   **Grid Layout:** Uniformly spaced nodes within the bounding box [G].
*   **Values:** A 3D array of size $N_x \times N_y \times N_z$ storing the resampled variable values [G].
*   **Bounding Box:** Defined by minimum and maximum coordinates $(x_{min}, y_{min}, z_{min})$ and $(x_{max}, y_{max}, z_{max})$, potentially oriented in any direction relative to the mesh [S1, unofficial].

**Steps:**
1.  **Selection:** The user selects the parent part (unstructured mesh) to be displayed as a volume [S1, unofficial].
2.  **Subsetting:** A bounding box (structured clip box) is defined to subset the dataset [S1, unofficial].
3.  **Resampling:** The algorithm resamples the unstructured data within the bounding box into a structured grid [S1, unofficial].
    *   The algorithm identifies all unstructured cells that overlap with the structured grid cells (or pixels in the final projection) [S1, unofficial].
    *   Values from the unstructured cells are mapped to the structured grid nodes [G].
4.  **Rendering:** The volume renderer processes the structured grid [S1, unofficial].
    *   It finds all cells (structured grid cells) that overlap each pixel and accumulates a color for that pixel from the color and transparency (alpha) of each cell [S1, unofficial].
    *   Color palettes, including transparency, are applied based on the variable values [S1, unofficial].

**Parameters:**
*   **Resolution ($N_x, N_y, N_z$):** The size of the structured mesh.
    *   Low resolution (e.g., $32 \times 32 \times 32$) is used for initial exploration [S1, unofficial].
    *   Resolution of 200 ($200 \times 200 \times 200$) is sufficient for video animations [S1, unofficial].
    *   Resolution of 500 ($500 \times 500 \times 500$) is used for high-quality printed renderings [S1, unofficial].
*   **Bounding Box:** Defines the spatial extent of the subsampling [S1, unofficial].
*   **Variable:** The specific data field (e.g., vorticity magnitude) to be rendered [S1, unofficial].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def structured_mesh_subsampling(cells, cell_centers, cell_values, bbox_min, bbox_max, resolution):
    """
    Resamples unstructured mesh data into a structured grid for volume rendering.
    cells: list of cell indices
    cell_centers: list of [x, y, z] coordinates for each cell
    cell_values: list of scalar values for each cell
    bbox_min: [x_min, y_min, z_min]
    bbox_max: [x_max, y_max, z_max]
    resolution: (Nx, Ny, Nz)
    """
    Nx, Ny, Nz = resolution
    dx = (bbox_max[0] - bbox_min[0]) / Nx
    dy = (bbox_max[1] - bbox_min[1]) / Ny
    dz = (bbox_max[2] - bbox_min[2]) / Nz
    
    # Initialize structured grid with zeros
    grid = [[[0.0 for _ in range(Nz)] for _ in range(Ny)] for _ in range(Nx)]
    
    # Resample: map unstructured cell values to structured grid cells
    # For each grid cell, find contributing unstructured cells and average their values
    for i in range(Nx):
        for j in range(Ny):
            for k in range(Nz):
                gx = bbox_min[0] + (i + 0.5) * dx
                gy = bbox_min[1] + (j + 0.5) * dy
                gz = bbox_min[2] + (k + 0.5) * dz
                
                sum_val = 0.0
                count = 0
                for idx, center in enumerate(cell_centers):
                    # Check if unstructured cell center falls within the grid cell bounds
                    if (bbox_min[0] + i * dx <= center[0] < bbox_min[0] + (i + 1) * dx and
                        bbox_min[1] + j * dy <= center[1] < bbox_min[1] + (j + 1) * dy and
                        bbox_min[2] + k * dz <= center[2] < bbox_min[2] + (k + 1) * dz):
                        sum_val += cell_values[idx]
                        count += 1
                
                if count > 0:
                    grid[i][j][k] = sum_val / count
                else:
                    grid[i][j][k] = 0.0 # Not given in the sources for empty cells
                    
    return grid

def render_volume(grid, color_map, ray_origin, ray_dir, step_size, max_dist, bbox_min, dx, dy, dz, Nx, Ny, Nz):
    """
    Renders the structured grid using front-to-back volume rendering.
    color_map: function(value) -> (r, g, b, a)
    """
    # Initialize output color and accumulated alpha
    out_r, out_g, out_b = 0.0, 0.0, 0.0
    acc_a = 0.0
    
    t = 0.0
    while t < max_dist:
        # Compute world coordinates along the ray
        x = ray_origin[0] + t * ray_dir[0]
        y = ray_origin[1] + t * ray_dir[1]
        z = ray_origin[2] + t * ray_dir[2]
        
        # Map to grid indices
        ix = int((x - bbox_min[0]) / dx)
        iy = int((y - bbox_min[1]) / dy)
        iz = int((z - bbox_min[2]) / dz)
        
        # Clamp to valid range to prevent out-of-bounds access
        ix = max(0, min(Nx - 1, ix))
        iy = max(0, min(Ny - 1, iy))
        iz = max(0, min(Nz - 1, iz))
        
        # Sample value
        val = grid[ix][iy][iz]
        
        # Apply color map
        r, g, b, a = color_map(val)
        
        # Front-to-back compositing
        # C_out = C_in + (1 - A_in) * C_v * A_v
        # A_out = A_in + (1 - A_in) * A_v
        weight = (1.0 - acc_a) * a
        out_r += weight * r
        out_g += weight * g
        out_b += weight * b
        acc_a += weight
        
        # Advance along ray
        t += step_size
        
    return [out_r, out_g, out_b]
```

**Edge Cases and Pitfalls:**
*   **Precision:** The volume calculated is less precise than the original hardware-based unstructured method [S1, unofficial]. However, there is often little to no perceivable difference in the rendering results [S1, unofficial].
*   **Resolution Artifacts:** Lower-resolution images visibly demonstrate how the data has been subsampled, showing individual planes [S1, unofficial]. As resolution increases, these artifacts disappear [S1, unofficial].
*   **Computational Cost:** Volume rendering algorithms are computationally expensive as they must look at every cell within the mesh multiple times [S1, unofficial]. Subsetting via bounding box is critical to reduce this effort [S1, unofficial].

## Operating characteristics
*   **Time Complexity:** The resampling step depends on the number of unstructured cells within the bounding box and the resolution of the structured grid [G]. The rendering step depends on the number of rays (pixels) and the number of voxels intersected by each ray [G]. The sources note that volume rendering is "computationally expensive" [S1, unofficial].
*   **Memory Complexity:** The memory usage for the volume representation operation is estimated at 79MBs for the tested dataset [S1, unofficial]. This is significantly lower than storing the full unstructured mesh for rendering purposes if the mesh is very large [G].
*   **Performance:** The method is faster and more flexible in terms of end-user interactive response compared to the original hardware-based rendering methodology [S1, unofficial]. It allows for efficient rendering of large datasets, particularly when leveraging HPC resources [S1, unofficial].
*   **Strengths:**
    *   Allows viewing the entire volume at once without slicing [S1, unofficial].
    *   Reduces computational effort by subsetting the dataset [S1, unofficial].
    *   Flexible resolution adjustment for exploration vs. final output [S1, unofficial].
*   **Limitations:**
    *   Less precise than the original hardware-based unstructured method [S1, unofficial].
    *   Low resolutions show visible subsampling artifacts (individual planes) [S1, unofficial].
*   **When to Use:** Use when interactive response is prioritized over absolute precision, or when rendering large datasets on HPC resources [S1, unofficial]. Ideal for initial exploration (low res) and final animations/printing (high res) [S1, unofficial].
*   **When Not to Use:** Do not use when the highest possible precision is required and the computational cost of the original hardware-based method is acceptable [S1, unofficial].

## Background
Structured Mesh Subsampling was introduced in EnSight 10.0 (2012) [S1, unofficial]. It was implemented to address the limitations of the original volume rendering technique, which depended on the exclusive use of graphics hardware and was too limiting for general-purpose use [S1, unofficial]. The new methodology allows the end user to resample data to any resolution by creating an underlying structured volume based on values provided by the analyst [S1, unofficial]. It was successfully tested on large datasets generated at the Army Research Laboratory (ARL) [S1, unofficial]. The technique is used in EnSight 10.0 and later versions [S1, unofficial].

## Sources
[S1] DTIC ADA579690: EnSight Volume Visualization, https://archive.org/details/DTIC_ADA579690, fetched 2026-10-26 (unofficial)
