# GPU-Accelerated Image-Aligned Splatting Framework

Also called: Early Z-Culling Splatting, Post-shaded Splatting

## Overview
An object-order rendering approach for scattered data points (ellipsoidal or spherical kernels) using front-to-back compositing, spatial decomposition, and GPU-based early z-culling for occlusion culling and splat elimination [S1]. It differs from its parent [Ellipsoidal Kernel Splatting with Warped Slicing](1290-ellipsoidal-kernel-splatting-with-warped-slicing.md) by replacing warped slicing planes with a direct screen-aligned slicing pass that outputs vertex attributes for GPU rasterization, enabling efficient occlusion culling via early Z-tests [S1].

## How it works
**Inputs and Outputs:**
*   **Input:** A set of $N$ scattered data points, each defined by an ellipsoid (13 floating-point parameters) and a scalar density value $d \in [0, 1]$ [S1].
*   **Output:** A final composited frame-buffer image with normalized density values [S1].

**Data Structures:**
1.  **Spatial Decomposition (CPU-side):** A low-resolution 3D cubic block grid where each grid point maintains a list of intersecting points [S1].
2.  **Input Textures (GPU-side):** Three 2D textures storing the 13 ellipsoid parameters packed into floating-point channels, with the Z and Y elements of the translation matrix $T$ packed together [S1].
3.  **Intermediate Textures (GPU-side):** Three destination textures (Multiple Render Targets - MRT) storing 12 output values per ellipsoid: starting screen-space slice position $(p_x, p_y, p_z)$, 2D axis-aligned slicing polygon vectors $(u_x, u_y)$ and $(v_x, v_y)$, difference vector to the next slicing polygon, starting position in unit texture space $(0, 0, \text{StartZ}_{us})$, and scalar density [S1].
4.  **Slicing Buffer (GPU-side):** A buffer storing reconstructed density slices and accumulated splatted weights in a separate channel for normalization [S1].

**Numbered Steps:**

1.  **Preprocessing (CPU):** Decompose the volume into the low-resolution cubic block data structure [S1]. For each grid point, maintain a list of intersecting points [S1]. Flatten this 3D structure onto a set of four 2D textures by copying the contents of every cell in the format described for the ellipsoid slicing output [S1].
2.  **Ellipsoid Slicing (Fragment Program):** Process all data points as textures [S1]. For each point, calculate the intersection with the current image-aligned slicing plane [S1]. Output the 12 values into the 3 destination textures using MRT [S1].
3.  **Vertex Array Generation:** Convert the sliced data into vertex attribute arrays in GPU memory [S1]. The cells are processed in front-to-back order relative to the camera [S1].
4.  **Splatting Vertex Program:** Receive a uniform variable `currentSlicingZ` representing the z-value of the current image-aligned slicing plane [S1]. For each vertex (representing a corner of a slicing polygon), check if the point intersects the current slice [S1]. If intersecting, compute corner positions and texture coordinates [S1]. If not, cull the point by setting coordinates outside the view frustum [S1]. Encode polygon identity in the density value: $d_{encoded} = (\text{vertexCount} \pmod 4) / 1000 + d_{input}$, where $\text{vertexCount}$ is the vertex index within the quad [S1].
5.  **Rasterization:** Render polygons using `GL_QUAD` primitives [S1]. Replicate point data for each destination vertex (4 corners) [S1].
6.  **Kernel Slicing and Accumulation:** Slice the 3D spherical kernel using texture mapping of a 2D Gaussian kernel modulated by a 1D Gaussian along the z-direction [S1]. Compute the 1D Gaussian value in the vertex shader [S1]. Accumulate kernel contributions into the slicing buffer, maintaining splatted weights in a separate channel [S1].
7.  **Normalization and Compositing (Fragment Program):** Retrieve reconstructed density $D$ and accumulated weight $W$ [S1]. Normalize density to handle sparse boundary coverage: $D_{normalized} = D / \max(W, 1)$ [S1]. Perform classification, shading, and front-to-back compositing to the final frame-buffer [S1].

**Pitfalls and Edge Cases:**
*   **Boundary Artifacts:** At volume boundaries, coverage is sparse and accumulated weights $W$ are smaller than one [S1]. Dividing by small $W$ causes unnaturally high density values [S1]. The solution is to threshold the weight at 1 before division [S1].
*   **Ghost Points Alternative:** An alternative solution is to add "ghost points" with zero density and normal weight values around boundaries, mimicking regular volumes with infinite coverage [S1]. Regular volumes do not require normalization because weights are constant [S1].

**Pseudocode:**

> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def preprocess_volume(points, grid_resolution):
    """Decompose volume into a low-resolution cubic block data structure."""
    grid = [[[] for _ in range(grid_resolution)] for _ in range(grid_resolution * grid_resolution)]
    for point in points:
        cell_idx = (point.z // grid.cell_size) * grid.resolution + (point.x // grid.cell_size)
        grid[cell_idx].append(point)
    return flatten_to_2d_textures(grid)

def flatten_to_2d_textures(grid):
    """Flatten the 3D grid onto four 2D textures by copying cell contents."""
    textures = [None, None, None, None]
    for cell in grid:
        for point in cell:
            # Pack point data into the 2D texture layout matching Section 4.1 format [G]
            pass
    return textures

def slice_ellipsoids(input_textures, current_view_matrix):
    """Process all data points as textures and output 12 values per ellipsoid."""
    dest_textures = [None, None, None]
    for point in input_textures:
        params = point.params
        slice_data = compute_screen_aligned_slice(params, current_view_matrix)
        dest_textures[0] = slice_data.chunk1
        dest_textures[1] = slice_data.chunk2
        dest_textures[2] = slice_data.chunk3
    return dest_textures

def compute_screen_aligned_slice(params, view_matrix):
    """Calculate screen-aligned slicing intersection for an ellipsoid."""
    # Returns 12 values: px, py, pz, ux, uy, vx, vy, diff_vector, start_z_us, density
    # Implementation details for ellipsoid intersection are not given in the sources.
    pass

def splat_vertex_program(vertex_index, current_slicing_z, vertex_data):
    """Determine if a vertex intersects the current slice and compute its position."""
    px, py, pz = vertex_data.px, vertex_data.py, vertex_data.pz
    ux, uy = vertex_data.ux, vertex_data.uy
    vx, vy = vertex_data.vx, vertex_data.vy
    density_encoded = vertex_data.density
    
    if abs(pz - current_slicing_z) < 1e-6:
        corner_id = int(density_encoded * 1000) % 4
        if corner_id == 0: pos = (px, py, pz)
        elif corner_id == 1: pos = (px + ux, py + uy, pz)
        elif corner_id == 2: pos = (px + vx, py + vy, pz)
        else: pos = (px + ux + vx, py + uy + vy, pz)
        
        if corner_id == 0: tex_coords = (0.0, 0.0)
        elif corner_id == 1: tex_coords = (ux, uy)
        elif corner_id == 2: tex_coords = (vx, vy)
        else: tex_coords = (ux + vx, uy + vy)
        
        return {'position': pos, 'tex_coords': tex_coords, 'density': density_encoded}
    else:
        return {'position': (-1e9, -1e9, -1e9), 'tex_coords': None, 'density': 0}

def accumulate_kernel_contributions(vertex_output, kernel_texture):
    """Accumulate kernel contributions into the slicing buffer."""
    z_val = vertex_output.position[2]
    z_gaussian = math.exp(-0.5 * (z_val / 0.5) ** 2)
    kernel_value = kernel_texture[vertex_output.tex_coords]
    total_kernel = kernel_value * z_gaussian
    
    slicing_buffer.density += total_kernel * vertex_output.density
    slicing_buffer.weight += total_kernel

def normalize_and_composite(slicing_buffer, final_framebuffer):
    """Normalize densities and composite to final frame-buffer."""
    density = slicing_buffer.density
    weight = slicing_buffer.weight
    normalized_weight = max(weight, 1.0)
    normalized_density = density / normalized_weight
    
    color = compute_color(normalized_density)
    final_framebuffer += color * normalized_density
```

## Operating characteristics
*   **Time Complexity:** Not given in the sources [S1].
*   **Memory Complexity:** Requires GPU memory for input textures (13 floats per point packed into 3 textures), intermediate MRT textures (12 values per point), and the slicing buffer. The spatial decomposition structure is stored on the CPU and transferred to GPU textures [S1].
*   **Measured Performance:** The slicing step takes 30-90 msec for datasets of 35K-500K points [S1].
*   **Strengths:** Achieves very high quality images even for sparse datasets at high magnifications and interactive frame-rates [S1]. Early Z-culling allows for efficient occlusion culling and splat elimination [S1].
*   **Limitations:** Requires MRT extension support (available on NVidia and ATI boards at the time of publication) [S1]. The need to re-slice and regenerate vertex arrays on every viewpoint change can be costly for dynamic scenes [S1].
*   **When to use:** Suitable for static or slowly changing scattered data volumes where high-quality rendering of ellipsoidal kernels is required and GPU hardware supports MRT and vertex programs [S1].
*   **When not to use:** Not suitable for highly dynamic scenes where viewpoint changes frequently, due to the cost of re-slicing and vertex array generation [S1].

## Background
This method was introduced in the paper "GPU-Accelerated Volume Splatting With Elliptical RBFs" [S1]. It extends existing GPU-accelerated image-aligned splatter algorithms to handle unstructured data sets consisting of arbitrarily oriented general ellipsoids of various sizes. The work addresses the challenges of implementing object-order rendering with front-to-back compositing on the GPU without expensive sorting or bucketing operations, by using a spatial decomposition data structure and early Z-culling [S1].

## Sources
[S1] GPU-Accelerated Volume Splatting With Elliptical RBFs, https://doi.org/10.2312/vissym/eurovis06/013-020, fetched 2026-10-26
