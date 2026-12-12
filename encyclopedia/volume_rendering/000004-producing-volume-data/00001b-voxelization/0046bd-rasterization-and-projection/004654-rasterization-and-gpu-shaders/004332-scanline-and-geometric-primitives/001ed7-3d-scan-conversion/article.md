# 3D Scan-conversion

Also called: Polygon-to-voxel conversion, Voxelization (3D Scan-Conversion), Voxelization with geometric primitives

## Overview
3D scan-conversion is a method that converts continuous geometric primitives (typically polygons) into a discrete volumetric dataset (voxels) so they can be combined with existing volumetric data and rendered using standard volume rendering techniques [S1, unofficial][S2, book]. It differs from hybrid ray tracing by pre-computing the geometric contribution into the volume buffer, allowing the final rendering pass to treat geometry and volume data uniformly [S1, unofficial]. Unlike 2D rasterization which draws directly to a screen, this process generates a database of discrete digitization rather than a final image [S2, book].

## How it works
**Inputs:**
1. A 3D volumetric dataset (scalar field) defined on a grid [S1, unofficial].
2. A set of geometric primitives (polygons) to be integrated into the volume [S1, unofficial].
3. A target voxel resolution and bounding box [G].

**Outputs:**
A composite volumetric dataset where each voxel contains a combined color and opacity value representing both the original volume data and the intersecting geometric primitives [S1, unofficial].

**Data Structures:**
*   **Volumetric Buffer:** A 3D array storing scalar values, classified into color $c_v$ and opacity $o_v$ per voxel [S1, unofficial].
*   **Polygon Buffer:** A 3D array of the same dimensions as the volumetric buffer, storing color $c_p$ and opacity $o_p$ for each voxel [S1, unofficial]. Initialized to zero/transparent.
*   **Composite Buffer:** A 3D array storing the final combined color $c_c$ and opacity $o_c$ [S1, unofficial].

**Steps:**

1.  **Classify Volumetric Data:**
    Shade and classify the input volumetric data to yield a color $c_v$ and opacity $o_v$ for each voxel in the grid [S1, unofficial].

2.  **Shade and Filter Polygons:**
    For each polygon in the geometric set:
    a.  Shade the polygon to determine its intrinsic color [S1, unofficial].
    b.  Apply an analytic anti-aliasing filter. The sources specify a 3D version of the edge filtering algorithm by Feibush et al. [1980] using a constant weight ball convolution kernel with a diameter of 2 voxels [S1, unofficial]. This ensures the polygonal data is sufficiently bandlimited prior to sampling to prevent aliasing artifacts [S1, unofficial].

3.  **Scan-convert (Sample) Polygons:**
    Sample the filtered polygon data at the resolution of the volumetric grid. For each voxel intersected by the polygon, compute the contribution to yield a color $c_p$ and opacity $o_p$ [S1, unofficial].
    *   *Note:* The algorithm should be incremental, accurate, use simple arithmetic (preferably integer-only), and have complexity linear with the number of voxels generated [S2, book].

4.  **Combine (Volume Matting):**
    Combine the volumetric data ($c_v, o_v$) and the polygon data ($c_p, o_p$) using volume matting operators to yield a composite color $c_c$ and opacity $o_c$ for each voxel [S1, unofficial].
    *   *Pitfall:* Matting is not commutative [S1, unofficial]. The order in which polygons are scan-converted affects the appearance of polygon-polygon intersections [S1, unofficial]. Polygons may also be matted over or under volumetric data, affecting appearance [S1, unofficial].

5.  **Render:**
    Ray trace, resample, and composite the resulting composite dataset using standard volume rendering techniques, without further consideration of the original geometric data [S1, unofficial].

**Pseudocode:**

> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def three_d_scan_conversion(volumetric_data, polygons, grid_resolution):
    Nx, Ny, Nz = grid_resolution
    # Initialize 3D buffers to zero
    volume_buffer = [[[ (0.0, 0.0) for _ in range(Nz)] for _ in range(Ny)] for _ in range(Nx)]
    polygon_buffer = [[[ (0.0, 0.0) for _ in range(Nz)] for _ in range(Ny)] for _ in range(Nx)]
    
    # Step 1: Classify Volumetric Data
    for x in range(Nx):
        for y in range(Ny):
            for z in range(Nz):
                scalar_val = volumetric_data[x][y][z]
                volume_buffer[x][y][z] = classify(scalar_val)
                
    # Step 2 & 3: Shade, Filter, and Scan-convert Polygons
    # Filter kernel: Constant weight ball, 2 voxels diameter (radius 1)
    # A 3x3x3 kernel with uniform weights normalized to sum to 1
    kernel_size = 3
    filter_kernel = [[[1.0 for _ in range(kernel_size)] for _ in range(kernel_size)] for _ in range(kernel_size)]
    kernel_sum = kernel_size * kernel_size * kernel_size
    for i in range(kernel_size):
        for j in range(kernel_size):
            for k in range(kernel_size):
                filter_kernel[i][j][k] /= kernel_sum
                
    for polygon in polygons:
        polygon_color = shade_polygon(polygon)
        
        # Create a temporary high-res or analytic representation for filtering
        # Then sample down to grid resolution
        # The sources specify using the Feibush et al. edge filtering algorithm
        filtered_polygon_data = apply_edge_filter(polygon, filter_kernel, grid_resolution)
        
        # Sample into the polygon buffer
        for x in range(Nx):
            for y in range(Ny):
                for z in range(Nz):
                    if filtered_polygon_data[x][y][z] > 0.0:
                        contribution = filtered_polygon_data[x][y][z]
                        polygon_buffer[x][y][z] = (polygon_color * contribution, contribution)
                        
    # Step 4: Combine using Volume Matting
    composite_buffer = [[[ (0.0, 0.0) for _ in range(Nz)] for _ in range(Ny)] for _ in range(Nx)]
    
    for x in range(Nx):
        for y in range(Ny):
            for z in range(Nz):
                c_v, o_v = volume_buffer[x][y][z]
                c_p, o_p = polygon_buffer[x][y][z]
                c_c, o_c = volume_matting(c_v, o_v, c_p, o_p)
                composite_buffer[x][y][z] = (c_c, o_c)
                
    return composite_buffer

def classify(scalar_val):
    """[G] Maps scalar to (color, opacity) based on transfer function."""
    return (0.0, 0.0) 

def shade_polygon(polygon):
    """[G] Returns RGB color tuple."""
    return (1.0, 1.0, 1.0)

def apply_edge_filter(polygon, kernel, grid_resolution):
    """[G] Rasterizes polygon to a 3D weight map, then convolves with kernel. Returns 3D array of weights."""
    Nx, Ny, Nz = grid_resolution
    weight_map = [[[0.0 for _ in range(Nz)] for _ in range(Ny)] for _ in range(Nx)]
    # ... rasterization logic ...
    # Convolution would follow. Omitted for brevity, returns weight_map.
    return weight_map

def volume_matting(c_v, o_v, c_p, o_p):
    """Combines volume and polygon color/opacity using standard over operator."""
    o_c = o_v + o_p * (1.0 - o_v)
    if o_c == 0:
        return (0.0, 0.0, 0.0, 0.0)
    c_c = (c_v * o_v * (1.0 - o_p) + c_p * o_p) / o_c
    return (c_c, o_c)
```

**Parameters:**
*   **Filter:** 3D version of the edge filtering algorithm by Feibush et al. [1980] [S1, unofficial].
*   **Convolution Kernel:** Constant weight ball, 2 voxels in diameter [S1, unofficial].
*   **Sampling Rate:** One ray per pixel usually suffices to prevent aliasing artifacts if polygons are pre-filtered [S1, unofficial].

**Edge Cases and Pitfalls:**
*   **Commutativity:** Matting is not commutative. The order of scan-conversion affects polygon-polygon intersections and their relationship to volumetric data [S1, unofficial].
*   **Aliasing:** If polygonal data is not sufficiently bandlimited prior to sampling, aliasing artifacts will appear, especially along edges [S1, unofficial].
*   **Separability:** If the voxelized surface does not meet the separability criterion, background voxels may penetrate the surface, causing holes in the final image [S2, book].

## Subtopics

### [Hybrid Ray Tracer vs 3D Scan-Conversion](2036-hybrid-ray-tracer-vs-3d-scan-conversion.md)
Compares 3D scan-conversion with hybrid ray tracing for rendering mixtures of geometric and volumetric data. Both are efficient and aliasing-free, but differ in cost and versatility.

### [Cylindrical Rasterization](6239-cylindrical-rasterization.md)
A specialized scan-conversion technique for rotating volumetric displays, transforming primitives into a cylindrical voxel grid to account for kinematics and keystoning.

## Operating characteristics
*   **Time Complexity:** The voxelization algorithms should have a complexity not more than linear with the number of voxels generated [S2, book].
*   **Memory Complexity:** Requires storage for the volumetric buffer, the polygon buffer, and the composite buffer [S1, unofficial]. The memory requirement for a 3D buffer is significantly greater than a 2D shadow depth buffer [S1, unofficial].
*   **Strengths:** Produces aliasing-free images if pre-filtered; allows standard volume rendering techniques to be used on the composite dataset; convenient for shadow calculations by storing light strength in a 3D buffer [S1, unofficial].
*   **Limitations:** Matting is not commutative, making the order of operations critical; requires significant memory for 3D buffers; penetration errors (holes) can occur if separability criteria are not met [S1, unofficial][S2, book].
*   **When to use:** When integrating geometric primitives into a volumetric dataset for scientific visualization (e.g., medical imaging, molecular graphics) and when shadow/texture techniques are needed that benefit from a pre-filtered representation [S1, unofficial].
*   **When not to use:** Not given in the sources.

## Background
3D scan-conversion is an indispensable stage in volume graphics, concerned with synthesizing voxel-represented objects from their geometric representation [S2, book]. It mimics the 2D scan-conversion (rasterization) process but generates a database of discrete digitization rather than a rendered image [S2, book]. The literature is relatively small, with early developments by Danielsson and Mokrzycki for 3D curves, and algorithms for lines, circles, polygons, and polyhedra [S2, book]. The specific method of combining geometric and volumetric data via scan-conversion and volume matting was presented in the context of rendering mixtures of geometric and volumetric data, comparing it to hybrid ray tracing [S1, unofficial].

## Sources
[S1] DTIC ADA208085: Rendering Mixtures of Geometric and Volumetric Data, https://archive.org/details/DTIC_ADA208085, fetched 2026-10-26 (unofficial)
[S2] PDF Volume Visualization and Volume Graphics, https://www3.cs.stonybrook.edu/~mueller/teaching/cse332/volvisChapter.pdf, fetched 2026-10-28 (book)
