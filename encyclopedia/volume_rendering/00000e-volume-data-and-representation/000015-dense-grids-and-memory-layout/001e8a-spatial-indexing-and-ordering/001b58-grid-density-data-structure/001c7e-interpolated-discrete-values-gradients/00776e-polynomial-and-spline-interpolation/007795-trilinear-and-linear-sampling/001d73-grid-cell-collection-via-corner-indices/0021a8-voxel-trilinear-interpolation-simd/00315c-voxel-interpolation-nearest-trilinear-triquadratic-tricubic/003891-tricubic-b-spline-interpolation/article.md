# Tricubic B-Spline Interpolation
Also called: Cubic B-Spline Interpolation, GPU Prefilter Cubic B-Spline

## Overview
Tricubic B-Spline Interpolation is a high-quality method for sampling 3D volume textures using uniform cubic B-splines [S1, S2, unofficial]. It provides smoother results than linear interpolation by considering a 4x4x4 neighborhood of voxels, implemented efficiently using precomputed weights [S1, unofficial]. The method is faster than full tricubic convolution [S2, unofficial].

## How it works
**Inputs and Outputs:**
- Input: A 3D volume texture defined by dimensions $N_x, N_y, N_z$ (total voxels $N = N_x N_y N_z$), a sampling coordinate $(x, y, z)$ in normalized texture space $[0, 1]^3$, and a function to fetch texels (typically `texture3Dfrom2D` for WebGL compatibility or standard `texture3D` otherwise) [S1, S2, unofficial].
- Output: A single scalar value (e.g., density or color) at the sampled coordinate.

**Data Structures:**
- The volume is stored as a 3D grid. In GPU implementations (e.g., WebGL), this is often packed into a 2D texture array or a large 2D texture to work around limitations, accessed via a helper function `texture3Dfrom2D` [S2, unofficial].
- No auxiliary data structures are required for the interpolation itself, though prefiltering the volume during creation is recommended for optimal B-spline sampling [S2, unofficial].

**Steps:**
1. **Coordinate Transformation:** Convert the normalized sampling coordinate $\mathbf{c} = (x, y, z)$ to grid coordinates [S1, S2, unofficial].
   $$ \mathbf{c}_{grid} = \mathbf{c} \cdot \mathbf{N} - 0.5 $$
   where $\mathbf{N} = (N_x, N_y, N_z)$ is the volume dimension vector [S1, S2, unofficial]. The $-0.5$ shift aligns the coordinate system with the voxel centers [S1, S2, unofficial].

2. **Index and Fraction:** Compute the integer voxel index and the fractional offset for each axis [S2, unofficial].
   $$ \mathbf{i} = \lfloor \mathbf{c}_{grid} \rfloor $$
   $$ \mathbf{f} = \mathbf{c}_{grid} - \mathbf{i} $$
   where $\mathbf{f} = (f_x, f_y, f_z)$ is the fractional part in $[0, 1)$ [S1, S2, unofficial].

3. **One Minus Fraction:**
   $$ \mathbf{of} = 1.0 - \mathbf{f} $$
   where $\mathbf{of} = (of_x, of_y, of_z)$ [S1, S2, unofficial].

4. **B-Spline Weights:** Compute the four B-spline basis weights for each axis using the fractional part $f$ and one-minus fraction $of$ [S2, unofficial].
   $$ w_0 = \frac{1}{6} of^3 $$
   $$ w_1 = \frac{2}{3} - \frac{1}{2} f^2 (2 - f) $$
   $$ w_2 = \frac{2}{3} - \frac{1}{2} of^2 (2 - of) $$
   $$ w_3 = \frac{1}{6} f^3 $$
   These weights correspond to the influence of the voxel at index $i-1$ ($w_0$), $i$ ($w_1$), $i+1$ ($w_2$), and $i+2$ ($w_3$) [S1, S2, unofficial].

5. **Grouping Factors:** To optimize texture fetches, group weights [S2, unofficial].
   $$ g_0 = w_0 + w_1 $$
   $$ g_1 = w_2 + w_3 $$
   Note that $g_0 + g_1 = 1.0$ [S1, S2, unofficial].

6. **Fetch Coordinates:** Compute the normalized texture coordinates for the two representative voxels along each axis [S2, unofficial]. Let $mult = 1.0 / N$.
   $$ h_0 = mult \cdot \left( \frac{w_1}{g_0} - 0.5 + i \right) $$
   $$ h_1 = mult \cdot \left( \frac{w_3}{g_1} + 1.5 + i \right) $$
   These coordinates $h_0$ and $h_1$ represent the effective sampling positions for the "inner" and "outer" pairs of voxels, respectively [S2, unofficial].

7. **Texture Fetches and Interpolation:** Perform 8 texture fetches [S2, unofficial]. The interpolation is performed in three passes (X, Y, Z) using the grouped weights [S2, unofficial].
   - **X-Pass (Plane 1, Y/Z indices from $h_0$):**
     $$ t_{000} = \text{fetch}(h_0) $$
     $$ t_{100} = \text{fetch}(h_1.x, h_0.y, h_0.z) $$
     $$ t_{000} = \text{mix}(t_{100}, t_{000}, g_0) $$
   - **X-Pass (Plane 2, Y/Z indices from $h_1$ for Y, $h_0$ for Z):**
     $$ t_{010} = \text{fetch}(h_0.x, h_1.y, h_0.z) $$
     $$ t_{110} = \text{fetch}(h_1.x, h_1.y, h_0.z) $$
     $$ t_{010} = \text{mix}(t_{110}, t_{010}, g_0) $$
   - **Y-Interpolation (Plane 1):**
     $$ t_{000} = \text{mix}(t_{010}, t_{000}, g_0.y) $$
   - **X-Pass (Plane 3, Y/Z indices from $h_0$ for Y, $h_1$ for Z):**
     $$ t_{001} = \text{fetch}(h_0.x, h_0.y, h_1.z) $$
     $$ t_{101} = \text{fetch}(h_1.x, h_0.y, h_1.z) $$
     $$ t_{001} = \text{mix}(t_{101}, t_{001}, g_0) $$
   - **X-Pass (Plane 4, Y/Z indices from $h_1$):**
     $$ t_{011} = \text{fetch}(h_0.x, h_1.y, h_1.z) $$
     $$ t_{111} = \text{fetch}(h_1) $$
     $$ t_{011} = \text{mix}(t_{111}, t_{011}, g_0) $$
   - **Y-Interpolation (Plane 3):**
     $$ t_{001} = \text{mix}(t_{011}, t_{001}, g_0.y) $$
   - **Z-Interpolation (Final):**
     $$ \text{result} = \text{mix}(t_{001}, t_{000}, g_0.z) $$
     
     *Note: The variable names $t_{ijk}$ in the source steps are intermediate results. The final result is a single scalar value [S2, unofficial].*

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def tricubic_b_spline_sample(volume, coord, nr_of_voxels, texture_fetch_func):
    """
    volume: 3D array or texture object
    coord: tuple (x, y, z) in [0, 1]
    nr_of_voxels: tuple (Nx, Ny, Nz) or scalar
    texture_fetch_func: function that takes (x, y, z) and returns scalar value
    """
    # 1. Shift coordinate
    coord_grid = [coord[i] * nr_of_voxels[i] - 0.5 for i in range(3)]
    
    # 2. Index and fraction
    index = [int(coord_grid[i]) for i in range(3)] # floor
    fraction = [coord_grid[i] - index[i] for i in range(3)]
    
    # 3. One minus fraction
    one_frac = [1.0 - fraction[i] for i in range(3)]
    
    # 4. B-Spline weights
    def calc_weights(f, of):
        w0 = (1.0 / 6.0) * (of ** 3)
        w1 = (2.0 / 3.0) - (0.5 * (f ** 2) * (2.0 - f))
        w2 = (2.0 / 3.0) - (0.5 * (of ** 2) * (2.0 - of))
        w3 = (1.0 / 6.0) * (f ** 3)
        return w0, w1, w2, w3

    weights = [calc_weights(fraction[i], one_frac[i]) for i in range(3)]
    
    # 5. Grouping factors
    g0 = [w0 + w1 for w0, w1, w2, w3 in weights]
    g1 = [w2 + w3 for w0, w1, w2, w3 in weights]
    
    # 6. Fetch coordinates
    mult = 1.0 / nr_of_voxels[0] # Assuming isotropic or using Nx for scaling factor in source
    # Note: Source uses mult = 1.0 / nrOfVoxels. If dimensions differ, this scaling 
    # might need axis-specific handling, but source implies a single mult or 
    # component-wise application. We follow source logic:
    # h0 = mult * ((w1 / g0) - 0.5 + index)
    # h1 = mult * ((w3 / g1) + 1.5 + index)
    
    h0 = []
    h1 = []
    for i in range(3):
        w0, w1, w2, w3 = weights[i]
        # Avoid division by zero if g0 or g1 is 0 (edge case)
        denom0 = g0[i] if g0[i] != 0 else 1.0
        denom1 = g1[i] if g1[i] != 0 else 1.0
        
        val_h0 = mult * ((w1 / denom0) - 0.5 + index[i])
        val_h1 = mult * ((w3 / denom1) + 1.5 + index[i])
        h0.append(val_h0)
        h1.append(val_h1)
        
    # 7. Fetch and Interpolate
    # Helper to fetch
    def fetch(x, y, z):
        return texture_fetch_func(x, y, z)
        
    def mix(a, b, t):
        return a * (1.0 - t) + b * t # Standard linear interpolation mix(a, b, t)
        
    # Plane 1 (y,z from h0)
    t000 = fetch(h0[0], h0[1], h0[2])
    t100 = fetch(h1[0], h0[1], h0[2])
    t000 = mix(t100, t000, g0[0]) # Source: mix(tex100, tex000, g0.x)
    
    # Plane 2 (y from h1, z from h0)
    t010 = fetch(h0[0], h1[1], h0[2])
    t110 = fetch(h1[0], h1[1], h0[2])
    t010 = mix(t110, t010, g0[0])
    
    # Y-interp Plane 1
    t000 = mix(t010, t000, g0[1])
    
    # Plane 3 (y from h0, z from h1)
    t001 = fetch(h0[0], h0[1], h1[2])
    t101 = fetch(h1[0], h0[1], h1[2])
    t001 = mix(t101, t001, g0[0])
    
    # Plane 4 (y,z from h1)
    t011 = fetch(h0[0], h1[1], h1[2])
    t111 = fetch(h1[0], h1[1], h1[2])
    t011 = mix(t111, t011, g0[0])
    
    # Y-interp Plane 3
    t001 = mix(t011, t001, g0[1])
    
    # Z-interp
    result = mix(t001, t000, g0[2])
    
    return result
```

**Parameters:**
- `nrOfVoxels`: The dimensions of the 3D volume texture $(N_x, N_y, N_z)$. Typically corresponds to the resolution of the volume [S2, unofficial].

**Edge Cases and Pitfalls:**
- **Boundary Conditions:** The B-spline kernel extends 2 voxels beyond the sampled voxel [G]. If the sampling coordinate is near the volume boundary, indices may go out of bounds [G]. Standard practice is to clamp indices or extend the volume with edge values [G].
- **Negative Values:** B-spline interpolation can produce values below zero in air regions (where the true value is 0) [S4, unofficial]. If the background is known to be 0, clamp negative results to the output type minimum (0) [S4, unofficial].
- **Texture Fetching:** The implementation often uses `texture3Dfrom2D` instead of standard `texture3D` to work around WebGL limitations or performance constraints, implying the volume is stored in a 2D texture array or similar format [S2, unofficial].

## Subtopics

### [High Order Interpolation (Cubic/B-Spline)](14474-high-order-interpolation-cubic-b-spline.md)
High-order interpolation methods, specifically cubic convolution and B-spline interpolation, are used to reduce the bias and sharpness loss associated with trilinear interpolation. While trilinear interpolation introduces smoothing that reduces sharpness, high-order methods provide superior image quality by better preserving high-frequency details. This method sets itself apart from its parent [Tricubic B-Spline Interpolation](8246-tricubic-b-spline-interpolation.md) by encompassing a broader class of cubic kernels (including non-uniform cubic convolution) rather than being restricted to uniform B-splines, though both share the fundamental trade-off of higher computational cost for improved fidelity.

### Cubic B-Spline Interpolation with Overlap
Interpolation using cubic B-splines in a block-wise processing context requires a 16-voxel overlap between adjacent blocks to prevent edge artifacts and 8 bytes per voxel of working memory for coefficients [S4, unofficial]. Negative values produced in air regions should be clamped to the output type minimum (0) if the background is known to be 0 [S4, unofficial]. This variant is preferred over sinc/Lanczos filters because it is approximately 10x faster with comparable or better round-trip error for medical imaging use cases [S4, unofficial].

## Operating characteristics
- **Time Complexity:** The method requires 8 texture fetches and a fixed number of arithmetic operations per sample, making it $O(1)$ per voxel [S1, S4, unofficial]. It is significantly slower than trilinear interpolation (which requires 8 fetches but simpler weights) and much faster than sinc/Lanczos filters [S1, S4, unofficial].
- **Memory Complexity:** $O(1)$ auxiliary memory for the interpolation itself [S4, unofficial]. However, block-wise implementations require 8 bytes per voxel for B-spline coefficients and a 16-voxel overlap buffer [S4, unofficial].
- **Measured Performance:** On an M3 Pro (12 threads), cubic B-spline interpolation achieves approximately 20 M voxels/s, compared to ~270 M voxels/s for linear interpolation [S4, unofficial].
- **Quality:** Provides superior image quality compared to trilinear interpolation, preserving high-frequency details better [S1, S2, unofficial]. Round-trip error (rotate, rotate back) on dry skull data is 33% (or 71% when normalized to voxel noise), significantly better than linear's 238/58% [S4, unofficial].
- **Strengths:** Smoother results than linear interpolation; faster than sinc/Lanczos; good preservation of high-frequency details [S1, S2, S4, unofficial].
- **Limitations:** Higher computational cost than linear interpolation; can produce negative values in air regions requiring clamping; requires prefiltering for optimal results [S1, S2, S4, unofficial].
- **When to Use:** When image quality is critical and performance allows, such as in medical imaging visualization where high-frequency detail preservation is important [S1, S4, unofficial].
- **When Not to Use:** When real-time performance is paramount and visual fidelity can be compromised by trilinear interpolation [S1, S4, unofficial].

## Background
Tricubic B-Spline Interpolation is based on work by Daniel Ruijters and Philippe Thévenaz (2012) and Daniel Ruijters et al. (2008) [S1, unofficial]. Cubic filters, including B-splines, have been used in volume rendering since at least 1994, with Levoy using cubic B-splines for volume resampling [S3]. The method is widely used in medical imaging and scientific visualization where high-quality resampling is required [S1, S4, unofficial].

## Sources
[S1] jarusified/WebGL-Volume-rendering, https://github.com/jarusified/WebGL-Volume-rendering, fetched 2026-10-27 (unofficial)
[S2] OKaluza/sharevol, https://github.com/OKaluza/sharevol, fetched 2026-10-27 (unofficial)
[S3] An Evaluation of Reconstruction Filters for Volume Rendering, https://www.cs.cornell.edu/~srm/publications/Vis94-filters.pdf, fetched 2026-10-30
[S4] Reorient + crop at full resolution: block-wise resampling, interpolation choice, output bit depth, https://github.com/muratmaga/omezarr-converter/issues/1, fetched 2026-10-27 (unofficial)
