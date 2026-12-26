# Fast Maximum Intensity Projection (MIP)

Also called: Accelerated MIP, MIP via shear-warp

## Overview
Fast Maximum Intensity Projection (MIP) accelerates the computation of Maximum Intensity Projections by decomposing the density domain into intervals and using shear-warp projection optimized for finding the maximum density along rays [S1, unofficial]. It solves the performance bottleneck of classical brute-force MIP, which resamples the volume at evenly spaced points along every ray, by avoiding unnecessary resampling of voxels that cannot contain the global maximum [S1, unofficial]. Unlike Lacroute’s shear-warp factorization for alpha-blending, this method uses completely different preprocessing optimized for maximum intensity projection [S1, unofficial].

## How it works
The method accelerates MIP by combining density interval decomposition with shear-warp factorization [S1, unofficial]. It determines the interval containing the maximum density for each ray and resamples only voxels within that interval [S1, unofficial].

**Inputs and Outputs:**
- Input: 3D volume data $V$ with density values, viewing direction (initially parallel to the z-axis, generalized to arbitrary directions), and density domain bounds [S1, unofficial].
- Output: 2D projection image where each pixel contains the maximum density value found along the corresponding ray [S1, unofficial].

**Data Structures:**
- **Interval Codes:** In the basic method, each voxel is assigned an interval code representing which density bin it falls into [S1, unofficial]. In the bilinear extension, binary density codes are assigned to rectangular cells on planes perpendicular to the viewing direction's principal component rather than to voxels [S1, unofficial].
- **Mask Array:** An integer array mask stores these binary codes [S1, unofficial]. During shear transformation, bits of two-bit long segments in the array must be set to the same value to avoid cutting of binary codes [S1, unofficial].

**Steps:**
1. **Decompose Density Domain:** Divide the range of possible density values in the volume into a finite number of intervals [S1, unofficial].
2. **Assign Interval Codes:** Assign an interval code to each voxel based on its density value relative to the intervals [S1, unofficial].
3. **Determine Maximum Interval:** For each ray, determine which interval contains the maximum density value among all voxels intersected by the ray [S1, unofficial].
4. **Resample Selectively:** Resample the volume only at voxel locations where the densities reside in the determined interval [S1, unofficial].
   - Use nearest neighbor resampling for faster rendering with slight quality reduction, or trilinear interpolation for higher accuracy [S1, unofficial].
   - For higher accuracy, determine exact entry and exit points for each cell intersected by the ray and find the local maximum in the bounded segment [S1, unofficial].
   - If the volume is treated as a continuous 3D function with trilinear interpolation, the density along the ray segment is a third-degree polynomial. Calculate the local maximum analytically or heuristically [S1, unofficial].
   - Optimize by only calculating local maxima for cells where the maximum corner density of the cell is greater than the current ray density [S1, unofficial].
5. **Shear-Warp Projection:**
   - Apply binary shear transformation to align the volume slices with the image plane [S1, unofficial].
   - Generate the intermediate image in sheared space [S1, unofficial].
   - Produce the final image using standard shear-warp unprojection [S1, unofficial].
   - For arbitrary viewing directions, use a Bresenham-like symmetric 3D DDA line drawing algorithm to compute discrete translations of the slices [S1, unofficial].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def fast_mip(volume, dims, view_dir, num_intervals):
    # 1. Decompose density domain
    d_min = min(volume[i][j][k] for i in range(dims[0]) for j in range(dims[1]) for k in range(dims[2]))
    d_max = max(volume[i][j][k] for i in range(dims[0]) for j in range(dims[1]) for k in range(dims[2]))
    interval_width = (d_max - d_min) / num_intervals
    
    # 2. Preprocess: Assign interval codes to voxels
    codes = [[[int((volume[i][j][k] - d_min) / interval_width)
               for k in range(dims[2])]
              for j in range(dims[1])]
             for i in range(dims[0])]
    
    # 3. Shear-warp projection [G]
    img_w, img_h = dims[2], dims[1]
    output = [[float('-inf')] * img_w for _ in range(img_h)]
    
    # Shear transformation: align slices with view direction [G]
    # Standard shear-warp maps original coordinates to sheared coordinates.
    sheared_codes = [[[0] * img_w for _ in range(img_h)] for _ in range(dims[0])]
    for z in range(dims[0]):
        for y in range(img_h):
            for x in range(img_w):
                # Standard shear-warp coordinate mapping [G]
                sx = x + view_dir[0] * z
                sy = y + view_dir[1] * z
                # Clamp to volume bounds
                sx = max(0, min(dims[1] - 1, int(sx)))
                sy = max(0, min(dims[2] - 1, int(sy)))
                sheared_codes[z][y][x] = codes[z][sy][sx]
    
    # Warp/Project step: traverse rays in sheared space
    for y in range(img_h):
        for x in range(img_w):
            # 3D DDA traversal in sheared space [G]
            curr_z, curr_y, curr_x = 0, y, x
            dz, dy, dx = view_dir[0], view_dir[1], view_dir[2]
            step_z = 1 if dz > 0 else -1
            step_y = 1 if dy > 0 else -1
            step_x = 1 if dx > 0 else -1
            
            max_code = -1
            # First pass: find max interval code on ray
            while 0 <= curr_z < dims[0] and 0 <= curr_y < img_h and 0 <= curr_x < img_w:
                code = sheared_codes[curr_z][curr_y][curr_x]
                if code > max_code:
                    max_code = code
                curr_z += step_z
                curr_y += step_y
                curr_x += step_x
            
            # Second pass: resample only voxels in max interval
            curr_z, curr_y, curr_x = 0, y, x
            current_max = float('-inf')
            while 0 <= curr_z < dims[0] and 0 <= curr_y < img_h and 0 <= curr_x < img_w:
                code = sheared_codes[curr_z][curr_y][curr_x]
                if code == max_code:
                    # Resample density (nearest neighbor for speed)
                    density = volume[curr_z][curr_y][curr_x]
                    if density > current_max:
                        current_max = density
                curr_z += step_z
                curr_y += step_y
                curr_x += step_x
            
            output[y][x] = current_max
            
    return output
```

**Parameters:**
-   `num_intervals`: Number of density intervals. Not given in the sources.
-   `resampling_method`: 'nearest_neighbor' or 'trilinear'. Default is nearest neighbor for speed [S1, unofficial].
-   `binary_code_bits`: Number of bits per code. 2-bit codes are standard; 4-bit codes provide more exact information but slow down shear [S1, unofficial].

**Edge Cases and Pitfalls:**
-   Algorithms investigating local maximum locations inside a cell are time-demanding and not suitable for interactive applications [S1, unofficial].
-   During binary shear transformation, bits of two-bit long segments in the integer array mask must be set to the same value to avoid cutting of binary codes [S1, unofficial].
-   The basic algorithm approximates rays by 3D discrete lines, so it does not generate exact maximum intensity projections [S1, unofficial].

## Subtopics

### [High-Quality MIP with Cell-Based Ray Casting](24089-high-quality-mip-with-cell-based-ray-casting.md)
This method generates high-quality Maximum Intensity Projections (MIP) by treating volume data as a grid of cells with trilinear interpolation, rather than discrete voxels. It solves the performance bottleneck of software-based high-quality MIP by preprocessing to eliminate non-contributing cells and resorting cells by maximum value, achieving a speedup of 1-2 orders of magnitude over comparable voxel-based approaches. Unlike [Fast Maximum Intensity Projection (MIP)](6635-fast-maximum-intensity-projection-mip.md) which uses shear-warp projection, this method uses direct ray casting to allow arbitrary image sizes and oversampling while maintaining high visual fidelity through interpolation.

### Bilinear Interpolation Extension for Shear-Warp MIP
An extension to improve accuracy by using bilinear interpolation, assigning binary density codes to rectangular cells on planes perpendicular to the viewing direction's principal component rather than voxels [S1, unofficial]. Two codes are assigned to each cell: one for the maximum density and one for the minimum density of the four corner voxels [S1, unofficial]. The lower bound of the global maximum is determined as the highest minimum density [S1, unofficial]. Resampling is performed only for cells where the encoded maximum density is not smaller than the lower bound or the current maximum [S1, unofficial]. Using four-bit density codes makes the shear operation slower but allows more exact information, resulting in fewer samples taken in the projection step [S1, unofficial]. It can be used as a fast MIP previewer by displaying highest density indices directly, yielding an image with 16 gray levels [S1, unofficial].

### Shear-warp Projection for MIP
Generalization of the MIP technique to arbitrary viewing directions using binary shear transformation and discrete translations of slices [S1, unofficial]. A Bresenham-like symmetric 3D DDA line drawing algorithm is used to compute discrete translations of the slices [S1, unofficial]. During binary shear transformation, bits of two-bit long segments in the integer array mask must be set to the same value to avoid cutting of binary codes [S1, unofficial]. The intermediate image is generated in sheared space, and the final image is produced using standard shear-warp unprojection [S1, unofficial].

## Operating characteristics
-   **Time Complexity:** Significantly faster than classical brute-force MIP by avoiding unnecessary resampling [S1, unofficial]. The speedup depends on the number of intervals and the distribution of densities [S1, unofficial].
-   **Memory Complexity:** Requires storage for binary density codes and mask arrays [S1, unofficial].
-   **Measured Performance:** Implemented in C++ and tested on an SGI Indy workstation [S1, unofficial].
-   **Strengths:** Fast rendering for medical data visualization; avoids computationally expensive trilinear interpolation for every sample; suitable for interactive applications if local maximum calculations are avoided [S1, unofficial].
-   **Limitations:** Approximates rays by 3D discrete lines, leading to less exact projections; algorithms for local maximum calculation inside cells are too time-demanding for interactive use; shear operation slows down with higher bit codes [S1, unofficial].
-   **When to Use:** When fast MIP is needed for medical CT/MRI data and interactive performance is required [S1, unofficial].

## Background
Maximum Intensity Projection (MIP) is a useful technique for analysis of medical data, particularly for visualizing location, shape, and topology of blood vessels, and is part of almost every commercial medical-imaging system [S1, unofficial]. Classical MIP uses brute force resampling, which is computationally expensive [S1, unofficial]. Lacroute’s shear-warp factorization algorithm was proposed for fast alpha-blending evaluation but cannot be used for MIP without modification [S1, unofficial]. The Fast MIP method presented in [S1, unofficial] uses the shear-warp projection approach but with completely different preprocessing optimized for maximum intensity projection. It was implemented in C++ and tested on an SGI Indy workstation [S1, unofficial].

## Sources
[S1] Interactive Volume-Rendering Techniques for Medical Data Visualization, https://doi.org/10.2312/diss.20018138, fetched 2026-10-26 (unofficial)
